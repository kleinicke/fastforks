"""Convert a weight file to float16 with the fewest float32 tensors that keep the loaded runner bit-identical.

    python tools/fp16_autokeep.py OUT_DIR REF [REF ...] [--json OUT.jsonl] [--rounds 8] [--fold]

`tools/convert_fp16.py` rounds the float32 matrices to float16. The float16 network casts the float32 file on load, so
this changes nothing for a tensor the runner only casts; but a runner that computes with the float32 tensor first
(folds a norm into a convolution, repacks a kernel weight) gets other bits from a float16 file. This tool finds those
tensors by measurement: convert, load the model on CUDA in every mode of its card from the float32 file and from the
copy, compare every tensor the runner holds bit for bit (`fp16_identity.final_tensors(digest=True)`), add the file
prefixes of the differing tensors to `--keep`, and repeat until all modes are identical. The result is the same copy
`convert_fp16.py OUT --keep PREFIX ...` makes. Prints / appends one JSON row: the keep list, sizes, the saving and
whether the result is bit-identical (`identical`), or why not.

For a single safetensors checkpoint with JSON or text companions, only the checkpoint is converted. Each trial
uses the original configuration and vocabulary files. Multiple checkpoints are rejected before conversion.

`--fold` first pre-folds the BatchNorms the runner folds through `fastforks.shared.bn_fold` in every mode: it
records those folds while loading the float32 file (`bn_fold._record`), finds their tensors in the file by value,
writes `OUT_DIR/REF-folded.safetensors` (float32: the folded conv weights and biases, without the BatchNorms, metadata
`fastforks_folded_bn`; the reader puts stand-ins back, see `bn_fold`) and checks that every mode holds the same tensors
as from the original file, dropping the folds near a differing tensor until it does. That file is then
the source of the float16 copy: its convolutions no longer need `--keep` for the fold. A ref with nothing to fold gets
no copy. The unfolded copy is made as well and the smaller of the two bit-identical copies is kept (`choice`, the other
one's size and sha256 under `other`): a fold can cost bytes when its folded weight then needs `--keep`.

Use `--keep PREFIX ...` to reproduce an existing keep list without the timed search. Pass `--keep` alone for
an empty list. With `--fold` this reproduces the folded layout only. Every mode still runs the identity check.

Runner paths map to file keys by module path (`runner.net._modules['a']._modules['b']...` is `a.b.`); other tensors
(kernel-engine copies) by the names in their path. A path that maps to nothing keeps the whole top-level group of
the file keys whose name it contains, as a last resort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_fp16
import fp16_identity as fi
from flatten_checkpoint import sort_metadata

if TYPE_CHECKING:
    from collections.abc import Callable

_MODULE = re.compile(r"\._modules\['([^']+)'\]")
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_SUFFIX = re.compile(r"(_?(w|b|weight|bias|t|s))$")


def file_keys(src: Path) -> dict[str, str]:
    """Map key -> dtype of a safetensors file."""
    header, _ = convert_fp16.read(src)
    return {k: v["dtype"] for k, v in header.items() if k != "__metadata__"}


def file_keys_bytes(src: Path) -> dict[str, int]:
    header, _ = convert_fp16.read(src)
    return {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k != "__metadata__"}


def map_path(path: str, keys: list[str]) -> list[str]:
    """File-key prefixes for a differing runner tensor `path` (may be empty)."""
    if path.startswith("checkpoint['") and (key := path.removeprefix("checkpoint['").removesuffix("']")) in keys:
        return [key]
    # Loaders often strip a wrapper prefix from the image statistics. Keeping the parent
    # of backbone.image_mean, for example, would preserve the entire encoder in float32.
    if match := re.fullmatch(r"runner\.net\._(?:buffers|parameters)\['([^']+)'\]", path):
        name = match[1]
        exact = [k for k in keys if k == name or k.endswith("." + name)]
        if len(exact) == 1:
            return exact
    names = _MODULE.findall(path)
    cands = []
    if path.startswith("runner.net.") and names:
        # the module that owns the tensor, else its parent
        cands = [".".join(names[:n]) + "." for n in (len(names), len(names) - 1) if n > 0]
    for c in cands:
        if any(k.startswith(c) for k in keys):
            return [c]
    # a kernel-engine copy: file keys that contain a word of the path as a dotted component
    words = {_SUFFIX.sub("", t) for t in _TOKEN.findall(path.removeprefix("runner."))} - {
        "engine", "W", "net", "w", "t", "dw", "d", "b", "s",
    }  # fmt: skip
    hit = sorted({k for k in keys for w in words if w and w in re.split(r"[._]", k)})
    return [k.rsplit(".", 1)[0] + "." if "." in k else k for k in hit]


def collapse(keep: list[str], halves: list[str]) -> list[str]:
    """Replace prefixes by their parent while every float16-able key under the parent is kept anyway."""
    keep = list(keep)
    while True:
        done = True
        for k in keep:
            parent = k.rstrip(".").rpartition(".")[0]
            if not parent:
                continue
            parent += "."
            if all(any(h.startswith(o) for o in keep) for h in halves if h.startswith(parent)):
                keep = sorted({o for o in keep if not o.startswith(parent)} | {parent})
                done = False
                break
        if done:
            return keep


def _child(what: str, ref: str, mode: str, weights: Path | None) -> dict:
    """Run `_digests` / `_folds`.

    With `FF_GPULOCK=<lock wrapper>` the load runs in a child process under that lock, so the GPU is held only for the
    load, not for the CPU conversion between the loads.
    """
    lock = os.environ.get("FF_GPULOCK")
    if not lock:
        return {"--digest": _digests, "--folds": _folds}[what](ref, mode, weights)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        out = Path(d) / "out.pkl"
        subprocess.run([lock, sys.executable, __file__, what, ref, mode, str(weights or "-"), str(out)], check=True)
        with out.open("rb") as f:
            return pickle.load(f)  # noqa: S301 - written by this script a moment ago


def digests(ref: str, mode: str, weights: Path | None) -> dict:
    """Compare every retained tensor, including those outside the rewritten forward, just like fp16_identity."""
    return _child("--digest", ref, mode, weights)


def _digests(ref: str, mode: str, weights: Path | None) -> dict:
    import fastforks  # noqa: PLC0415

    with fi.trial_weights(ref, weights) as opts:
        model = fastforks.load(ref, mode=mode, device="cuda", **opts)
        try:
            fi.materialize(model)
            return fi.final_tensors(model, digest=True)
        finally:
            del model
            torch.cuda.empty_cache()


def _hash(t: torch.Tensor) -> str:
    return hashlib.blake2b(
        t.detach().to("cpu", torch.float32).contiguous().numpy().tobytes(), digest_size=16
    ).hexdigest()


def _folds(ref: str, mode: str, src: Path) -> dict:
    """`match_folds` of the `bn_fold.fold_conv_bn` calls of loading `ref` from `src`."""
    from safetensors.torch import load_file  # noqa: PLC0415

    import fastforks  # noqa: PLC0415
    from fastforks.shared import bn_fold  # noqa: PLC0415

    bn_fold._record = []  # noqa: SLF001 - the recorder of this tool
    try:
        with fi.trial_weights(ref, src) as opts:
            fastforks.load(ref, mode=mode, device="cuda", **opts)
    finally:
        records, bn_fold._record = bn_fold._record, None  # noqa: SLF001
    return match_folds(records, load_file(src))


def match_folds(records: list[dict], sd: dict[str, torch.Tensor]) -> dict[str, dict | None]:
    """The recorded folds whose inputs are tensors of `sd`, by BatchNorm prefix (None: folded two ways).

    Value `{"w": conv weight key, "b": conv bias key or None, "out": (w', b')}`. Found by value: the BatchNorm by its
    unique running_var, its other tensors and the conv bias next to it, the conv weight unique in `sd`.
    """
    index: dict[str, list[str]] = {}
    for k, v in sd.items():
        if v.is_floating_point():
            index.setdefault(_hash(v), []).append(k)
    out: dict[str, dict | None] = {}
    for r in records:
        w, b, g, be, m, v = r["in"]
        var = [k for k in index.get(_hash(v), ()) if k.endswith(".running_var")]
        ws = index.get(_hash(w), [])
        if g is None or be is None or len(var) != 1 or len(ws) != 1:
            continue  # not affine, or not (unambiguously) the file's tensors
        bn, wk = var[0].removesuffix(".running_var"), ws[0]
        bk = None if b is None else wk.removesuffix("weight") + "bias"
        pairs = ((f"{bn}.weight", g), (f"{bn}.bias", be), (f"{bn}.running_mean", m), (bk, b))
        if not all(k in index.get(_hash(t), ()) for k, t in pairs if t is not None):
            continue
        e = {"w": wk, "b": bk, "out": r["out"]}
        out[bn] = e if out.setdefault(bn, e) is e or _same(out[bn], e) else None
    return out


def _same(a: dict | None, b: dict | None) -> bool:
    return None not in (a, b) and (a["w"], a["b"]) == (b["w"], b["b"]) and all(map(torch.equal, a["out"], b["out"]))


def write_folded(src: Path, dst: Path, folds: dict[str, dict]) -> None:
    """`src` with the folds stored and their BatchNorms left out (`checkpoint.bn_stand_ins` puts stand-ins back)."""
    from safetensors.torch import load_file, save_file  # noqa: PLC0415

    from fastforks._core.checkpoint import FOLDED_BN  # noqa: PLC0415

    sd = load_file(src)
    header, _ = convert_fp16.read(src)
    meta = dict(header.get("__metadata__") or {})
    channels = {}
    for bn, e in sorted(folds.items()):
        w, b = e["out"]
        sd[e["w"]] = w.to(sd[e["w"]].dtype).contiguous()
        beta = e["b"] or f"{bn}.bias"
        sd[beta] = b.to(sd[f"{bn}.bias"].dtype).contiguous()
        for k in ("weight", "running_mean", "running_var") + (("bias",) if e["b"] else ()):
            del sd[f"{bn}.{k}"]
        channels[bn] = b.numel()
    meta[FOLDED_BN] = json.dumps(channels, separators=(",", ":"))
    meta["fastforks_folded_from"] = convert_fp16.sha256(src)
    save_file(sd, dst, metadata=meta)
    sort_metadata(dst)  # convert_fp16 embeds the file hash, including the metadata order


def fold(ref: str, src: Path, dst: Path, modes: list[str], base: dict) -> dict:
    """Pre-fold `src` into `dst` (module docstring, `--fold`); `base`: the digests of `src` per mode."""
    found = [_child("--folds", ref, m, src) for m in modes]
    folds = {bn: e for bn, e in found[0].items() if all(_same(f.get(bn), e) for f in found)}
    keys = sorted(file_keys(src))
    log = [{"recorded": {m: len(f) for m, f in zip(modes, found, strict=True)}, "common": len(folds)}]
    for _ in range(4):
        if not folds:
            break
        write_folded(src, dst, folds)
        bad = {p for m in modes for p in fi.compare_digests(base[m], digests(ref, m, dst))}
        log.append({"folds": len(folds), "differing": len(bad)})
        if not bad:
            return {"folded": len(folds), "bytes": dst.stat().st_size, "rounds": log}
        near = {q for p in bad for q in map_path(p, keys)}
        drop = {
            bn
            for bn, e in folds.items()
            if any(t.startswith(q) for t in (e["w"], e["b"] or e["w"], bn + ".") for q in near)
        }
        if not drop:
            break
        folds = {bn: e for bn, e in folds.items() if bn not in drop}
    dst.unlink(missing_ok=True)
    return {"folded": 0, "rounds": log}


def _drop_trials(size: dict[str, int]) -> list[tuple[str, ...]]:
    """Try repeated blocks together before trying individual layers, largest potential savings first."""
    groups: dict[str, list[str]] = {}
    singles = []
    for prefix, n in sorted(size.items()):
        if n:
            # Generalize module indices, preserving names such as conv1 and conv2.
            key = ".".join("*" if part.isdecimal() else part for part in prefix.split("."))
            groups.setdefault(key, []).append(prefix)
            singles.append((prefix,))
    trials = [tuple(group) for group in groups.values() if len(group) > 1] + singles
    return sorted(trials, key=lambda group: (-sum(size[p] for p in group), group))


def _shrink(src: Path, out: Path, keep: set[str], same: Callable[[], bool], budget_s: float) -> tuple[set, list]:
    """Drop kept prefixes that are not needed, biggest first, for at most `budget_s` seconds (the mapping over-keeps).

    `same()` tells whether the file at `out` still serves bit-identical tensors. Returns the new set and its log rows.
    """
    t1, log = time.monotonic(), []
    plan = convert_fp16.convert(src, None, ())["decisions"]
    shapes = {k: v for k, v in file_keys_bytes(src).items() if plan.get(k, (0, ""))[1] == "fp16"}
    size = {p: sum(b for k, b in shapes.items() if k.startswith(p)) for p in keep}
    for group in _drop_trials(size):
        if not keep.issuperset(group):
            continue
        if time.monotonic() - t1 > budget_s:
            break
        trial = keep.difference(group)
        convert_fp16.convert(src, out, tuple(sorted(trial)))
        if same():
            keep = trial
            log.extend({"dropped": p, "bytes": size[p]} for p in group)
    return keep, log


def _shorten(keep: set[str], src: Path) -> list[str]:
    """Remove redundant prefixes, then combine prefixes that cover an entire group."""
    plain = convert_fp16.convert(src, None, ())
    halves = [k for k, (_, why) in plain["decisions"].items() if why == "fp16"]
    final = sorted(
        k for k in keep if any(h.startswith(k) for h in halves) and not any(o != k and k.startswith(o) for o in keep)
    )
    return collapse(final, halves)


def autokeep(  # noqa: PLR0913 - the per-ref options of the CLI
    ref: str,
    src: Path,
    out: Path,
    *,
    rounds: int = 8,
    shrink_s: float = 90,
    orig: tuple[int, str] | None = None,
    base: dict | None = None,
    fixed_keep: list[str] | None = None,
) -> dict:
    import fastforks  # noqa: PLC0415

    modes = [m for m in ("portable", "kernels") if m in fastforks.model_card(ref).modes]
    keys = sorted(file_keys(src))
    t0 = time.time()
    keep = set(fixed_keep or ())
    if fixed_keep is not None:
        unknown = sorted(p for p in keep if not any(k.startswith(p) for k in keys))
        if unknown:
            msg = f"Unknown --keep prefixes for {ref}: {unknown}"
            raise ValueError(msg)
        rounds, shrink_s = 1, 0
    base = base or {m: digests(ref, m, None) for m in modes}
    log: list[dict] = []
    for i in range(rounds):
        conv = convert_fp16.convert(src, out, tuple(sorted(keep)))
        bad: dict[str, list[str]] = {}
        for m in modes:
            bad[m] = fi.compare_digests(base[m], digests(ref, m, out))
        n = sum(map(len, bad.values()))
        log.append(
            {
                "round": i,
                "keep": sorted(keep),
                "differing": {m: len(v) for m, v in bad.items()},
                "bytes": conv["out_bytes"],
            }
        )
        if not n or fixed_keep is not None:
            break
        new: set[str] = set()
        unmapped: list[str] = []
        for p in {p for v in bad.values() for p in v}:
            got = map_path(p, keys)
            new.update(got) if got else unmapped.append(p)
        new -= keep
        if not new:
            log[-1]["unmapped"] = sorted(unmapped)[:8]
            break
        keep |= new
    else:
        conv = convert_fp16.convert(src, out, tuple(sorted(keep)))
        n = 1
    identical = n == 0
    if identical and keep and shrink_s:
        log.append({"keep_before_shrink": sorted(keep)})
        keep, dropped = _shrink(
            src,
            out,
            keep,
            lambda: all(not fi.compare_digests(base[m], digests(ref, m, out)) for m in modes),
            shrink_s,
        )
        log += dropped
        conv = convert_fp16.convert(src, out, tuple(sorted(keep)))
    final = sorted(keep)
    if keep and fixed_keep is None:
        final = _shorten(keep, src)
        tmp = out.with_name(out.name + ".final")
        convert_fp16.convert(src, tmp, tuple(final))
        same = convert_fp16.data_sha256(tmp) == convert_fp16.data_sha256(out)
        tmp.replace(out) if same else tmp.unlink()
        identical &= same
        conv = {**conv, "out_bytes": out.stat().st_size, "out_sha256": convert_fp16.sha256(out)}
    in_bytes, in_sha = orig or (
        conv["in_bytes"],
        conv["in_sha256"],
    )  # a pickle source: the card's file, `src` its flat copy
    return {
        "ref": ref,
        "identical": identical,
        "keep": final,
        "in_bytes": in_bytes,
        "out_bytes": conv["out_bytes"],
        "saving": round(1 - conv["out_bytes"] / in_bytes, 4),
        "in_sha256": in_sha,
        "flat_sha256": conv["in_sha256"] if orig else None,
        "out_sha256": conv["out_sha256"],
        "counts": conv["counts"],
        "modes": modes,
        "rounds": log,
        "s": round(time.time() - t0, 1),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }


def smaller(folded: dict, plain: dict, out: Path, alt: Path) -> dict:
    """Return the row of the smaller bit-identical copy, with `choice` and the other's size.

    `--fold`: the folded copy is at `out`, the unfolded one at `alt`; the chosen file ends up at `out`, the other is
    deleted.
    """
    use_plain = plain["identical"] and (not folded["identical"] or plain["out_bytes"] < folded["out_bytes"])
    row, other = (plain, folded) if use_plain else (folded, plain)
    alt.replace(out) if use_plain else alt.unlink(missing_ok=True)
    keys = ("identical", "keep", "out_bytes", "out_sha256")
    choice = {"choice": "unfolded" if use_plain else "folded", "other": {k: other[k] for k in keys}}
    return row | {"fold": folded["fold"]} | choice


def weight_file(ref: str) -> Path:
    from fastforks._core import registry  # noqa: PLC0415

    card, variant = registry.resolve_any(ref)
    index = fi.variant_checkpoint_index(variant)
    return registry.weights(card, variant)[index]


def main() -> None:
    if sys.argv[1:2] in (["--digest"], ["--folds"]):  # the child of `_child` under the GPU lock
        _, what, ref, mode, weights, out = sys.argv
        result = {"--digest": _digests, "--folds": _folds}[what](ref, mode, None if weights == "-" else Path(weights))
        with Path(out).open("wb") as f:
            pickle.dump(result, f)
        return
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("refs", nargs="+")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument(
        "--src",
        type=Path,
        help="the flat float32 safetensors copy of a pickle checkpoint (tools/flatten_checkpoint.py)",
    )
    ap.add_argument("--fold", action="store_true", help="pre-fold the BatchNorms first (module docstring)")
    ap.add_argument("--keep", nargs="*", metavar="PREFIX", help="verify this exact keep list instead of searching")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for ref in a.refs:
        card_file = weight_file(ref)
        src = a.src or card_file
        orig = (card_file.stat().st_size, convert_fp16.sha256(card_file)) if a.src else None
        base, folded = None, None
        if a.fold:
            import fastforks  # noqa: PLC0415

            modes = [m for m in ("portable", "kernels") if m in fastforks.model_card(ref).modes]
            base = {m: digests(ref, m, None) for m in modes}
            folded = fold(ref, src, a.out_dir / f"{ref}-folded.safetensors", modes, base)
            orig = orig or (card_file.stat().st_size, convert_fp16.sha256(card_file))
            src = a.out_dir / f"{ref}-folded.safetensors"
        out = a.out_dir / f"{ref}-fp16.safetensors"
        if folded is not None and not folded["folded"]:
            row = {"ref": ref, "fold": folded}  # nothing to fold: no new float16 copy
            if a.keep is not None:
                ok = False
        else:
            row = autokeep(ref, src, out, rounds=a.rounds, orig=orig, base=base, fixed_keep=a.keep)
            if folded and a.keep is not None:
                row.update(fold=folded, choice="folded")
            elif folded:
                alt = a.out_dir / f"{ref}-unfolded-fp16.safetensors"
                plain = autokeep(ref, a.src or card_file, alt, rounds=a.rounds, orig=orig, base=base)
                row = smaller(row | {"fold": folded}, plain, out, alt)
            ok &= row["identical"]
        line = json.dumps(row)
        print(line, flush=True)
        if a.json:
            with a.json.open("a") as f:
                f.write(line + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
