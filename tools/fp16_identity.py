"""Is a float16 weights copy bit-identical to the float32 file after the loader's cast?

    python tools/fp16_identity.py REF FP16_FILE [--mode portable --mode kernels] [--fp32 FILE] [--json OUT]

Loads `REF` on CUDA twice per mode, once from the float32 file (the card's, or `--fp32`) and once from `FP16_FILE`
(`load(weights=...)`), collects every tensor the built runner holds (parameters, buffers, folded or repacked copies,
plain attributes, found by walking the runner's object graph) and compares them bit by bit. Prints one JSON line per
mode: `identical`, the number of tensors / elements compared, and the first differing paths. A model whose copy is not
identical in every mode of its card must not serve the copy (`FileSpec.fp16`): the results would change.

`final_tensors` / `compare` are also used by `tests/test_fp16_identity.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import re
import shutil
import sys
import tempfile
import types
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import torch

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fastforks._core.cards import Variant

_LEAF = (
    str,
    bytes,
    int,
    float,
    bool,
    type(None),
    torch.device,
    torch.dtype,
    type,
    types.ModuleType,
)
_MAX_DEPTH = 40


def _is_id(key: object) -> bool:
    """A dict key that is an `id()`, a hash or a weak reference (differs between loads): name the entry by position."""
    if isinstance(key, weakref.ref):
        return True
    return isinstance(key, int) and not isinstance(key, bool) and abs(key) > 2**20


def _digest(t: torch.Tensor) -> tuple[str, tuple[int, ...], str]:
    """(dtype, shape, SHA-256 of the bytes) of a tensor: a bit-exact fingerprint that needs no CPU copy of the model."""
    # hashlib accepts the contiguous buffer directly. A bytes copy of a vocabulary table can exceed 500 MB.
    b = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return str(t.dtype), tuple(t.shape), hashlib.sha256(b).hexdigest()


LAZY = ("_tracker",)  # zero-argument runner methods that build state on the first use (SAM 2's video modules)


def materialize(model: object) -> None:
    """Build the runner's lazily built state (`LAZY`), so `final_tensors` sees every tensor a later call would use.

    Without it a float16 copy is measured on the image path only, and a tensor only the lazy part computes with in
    float32 (SAM 2.1's `obj_ptr_proj`, `maskmem_tpos_enc`, ...) is rounded to float16 unnoticed.
    """
    runner = model._runner  # noqa: SLF001
    if not getattr(runner, "video", True):  # image-only variants of a video family (EdgeTAM) build no such state
        return
    for name in LAZY:
        build = getattr(runner, name, None)
        if callable(build):
            build()


def _optional_weights(model: Any) -> dict[str, torch.Tensor]:  # noqa: ANN401 - a runner wrapper
    """Include FP32 inputs to optional paths hidden by loading the default runner."""
    # Linux portable SAMURAI uses full-precision coarse projections only for card
    # weights. A default runner or a weights= override would hide both tensors.
    ctx = getattr(model._runner, "ctx", None)  # noqa: SLF001
    if getattr(getattr(ctx, "variant", None), "ref", None) != "sam2.1-hiera-small@1" or ctx.mode != "portable":
        return {}
    state = ctx.state_dict(key="model")
    keys = (f"image_encoder.neck.convs.{i}.conv.{field}" for i in (0, 1) for field in ("weight", "bias"))
    return {key: state[key] for key in keys}


def _captures(fn: types.FunctionType) -> dict[str, object]:
    """Packed weights in a replacement forward can live only in its closure, even under an autocast wrapper."""
    captured: dict[str, object] = {}
    for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True):
        with contextlib.suppress(ValueError):  # an empty cell, e.g. after del
            captured[name] = cell.cell_contents
    return captured


def _children(path: str, o: object) -> list[tuple[str, object]]:
    """Named references to follow, including packed weights bound into the runner's callables."""
    if isinstance(o, types.FunctionType):
        # Avoid globals and annotations. Follow only values captured by this callable.
        items = [(f"{path}.<closure>.{name}", v) for name, v in _captures(o).items()]
        items.extend([(f"{path}.__defaults__", o.__defaults__), (f"{path}.__kwdefaults__", o.__kwdefaults__)])
    elif isinstance(o, functools.partial):
        items = [(f"{path}.func", o.func), (f"{path}.args", o.args), (f"{path}.keywords", o.keywords)]
    elif isinstance(o, types.MethodType):
        items = [(f"{path}.__func__", o.__func__), (f"{path}.__self__", o.__self__)]
    elif isinstance(o, dict):
        items = [(f"{path}[#{i}]" if _is_id(k) else f"{path}[{k!r}]", v) for i, (k, v) in enumerate(o.items())]
    elif isinstance(o, (list, tuple)):
        items = [(f"{path}[{i}]", v) for i, v in enumerate(o)]
    elif isinstance(o, (set, frozenset)):
        return []
    elif hasattr(o, "__dict__"):
        items = [(f"{path}.{k}", v) for k, v in vars(o).items()]
    else:
        return []
    return items


def final_tensors(model: object, *, digest: bool = False) -> dict[str, Any]:
    """Every tensor reachable from the loaded model's runner, by attribute path (CPU copies).

    `digest`: the values are `_digest`s (see `compare_digests`) instead of tensors, for models too big to copy.
    """
    out: dict[str, Any] = {}
    seen: set[int] = set()
    cpu: dict[int, Any] = {}

    def walk(path: str, o: Any, depth: int) -> None:  # noqa: ANN401
        if isinstance(o, torch.Tensor):
            key = id(o)
            if key not in cpu:
                cpu[key] = _digest(o) if digest else o.detach().cpu().contiguous()
            out[path] = cpu[key]
            return
        if isinstance(o, _LEAF) or depth > _MAX_DEPTH or id(o) in seen:
            return
        seen.add(id(o))
        for p, v in _children(path, o):
            walk(p, v, depth + 1)

    walk("runner", model._runner, 0)  # noqa: SLF001 - the point is to see what the runner holds
    walk("checkpoint", _optional_weights(model), 0)
    return out


def compare(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Bit-for-bit comparison of two `final_tensors`; `identical` needs the same paths, dtypes, shapes and bits."""
    bad: list[str] = [f"{p}: only in one" for p in sorted(a.keys() ^ b.keys())]
    elems = 0
    for p in sorted(a.keys() & b.keys()):
        x, y = a[p], b[p]
        elems += x.numel()
        if x.dtype != y.dtype or x.shape != y.shape:
            bad.append(f"{p}: {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}")
        elif x.numel() and not torch.equal(x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)):
            n = int((x.reshape(-1).view(torch.uint8) != y.reshape(-1).view(torch.uint8)).sum())
            bad.append(f"{p}: {x.dtype}{tuple(x.shape)} differs ({n} bytes)")
    paths = sorted({b.split(": ")[0] for b in bad})
    return {
        "identical": not bad,
        "tensors": len(a),
        "elements": elems,
        "differences": len(bad),
        "first": bad[:6],
        "keep": keep_prefixes(paths),
    }


def compare_digests(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """The paths whose `final_tensors(digest=True)` differ (or exist on one side only)."""
    return sorted((a.keys() ^ b.keys()) | {p for p in a.keys() & b.keys() if a[p] != b[p]})


_MODULE = re.compile(r"\._modules\['([^']+)'\]")


def keep_prefixes(paths: list[str]) -> list[str]:
    """File-key prefixes to keep in float32 (`convert_fp16.py --keep`) for these differing runner tensors.

    The owning module and its siblings (a conv and its norm are folded together). Best effort: a path outside
    `runner.net._modules...` (a runner attribute) is listed as is, for a person to map.
    """
    out: set[str] = set()
    for p in paths:
        names = _MODULE.findall(p)
        if p.startswith("runner.net.") and names:
            out.add(".".join(names[:-1]) + "." if len(names) > 1 else names[0] + ".")
        else:
            out.add(p)
    return sorted(out)


def checkpoint_index(names: Sequence[str]) -> int:
    """Select a single checkpoint. A multi-file card can also contain pinned configs and tokenizer text."""
    if len(names) == 1:
        return 0
    candidates = [i for i, name in enumerate(names) if not name.endswith((".json", ".txt"))]
    checkpoints = (".safetensors", ".bin", ".pt", ".pth", ".ckpt")
    if len(candidates) != 1 or not names[candidates[0]].endswith(checkpoints):
        msg = f"expected one safetensors or PyTorch checkpoint and only .json or .txt companions, got {names}"
        raise ValueError(msg)
    return candidates[0]


def variant_checkpoint_index(variant: Variant) -> int:
    """A pinned copy identifies its own slot even with separate backbone and head checkpoints."""
    pinned = [i for i, spec in enumerate(variant.weights) if spec.fp16 is not None]
    if not pinned:
        return checkpoint_index([spec.name for spec in variant.weights])
    if len(pinned) != 1:
        msg = f"{variant.ref}: expected one FP16 copy, got {len(pinned)}"
        raise ValueError(msg)
    return pinned[0]


@contextlib.contextmanager
def original_weights() -> Iterator[None]:
    """Force the CLI or test baseline to use the original even if the FP16 copy is already cached.

    Keep the normal card loader active, including lazily loaded projections that a user override can bypass.
    """
    from fastforks._core import registry  # noqa: PLC0415

    weights = registry.weights

    def originals(*args: Any, **kwargs: Any) -> list[Path]:  # noqa: ANN401 - forward all registry options
        return weights(*args, **{**kwargs, "half": False})

    with patch.object(registry, "weights", originals):
        yield


@contextlib.contextmanager
def trial_weights(ref: str, weights: Path | None) -> Iterator[dict[str, str]]:
    """Expose the trial checkpoint beside the other verified files through load(weights=...)."""
    from fastforks._core import registry  # noqa: PLC0415

    if weights is None:
        with original_weights():
            yield {}
        return
    card, variant = registry.resolve_any(ref)
    if len(variant.weights) == 1 or weights.is_dir():
        yield {"weights": str(weights)}
        return
    names = [s.name for s in variant.weights]
    index = variant_checkpoint_index(variant)
    sources = registry.weights(card, variant)
    sources[index] = weights
    with tempfile.TemporaryDirectory() as tmp:
        for name, src in zip(names, sources, strict=True):
            target = Path(tmp) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                target.symlink_to(src.resolve())
            except OSError:  # Windows accounts without symlink privileges
                shutil.copyfile(src, target)
        yield {"weights": tmp}


def check(ref: str, fp16: Path, mode: str, fp32: Path | None = None) -> dict[str, Any]:
    """Load `ref` in `mode` from the float32 file (`fp32`: the card's) and from `fp16`; compare the runners."""
    import fastforks  # noqa: PLC0415

    dtypes: list[str] = []

    def tensors(weights: Path | None) -> dict[str, torch.Tensor]:
        with trial_weights(ref, weights) as opts:
            model = fastforks.load(ref, mode=mode, device="cuda", **opts)
            try:
                materialize(model)
                dtypes.append(model._runner.ctx.dtype)  # noqa: SLF001
                return final_tensors(model)
            finally:
                del model
                torch.cuda.empty_cache()

    a = tensors(fp32)
    b = tensors(fp16)
    return {"ref": ref, "mode": mode, "dtype": dtypes[-1], "file": fp16.name, **compare(a, b)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    ap.add_argument("ref")
    ap.add_argument("fp16", type=Path)
    ap.add_argument("--fp32", type=Path)
    ap.add_argument("--mode", action="append", default=[])
    ap.add_argument("--json", type=Path, help="append the rows to this file")
    a = ap.parse_args()
    import fastforks  # noqa: PLC0415

    card = fastforks.model_card(a.ref)
    modes = a.mode or [m for m in ("portable", "kernels") if m in card.modes]
    ok = True
    for mode in modes:
        row = check(a.ref, a.fp16, mode, a.fp32)
        ok &= row["identical"]
        line = json.dumps(row)
        print(line, flush=True)
        if a.json:
            with a.json.open("a") as f:
                f.write(line + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
