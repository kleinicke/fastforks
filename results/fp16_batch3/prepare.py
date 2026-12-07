"""prepare.py OUT_DIR REF [--json FILE]: the flat float32 safetensors copy of a pickle checkpoint, as the loader reads it.

CPU only. Loads REF on the CPU with `Runner.state_dict` / `state_arrays` recorded (path, key, strip, extra), refuses a
model whose weights are not read through them exactly once-per-file with one (key, strip) and no extra globals, and
writes OUT_DIR/<ref>-flat.safetensors with `tools/flatten_checkpoint.py` (read with torch.load(weights_only=True)).
Prints / appends one JSON row: {ref, ok, key, strip, flat_bytes, ...} or {ref, ok: false, why}.
"""
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "src")]
import torch  # noqa: E402

import flatten_checkpoint  # noqa: E402
import fastforks  # noqa: E402
from fastforks._core import checkpoint, np_checkpoint, registry  # noqa: E402


def main() -> None:
    out_dir, ref = Path(sys.argv[1]), sys.argv[2]
    jf = Path(sys.argv[sys.argv.index("--json") + 1]) if "--json" in sys.argv else None
    calls = []
    o1, o2 = checkpoint.load_state_dict, np_checkpoint.load_arrays

    def w1(path, *, key=None, strip="module.", extra=None):
        r = o1(path, key=key, strip=strip, extra=extra)
        calls.append(("state_dict", Path(path), key, strip, bool(extra), [k for k, v in r.items() if not torch.is_tensor(v)]))
        return r

    def w2(path, *, key=None, strip="module.", extra=None):
        r = o2(path, key=key, strip=strip, extra=extra)
        calls.append(("arrays", Path(path), key, strip, bool(extra), []))
        return r

    checkpoint.load_state_dict, np_checkpoint.load_arrays = w1, w2
    row = {"ref": ref, "ok": False, "date": time.strftime("%Y-%m-%d %H:%M")}
    try:
        v = next(v for t in registry.TASKS for _, v in registry.cards(t).values() if v.ref.split("@")[0] == ref)
        (spec,) = v.weights
        card = fastforks.model_card(ref)
        mode = "portable" if "portable" in card.modes else card.modes[0]
        err = None
        try:
            m = fastforks.load(ref, mode=mode, device="cpu")
            del m
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:200]}"
        card_path = registry.weights(card, v)[0]
        mine = [c for c in calls if c[1] == card_path]
        sig = {(c[2], c[3], c[4]) for c in mine}
        if not mine:
            row["why"] = f"the family does not read the weights through the shared loader (load: {err})"
        elif len(sig) != 1:
            row["why"] = f"the weights are read with different key/strip arguments: {sorted(map(str, sig))}"
        elif next(iter(sig))[2]:
            row["why"] = "the loader needs extra unpickling globals (not weights_only)"
        elif any(c[5] for c in mine):
            row["why"] = f"non-tensor entries in the state dict: {mine[0][5][:5]}"
        elif err:
            row["why"] = f"load on the CPU failed: {err}"
        else:
            key, strip, _ = next(iter(sig))
            key = (key,) if isinstance(key, str) else tuple(key or ())
            flat = out_dir / f"{ref}-flat.safetensors"
            r = flatten_checkpoint.flatten(card_path, flat, key, strip)
            row.update(ok=not r["non_tensor_entries"], key=list(key), strip=strip, flat=str(flat), flat_bytes=flat.stat().st_size,
                       tensors=r["tensors"], orig_bytes=card_path.stat().st_size, calls=len(mine), mode=mode)
            if r["non_tensor_entries"]:
                row["why"] = f"non-tensor entries: {r['non_tensor_entries'][:5]}"
    except Exception as e:  # noqa: BLE001
        row["why"] = f"{type(e).__name__}: {str(e)[:300]}"
    line = json.dumps(row)
    print(line, flush=True)
    if jf:
        with jf.open("a") as f:
            f.write(line + "\n")
    sys.exit(0 if row["ok"] else 1)


if __name__ == "__main__":
    main()
