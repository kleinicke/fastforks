"""GPU golden check of converted fp16 weights through the normal fastforks path (tests/test_golden.py helpers).

    FASTFORKS_GOLDEN_PATH=... python verify.py OUT_DIR ref [ref ...]   -> appends verify.jsonl

OUT_DIR holds `<ref>-fp16.safetensors` (what tools/fp16_autokeep.py --fold writes). A copy of
results/fp16_batch3/verify.py that logs to results/fp16_fold/verify.jsonl.

For each ref and each mode of its card: `load(ref, mode, device="cuda")` with the pinned original weights and with
`weights=<converted file>`, one call on the golden's input, `gpu_errors` against the golden (the bound
`test_gpu` asserts). Also the mean / max |fp16-file output - original output| of the primary output.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "tools")]
import torch  # noqa: E402

import test_golden as tg  # noqa: E402
from convert_fp16 import sha256  # noqa: E402
from fastforks._core import kernels, registry  # noqa: E402

COMMIT = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def one(ref: str, mode: str, want: dict, weights: str | None) -> tuple[dict, dict]:
    kernels.reset_fallbacks()
    opts = tg.options(ref, want) | ({"weights": weights} if weights else {})
    calls, backend = tg.run(ref, device="cuda", mode=mode, opts=opts, want=want, built=tg.gpu_built(ref, mode))
    out = tg.outputs(ref, want)
    rows, ok = [], True
    for i, got in enumerate(calls):
        try:
            tg._check(ref, mode, out, got, f"call {i + 1}: ")  # noqa: SLF001 - the test's own assertion
        except AssertionError as e:
            ok, rows = False, [*rows, f"FAIL {e}"]
    q = tg.gpu_errors(ref, mode, out, calls[-1])
    r = {
        "backend": backend.mode,
        "fallbacks": kernels.fallbacks(),
        "pass": ok and backend.mode == mode and not kernels.fallbacks(),
        "rows": {k: [round(float(x), 6) for x in v] for k, v in q["rows"].items()},
        "notes": rows,
    }
    return r, {k: v.float().cpu() if torch.is_tensor(v) else v for k, v in calls[-1].items()}


def main() -> None:
    out_dir, refs = Path(sys.argv[1]), sys.argv[2:]
    with (HERE / "verify.jsonl").open("a") as log:
        for ref in refs:
            v = next(v for t in registry.TASKS for _, v in registry.cards(t).values() if v.ref.split("@")[0] == ref)
            gref, fname = v.ref, f"{ref}-fp16.safetensors"
            try:
                want = tg.golden(gref)
            except Exception as e:  # noqa: BLE001 - a variant without a stored golden: identity only
                print(gref, "no golden:", type(e).__name__, flush=True)
                continue
            card = tg.API[tg.TASK[gref]].model_card(gref)
            sha = sha256(out_dir / fname)
            for mode in [m for m in ("portable", "kernels") if m in card.modes]:
                t0 = time.time()
                orig, o_maps = one(gref, mode, want, None)
                conv, c_maps = one(gref, mode, want, str(out_dir / fname))
                key = tg.primary(gref, tg.outputs(gref, want))
                d = {}
                if key in o_maps and key in c_maps and o_maps[key].shape == c_maps[key].shape:
                    diff = (c_maps[key] - o_maps[key]).abs()
                    d = {"key": key, "mean": float(diff.mean()), "max": float(diff.max())}
                r = {
                    "ref": gref,
                    "mode": mode,
                    "file": fname,
                    "sha256": sha,
                    "original": orig,
                    "fp16": conv,
                    "fp16_vs_original": d,
                    "pass": conv["pass"],
                    "commit": COMMIT,
                    "gpu": torch.cuda.get_device_name(),
                    "torch": torch.__version__,
                    "date": time.strftime("%Y-%m-%d %H:%M"),
                    "s": round(time.time() - t0, 1),
                }
                log.write(json.dumps(r) + "\n")
                log.flush()
                print(gref, mode, "PASS" if r["pass"] else "FAIL", conv["rows"], "orig", orig["rows"], d, flush=True)
                del o_maps, c_maps
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
