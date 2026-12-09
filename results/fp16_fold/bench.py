"""Load / first call / steady state / peak memory of a float16 copy vs its pre-folded successor (CUDA, float16).

    python results/fp16_fold/bench.py OUT_DIR REF [REF ...]   -> appends results/fp16_fold/bench.jsonl

Per ref and mode of its card, in one process, alternating twice: `load(ref, mode, device="cuda", dtype=float16)` with
the card's float16 copy (`old`) and with `weights=OUT_DIR/<ref>-fp16.safetensors` (`folded`, tools/fp16_autokeep.py
--fold), then `tools/speed_check.py measure` on the task's standard floor input. Run under gpulock.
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
sys.path[:0] = [str(ROOT / "tools")]
import torch  # noqa: E402

import fastforks  # noqa: E402
import speed_check as sc  # noqa: E402

COMMIT = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def one(ref: str, mode: str, task: str, inp: dict, weights: str | None) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model = fastforks.load(ref, mode=mode, device="cuda", dtype=torch.float16, **({"weights": weights} if weights else {}))
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    args, kw = sc.lib_inputs(model, task, ref, inp)
    row = {"load_s": round(load_s, 3), **sc.measure(lambda: model(*args, **kw))}
    del model, args, kw
    return row


def main() -> None:
    out_dir, refs = Path(sys.argv[1]), sys.argv[2:]
    with (HERE / "bench.jsonl").open("a") as log:
        for ref in refs:
            folded = str(out_dir / f"{ref}-fp16.safetensors")
            for job in sc.jobs(only=[ref]):
                std = next((i for i in job["inputs"] if i["label"] == sc.STANDARD.get(job["task"], sc.STD_DEFAULT)), job["inputs"][-1])
                for rep in range(2):
                    for name, w in (("old", None), ("folded", folded)):
                        r = one(ref, job["mode"], job["task"], std, w)
                        row = {"ref": ref, "mode": job["mode"], "file": name, "rep": rep, "input": std["label"], **r,
                               "commit": COMMIT, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                               "date": time.strftime("%Y-%m-%d %H:%M")}
                        print(json.dumps(row), flush=True)
                        log.write(json.dumps(row) + "\n")
                        log.flush()


if __name__ == "__main__":
    main()
