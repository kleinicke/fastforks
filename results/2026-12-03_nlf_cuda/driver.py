"""tools/speed_check.py on nlf-l (jobs bootstrapped here; floor rows come from `export`).

    python results/2026-12-03_nlf_cuda/driver.py run --out ROWS --force --prefix gpulock-low [--modes ...]

Inputs: speed_check's synthetic pose input (one box per 128 px of width: 360x640 -> 5 people, 1080x1920 -> 15).
Jobs carry a dtype (portable fp32 / fp16); tensorrt times the first input only.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import speed_check as sc  # noqa: E402

REF = "nlf-l"
SMALL, BIG = "360x640", "1080x1920"


def _job(mode, labels, dtype):
    return {"ref": REF, "task": "pose", "mode": mode, "dtype": dtype, "inputs": [{"label": x, "scene": ""} for x in labels]}


JOBS = [
    _job("portable", [SMALL, BIG], "float32"),
    _job("portable", [SMALL, BIG], "float16"),
    _job("compile", [SMALL, BIG], "float16"),
    _job("compile", [SMALL, BIG], "float32"),
    _job("tensorrt", [SMALL], "float16"),
    _job("tensorrt", [BIG], "float16"),
    _job("tensorrt", [SMALL], "float32"),
]


def jobs(only=(), modes=sc.MODES):
    return [j for j in JOBS if j["mode"] in set(modes) and (not only or j["ref"] in only)]


_orig_job = sc._lib_job


def _lib_job(spec):
    import fastforks.pose as task

    load = task.load
    if spec.get("dtype"):
        task.load = lambda *a, **k: load(*a, dtype=spec["dtype"], **k)
    try:
        return _orig_job(spec)
    finally:
        task.load = load


sc.jobs, sc._lib_job = jobs, _lib_job
sc.__file__ = __file__
if __name__ == "__main__":
    sys.exit(sc.main())
