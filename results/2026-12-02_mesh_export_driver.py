"""tools/speed_check.py on the two mesh pose families: compile / tensorrt rows of their new `module()`, plus an A/B.

    python results/2026-12-02_mesh_export_driver.py run --out ROWS --force --prefix gpulock-low [--modes ...]

Inputs as the floor rows: gem-x-body on speed_check's synthetic pose input (one box per 128 px: 360x640 -> 5 people,
1080x1920 -> 15), sam-3d-body-dinov3-h on scikit-image camera.png 512x512 (grey, 3 channels) with the golden box
0,62,335,510 (results/sam3d/bench.py). Jobs carry a `dtype` (portable fp32 / fp16; kernels its own fp16); speed_check
itself loads every mode at the card's default dtype. tensorrt times the engine of `module()` at the crops one timed
call gives the network (gem-x: one chunk of 5 or 8 crops 256x256; sam3d: the body crop 512x512, backbone only).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import speed_check as sc  # noqa: E402

CAMERA = Path("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png")
BOX = [0.0, 62.0, 335.0, 510.0]
SCENE = "camera.png (scikit-image), one person (golden box 0,62,335,510)"
GEMX, SAM3D = "gem-x-body", "sam-3d-body-dinov3-h"
sc.SCENES["camera.png"] = CAMERA


def _job(ref, mode, labels, dtype=None):
    scene = SCENE if ref == SAM3D else ""
    job = {"ref": ref, "task": "pose", "mode": mode, "inputs": [{"label": x, "scene": scene} for x in labels]}
    return job | ({"dtype": dtype} if dtype else {})


SMALL, BIG = "360x640", "1080x1920"
JOBS = [
    # A/B on the new code (floor rows: docs/data/speed.jsonl)
    _job(GEMX, "portable", [SMALL, BIG], "float32"),
    _job(GEMX, "kernels", [SMALL, BIG]),
    _job(SAM3D, "portable", ["512x512"], "float32"),
    _job(SAM3D, "portable", ["512x512"], "float16"),
    _job(SAM3D, "kernels", ["512x512"]),
    # compile: one process per dtype, cold caches
    _job(GEMX, "compile", [SMALL, BIG], "float16"),
    _job(GEMX, "compile", [SMALL, BIG], "float32"),
    _job(SAM3D, "compile", ["512x512"], "float16"),
    _job(SAM3D, "compile", ["512x512"], "float32"),
    # tensorrt: trt_step times the first input only
    _job(GEMX, "tensorrt", [SMALL], "float16"),
    _job(GEMX, "tensorrt", [BIG], "float16"),
    _job(GEMX, "tensorrt", [SMALL], "float32"),
    _job(SAM3D, "tensorrt", ["512x512"], "float16"),
    _job(SAM3D, "tensorrt", ["512x512"], "float32"),
]


def jobs(only=(), modes=sc.MODES):
    return [j for j in JOBS if j["mode"] in set(modes) and (not only or j["ref"] in only)]


_orig_inputs, _orig_job = sc.lib_inputs, sc._lib_job


def lib_inputs(model, task, ref, inp):
    if ref == SAM3D:
        import numpy as np
        import torch
        from PIL import Image

        grey = np.asarray(Image.open(CAMERA).convert("L"))
        image = torch.from_numpy(np.repeat(grey[..., None], 3, -1)).permute(2, 0, 1).float().div(255).cuda()
        return (image,), {"boxes": torch.tensor([BOX], dtype=torch.float32, device="cuda")}
    return _orig_inputs(model, task, ref, inp)


def _lib_job(spec):
    import fastforks.pose as task

    load = task.load
    if spec.get("dtype"):
        task.load = lambda *a, **k: load(*a, dtype=spec["dtype"], **k)
    try:
        return _orig_job(spec)
    finally:
        task.load = load


sc.jobs, sc.lib_inputs, sc._lib_job = jobs, lib_inputs, _lib_job
sc.__file__ = __file__
if __name__ == "__main__":
    sys.exit(sc.main())
