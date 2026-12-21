"""NLF-L CUDA vs CPU fp32 (same code, golden-checked on CPU): deviation of every output on camera.png, one box."""
import json, sys
import numpy as np, torch
from PIL import Image
from fastforks import pose
IMG = "/home/florian/projects/experiments/017-fastforks-lib/fastforks/.venv/lib/python3.12/site-packages/skimage/data/camera.png"
BOX = [0.0, 62.0, 335.0, 510.0]
img = np.asarray(Image.open(IMG).convert("RGB")); boxes = np.array([BOX], np.float32)
def run(device, dtype, compile=False):
    m = pose.load("nlf-l@1", device=device, dtype=dtype)
    if compile: m.compile()
    r = m(img, boxes=boxes)
    return {k: np.asarray(getattr(r, k).float().cpu()) for k in ("keypoints","keypoints_3d","translation","focal","keypoint_uncertainties","keypoint_scores")}
ref = run("cpu", "float32"); np.savez("/home/florian/.cache/ff_r5_tmp/tmp_nlf/ref_cpu.npz", **ref)
out = {}
for dt in ("float32", "float16"):
    got = run("cuda", dt)
    out[dt] = {k: [float(np.abs(got[k]-ref[k]).mean()), float(np.percentile(np.abs(got[k]-ref[k]),99)), float(np.abs(got[k]-ref[k]).max())] for k in ref}
    torch.cuda.empty_cache()
print(json.dumps(out, indent=1))
