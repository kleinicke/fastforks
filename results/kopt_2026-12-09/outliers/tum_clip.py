"""Bench the archived 88-frame TUM RGB-D comparison workload in current eager modes."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import speed_check
from fastforks import depth


def clip(height, width):
    root = Path(os.environ["FASTFORKS_DATA"]) / "multiview/tum_independent/rgbd_dataset_freiburg1_room"
    rgb = [line.split()[1] for line in (root / "rgb.txt").read_text().splitlines() if line and not line.startswith("#")][:88]
    assert len(rgb) == 88
    frames = np.empty((88, height, width, 3), dtype=np.uint8)
    for index, file in enumerate(rgb):
        frame = cv2.imread(str(root / file), cv2.IMREAD_COLOR)
        assert frame is not None and frame.shape == (480, 640, 3), (index, file)
        if (height, width) != (480, 640):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)
        frames[index] = frame[..., ::-1]
    return frames


def measure(ref, mode, size):
    height, width = map(int, size.split("x"))
    torch.manual_seed(0)
    torch.cuda.init()
    t0 = time.perf_counter()
    model = depth.load(ref, mode=mode, dtype="float16", device="cuda")
    torch.cuda.synchronize()
    load_s = round(time.perf_counter() - t0, 2)
    assert (model.backend.mode, model.backend.dtype) == (mode, "float16")
    rgb = clip(height, width)
    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
    frames = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2).to(torch.float32).div_(255)
    del rgb

    def run():
        result = model.video(frames)
        return result.depth if "metric" in ref else result.inverse_depth

    speed_check.WARMUP, speed_check.RUNS, speed_check.ROUNDS = 1, 3, 1
    values = speed_check.measure(run)
    sample = run()
    assert sample is not None and sample.shape == (88, height, width)
    assert torch.isfinite(sample).all()
    scene = "TUM RGB-D fr1_room, first 88 frames"
    if size != "480x640":
        scene += " (bicubic upscaled)"
    row = {
        "ref": ref, "task": "depth", "mode": mode, "input": f"88x{size}", "frames": 88, "scene": scene,
        "protocol": "one video per call (4 windows of 32 frames), first call, 1 warm-up, peak reset, median of 3; ms per video",
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "date": "2026-12-09",
        "commit": speed_check._commit(), "backend": {"mode": mode, "dtype": "float16", "kernels": list(model.backend.kernels)},
        "load_s": load_s, "input_sha256": digest,
        "note": "Float32 CUDA RGB frames in [0, 1] to depth on the device; 88-frame public video API.",
        **values,
    }
    filename = f"tum-{ref}-{mode}-{size}.json"
    (Path(os.environ["OUT_DIR"]) / filename).write_text(json.dumps(row, indent=2) + "\n")
    print(ref, mode, size, values["ms"], values["peak_alloc_mb"], values["peak_reserved_mb"], digest, flush=True)


if __name__ == "__main__":
    measure(*sys.argv[1:])
