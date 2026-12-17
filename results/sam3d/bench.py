"""SAM 3D Body speed + peak memory on the CUDA GPU (speed_check protocol).

    python results/sam3d/bench.py MODE [--people N] [--dtype float16] [--out rows.jsonl] [--profile]

MODE: portable | kernels | compile. Input: skimage camera.png (512x512) and N copies of the golden box, shifted.
First call, 3 warm-ups, peak reset, 3 rounds x median of 5 (synchronised). Run in a capped unit under gpulock-low.
"""

import argparse
import json
import statistics
import subprocess
import time

import numpy as np
import torch

import fastforks.pose as pose

BOX = [0.0, 62.0, 335.0, 510.0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("--people", type=int, default=1)
    p.add_argument("--dtype", default="float16")
    p.add_argument("--out", default="")
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    from PIL import Image

    img = np.array(Image.open("/home/florian/.cache/ff_r5_tmp/sam3d/camera.png").convert("L"))
    img = np.repeat(img[..., None], 3, -1)
    image = torch.from_numpy(img).permute(2, 0, 1).float().div(255).cuda()
    boxes = torch.tensor([BOX] * a.people, dtype=torch.float32).cuda()
    for i in range(a.people):
        boxes[i, [0, 2]] += i * 20.0
    t0 = time.perf_counter()
    m = pose.load("sam-3d-body-dinov3-h", mode="portable" if a.mode == "compile" else a.mode,
                  dtype=a.dtype, device="cuda")
    load_s = time.perf_counter() - t0
    if a.mode == "compile":  # `m.compile()` does not exist for this family (no single module): compile the networks
        est = m._runner.estimator
        est.backbone = torch.compile(est.backbone)
        for dec in (est.net.decoder, est.net.decoder_hand):
            for i, layer in enumerate(dec.layers):
                dec.layers[i] = torch.compile(layer)

    def call():
        with torch.inference_mode():
            return m(image, boxes=boxes)

    t = time.perf_counter(); call(); torch.cuda.synchronize(); first = time.perf_counter() - t
    peak_first = torch.cuda.max_memory_allocated() / 2**20
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rounds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            t = time.perf_counter(); call(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1e3)
        rounds.append(statistics.median(ts))
    row = {"model": "sam-3d-body-dinov3-h", "mode": a.mode, "dtype": a.dtype, "people": a.people,
           "input": "camera.png 512x512", "load_s": round(load_s, 2), "first_call_s": round(first, 3),
           "ms": round(statistics.median(rounds), 3), "rounds": [round(r, 3) for r in rounds],
           "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20), "peak_first_alloc_mb": round(peak_first),
           "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20), "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__,
           "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()}
    if a.profile:
        n = 5
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as prof:
            for _ in range(n):
                call()
            torch.cuda.synchronize()
        ev = [e for e in prof.key_averages() if e.device_time_total > 0]
        row["kernel_ms"] = round(sum(e.self_device_time_total for e in ev) / n / 1e3, 3)
        print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=35, max_name_column_width=70))
    print(json.dumps(row))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
