"""sam-3d-body decoder keypoint sampling: `F.grid_sample` of [B, 1280, 32, 32] at 70 points as is (70 threads a person,
each looping the channels) vs channels as the batch (one thread per channel and point); bit-equality and speed.
usage: grid_probe.py"""
import statistics
import time

import torch
import torch.nn.functional as F


def timeit(fn, rounds=3, reps=20):
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return round(statistics.median(meds) * 1e3, 4)


def plain(features, crop):
    return F.grid_sample(features, (crop * 2)[:, :, None], align_corners=False)[..., 0].transpose(1, 2)


def per_channel(features, crop):
    b, c, h, w = features.shape
    grid = (crop * 2)[:, None, :, None].expand(b, c, -1, 1, 2).reshape(b * c, -1, 1, 2)
    out = F.grid_sample(features.reshape(b * c, 1, h, w), grid, align_corners=False)
    return out.view(b, c, -1).transpose(1, 2)


torch.manual_seed(0)
with torch.inference_mode():
    for b in (1, 2, 5, 15):
        features = torch.randn(b, 1280, 32, 32, device="cuda")
        crop = torch.rand(b, 70, 2, device="cuda") * 1.4 - 0.7  # some outside the crop (zeros padding)
        want, got = plain(features, crop), per_channel(features, crop)
        print(f"B={b} equal {torch.equal(want, got)} plain {timeit(lambda: plain(features, crop))} ms "
              f"per-channel {timeit(lambda: per_channel(features, crop))} ms", flush=True)
