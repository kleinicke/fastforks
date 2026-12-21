"""sam3 DETR encoder self-attention (head dim 32, 5184 tokens at 1024) on real q / k / v: SDPA vs flash_hacc (d=32
zero-padded to 64; fp32 / fp16 scores). Speed (median of 3 x median of 20), max |diff| to float32 SDPA, max |q.k|.
usage: attn_probe.py"""
import statistics
import time
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import bench_inputs
from fastforks.kernels import flash_hacc

warnings.filterwarnings("ignore")
m = fastforks.load("sam3", mode="portable", device="cuda", dtype=torch.float16)
flash_hacc.load(torch.device("cuda"))
caught = []
sdpa = F.scaled_dot_product_attention


def grab(q, k, v, *a, **kw):
    if q.shape[2] == k.shape[2] and q.shape[2] > 1000 and q.shape[-1] == 32 and len(caught) < 6:  # noqa: PLR2004
        caught.append((q.clone(), k.clone(), v.clone()))
    return sdpa(q, k, v, *a, **kw)


class S:
    height = width = 1024


args, kw = bench_inputs(m, S)
F.scaled_dot_product_attention = grab
with torch.inference_mode():
    m(*args, **kw)
F.scaled_dot_product_attention = sdpa
print("caught", len(caught), tuple(caught[0][0].shape), caught[0][0].stride())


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


with torch.inference_mode():
    for i, (q, k, v) in enumerate(caught):
        want = sdpa(q.float(), k.float(), v.float())
        qk = (q.float() @ k.float().transpose(-1, -2)).abs().max().item()
        fns = {
            "sdpa": lambda q=q, k=k, v=v: sdpa(q, k, v),
            "hacc_s32": lambda q=q, k=k, v=v: flash_hacc.attention(q, k, v),
            "hacc_s16": lambda q=q, k=k, v=v: flash_hacc.attention(q, k, v, fp16_scores=True),
            "hacc_s32_t1": lambda q=q, k=k, v=v: flash_hacc.attention(q, k, v, tiles=1),
        }
        row = [f"layer {i} max|q.k| {qk:.1f}"]
        for name, fn in fns.items():
            for _ in range(3):
                fn()
            got = fn().float()
            row.append(f"{name} {timeit(fn)} ms diff {(got - want).abs().max().item():.3g}")
        print(" | ".join(row), flush=True)
