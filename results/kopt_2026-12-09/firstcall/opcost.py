"""First-use cost of common CUDA ops in a fresh process (after context + the existing warm-up steps).

Per op: ms of the 1st call in dtype A, the 1st call in dtype B (same op, other template instance), a 2nd call in A.
If B is cheap after A, the cost is per kernel module (a warm-up of one instance covers the others).
usage: opcost.py [nowarm]
"""

from __future__ import annotations

import sys
import time

import torch
import torch.nn.functional as F

from fastforks._core import warmup

dev = torch.device("cuda")
t0 = time.perf_counter()
torch.ones(1, device=dev)
torch.cuda.synchronize()
print(f"context {1e3 * (time.perf_counter() - t0):.0f} ms")
if "nowarm" not in sys.argv:
    t0 = time.perf_counter()
    warmup._ops(dev, __import__("threading").Event())
    torch.cuda.synchronize()
    print(f"existing warm-up steps {1e3 * (time.perf_counter() - t0):.0f} ms")


def x(dt, *shape):
    return torch.rand(*shape or (64, 64), device=dev).to(dt)


OPS = {
    "pow2": lambda d: x(d).pow(2),
    "pow.5": lambda d: x(d).pow(0.5),
    "topk": lambda d: x(d, 4, 300).topk(10, -1),
    "vector_norm": lambda d: torch.linalg.vector_norm(x(d), dim=-1),
    "addcmul_": lambda d: x(d).addcmul_(x(d), x(d)),
    "div_": lambda d: x(d).div_(x(d)),
    "clamp_": lambda d: x(d).clamp_(0.1, 0.9),
    "all": lambda d: (x(d) > 0).all(),
    "max": lambda d: x(d).max(-1),
    "amax": lambda d: x(d).amax(-1),
    "sum": lambda d: x(d).sum(-1),
    "mean": lambda d: x(d).mean(-1),
    "exp": lambda d: x(d).exp(),
    "log": lambda d: x(d).log(),
    "sigmoid": lambda d: x(d).sigmoid(),
    "silu": lambda d: F.silu(x(d)),
    "relu_": lambda d: x(d).relu_(),
    "rsub": lambda d: 1 - x(d),
    "add_": lambda d: x(d).add_(x(d)),
    "argsort": lambda d: x(d).argsort(-1),
    "index_select": lambda d: x(d).index_select(0, torch.arange(8, device=dev)),
    "nonzero": lambda d: (x(d) > 0.5).nonzero(),
    "flip": lambda d: x(d).flip(-1),
    "cat": lambda d: torch.cat([x(d), x(d)], 1),
    "upsample_nearest": lambda d: F.interpolate(x(d, 1, 8, 16, 16), scale_factor=2),
    "adaptive_avg_pool": lambda d: F.adaptive_avg_pool2d(x(d, 1, 8, 16, 16), 1),
    "batch_norm": lambda d: F.batch_norm(x(d, 1, 8, 16, 16), x(d, 8), x(d, 8)),
    "where": lambda d: torch.where(x(d) > 0.5, x(d), 0.0),
    "softmax": lambda d: x(d).softmax(-1),
    "linear": lambda d: F.linear(x(d, 300, 256), x(d, 256, 256)),
    "conv1x1": lambda d: F.conv2d(x(d, 1, 64, 40, 40), x(d, 64, 64, 1, 1)),
    "conv3x3s2": lambda d: F.conv2d(x(d, 1, 64, 80, 80), x(d, 128, 64, 3, 3), stride=2, padding=1),
    "convdw": lambda d: F.conv2d(x(d, 1, 64, 40, 40), x(d, 64, 1, 5, 5), padding=2, groups=64),
    "conv3x3big": lambda d: F.conv2d(x(d, 1, 256, 60, 80), x(d, 256, 256, 3, 3), padding=1),
    "fft": lambda d: torch.fft.rfftn(x(torch.float32, 1, 64, 32, 32), dim=(-2, -1)),
}


def ms(f):
    torch.cuda.synchronize()
    t = time.perf_counter()
    f()
    torch.cuda.synchronize()
    return 1e3 * (time.perf_counter() - t)


x(torch.float16), x(torch.float32)  # rand + cast kernels
tot = 0.0
with torch.inference_mode():
    for name, op in OPS.items():
        a = ms(lambda: op(torch.float16))
        b = ms(lambda: op(torch.float32))
        c = ms(lambda: op(torch.float16))
        tot += a
        print(f"{name:18s} fp16 1st {a:7.1f}  fp32 1st {b:7.1f}  fp16 2nd {c:6.2f}")
print(f"sum of fp16 first calls {tot:.0f} ms")
