"""Dilated convs of the cnn_kernels models (u2net / isnet: torch fp16 conv, fp32 accumulation, + affine_act8): the call
shapes recorded from one kernels call, then GPU time per shape (CUDA-graph replays of 20 calls, median of 7, us) of
torch F.conv2d vs cudnn_hacc first plan vs tuned plan, and their errors vs an fp32 conv. usage: mb.py H W REF..."""
import collections
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import cudnn_hacc
from fastforks.shared import cnn_kernels as ck

sys.path.insert(0, "results/kgap_trt/dfine_relu")
from mb import gpu_us  # noqa: E402

warnings.filterwarnings("ignore")
h, w, refs = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
calls = collections.Counter()
mods = {}
_raw = ck.conv_raw


def rec(m, x):
    if tuple(m.dilation) != (1, 1):
        key = (tuple(x.shape), tuple(m.weight.shape), tuple(m.padding), tuple(m.stride), tuple(m.dilation))
        calls[key] += 1
        mods[key] = m
    return _raw(m, x)


ck.conv_raw = rec
print(torch.cuda.get_device_name(), flush=True)
with torch.inference_mode():
    for ref in refs:
        calls.clear()
        m = fastforks.load(ref, mode="kernels", device="cuda")
        args, kw = bench_inputs(m, BenchSize(h, w, 8))
        m(*args, **kw)
        torch.cuda.synchronize()
        tt = th = tu = 0.0
        print(f"== {ref} {h}x{w}: {sum(calls.values())} dilated calls", flush=True)
        for key, cnt in calls.items():
            xs, ws, pad, st, dil = key
            x = torch.randn(xs, device="cuda").half().contiguous(memory_format=torch.channels_last)
            wt = mods[key].weight
            ref32 = F.conv2d(x.float(), wt.float(), None, st, pad, dil)
            a = F.conv2d(x, wt, None, st, pad, dil)
            b = cudnn_hacc.conv_half_acc(x, wt, None, list(pad), list(st), list(dil))
            c = cudnn_hacc.conv_half_acc(x, wt, None, list(pad), list(st), list(dil), tune=True)
            sc = ref32.abs().max().item()
            e = [(v.float() - ref32).abs().max().item() / sc for v in (a, b, c)]
            t1 = gpu_us(lambda: F.conv2d(x, wt, None, st, pad, dil))
            t2 = gpu_us(lambda: cudnn_hacc.conv_half_acc(x, wt, None, list(pad), list(st), list(dil)))
            t3 = gpu_us(lambda: cudnn_hacc.conv_half_acc(x, wt, None, list(pad), list(st), list(dil), tune=True))
            tt += cnt * t1
            th += cnt * t2
            tu += cnt * t3
            print(f"{xs} w{ws} d{dil} x{cnt}: torch {t1:.1f} hacc {t2:.1f} tuned {t3:.1f} us; rel max err "
                  f"{e[0]:.1e} {e[1]:.1e} {e[2]:.1e}", flush=True)
        print(f"total {ref}: torch {tt:.1f} hacc {th:.1f} tuned {tu:.1f} us", flush=True)
        del m
        torch.cuda.empty_cache()
