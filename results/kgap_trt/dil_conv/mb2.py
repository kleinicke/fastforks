"""Dilated convs of cnn_kernels models on the pinned `seg_conv` CUTLASS kernel (dilation, fp32 affine + ReLU epilogue,
fp16 accumulation) vs the current path (torch F.conv2d, fp32 accumulation, + the affine_act8 epilogue). Call shapes
recorded from one kernels call (`conv_raw`), then GPU time per shape (CUDA-graph replays of 20 calls, median of 7, us)
and the max error relative to an fp32 conv. usage: mb2.py REF:H:W ..."""
import collections
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import seg_conv
from fastforks.shared import cnn_kernels as ck

sys.path.insert(0, "results/kgap_trt/dfine_relu")
from mb import gpu_us  # noqa: E402

warnings.filterwarnings("ignore")
calls = collections.Counter()
mods = {}
_raw = ck.conv_raw
CL = torch.channels_last


def rec(m, x):
    if m.weight.dim() == 4 and tuple(m.dilation) != (1, 1):
        key = (tuple(x.shape), tuple(m.weight.shape), tuple(m.padding), tuple(m.stride), tuple(m.dilation), m.groups)
        calls[key] += 1
        mods[key] = m
    return _raw(m, x)


ck.conv_raw = rec
dev = torch.device("cuda")
lib = seg_conv.load(dev)
print(torch.cuda.get_device_name(), flush=True)
with torch.inference_mode():
    for spec in sys.argv[1:]:
        ref, h, w = spec.split(":")
        calls.clear()
        m = fastforks.load(ref, mode="kernels", device="cuda")
        args, kw = bench_inputs(m, BenchSize(int(h), int(w), 8))
        m(*args, **kw)
        torch.cuda.synchronize()
        ta = tb = 0.0
        print(f"== {ref} {h}x{w}: {sum(calls.values())} dilated calls", flush=True)
        for key, cnt in sorted(calls.items(), key=lambda kv: -kv[1] * kv[0][0][1] * kv[0][0][2] * kv[0][0][3]):
            xs, ws, pad, st, dil, g = key
            x = torch.randn(xs, device=dev).half().contiguous(memory_format=CL)
            wt = mods[key].weight.contiguous(memory_format=CL)
            k = ws[0]
            t = torch.randn(k, device=dev) * 0.1
            s = torch.rand(k, device=dev) + 0.5
            ref32 = torch.relu(F.conv2d(x.float(), wt.float(), None, st, pad, dil, g) * s[:, None, None] + t[:, None, None])
            ok = g == 1 and xs[1] % 8 == 0 and k % 8 == 0
            y = torch.empty_like(ref32, dtype=torch.half, memory_format=CL)

            def cur(x=x, wt=wt, s=s, t=t, st=st, pad=pad, dil=dil, g=g):
                return ck.epilogue(F.conv2d(x, wt, None, st, pad, dil, g), s, t, ck.ACT["relu"])

            def seg(x=x, wt=wt, y=y, s=s, t=t, st=st, pad=pad, dil=dil):
                return lib.conv(x, wt, y, s, t, None, padding=pad, stride=st, dilation=dil, act=1)

            sc = ref32.abs().max().item()
            ea = (cur().float() - ref32).abs().max().item() / sc
            t1 = gpu_us(cur)
            if ok and seg():
                eb = (y.float() - ref32).abs().max().item() / sc
                t2 = gpu_us(seg)
            else:
                eb, t2 = float("nan"), t1
            ta += cnt * t1
            tb += cnt * t2
            print(f"{xs} w{ws} p{pad} s{st} d{dil} g{g} x{cnt}: torch+ep {t1:.1f} seg_conv {t2:.1f} us; rel max err "
                  f"{ea:.1e} {eb:.1e}", flush=True)
        print(f"total {ref}: torch+ep {ta:.1f} seg_conv {tb:.1f} us", flush=True)
        del m
        torch.cuda.empty_cache()
