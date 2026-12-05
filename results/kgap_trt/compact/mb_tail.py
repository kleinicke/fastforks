"""Microbench: realesr-general-x4v3's tail at 512x512. (a) the 64 -> 48 output conv: cuDNN fp16-accumulate conv
+ bias add (current) vs sr_conv with the bias in the epilogue (leaky slope 1 = identity); (b) the restoration output
step: float32 cast then clamp (current, `_check_outputs` + `clamp`) vs one clamp written into a float32 tensor.
Times in ms (median of 7 x 5 calls). usage: mb_tail.py"""
import warnings

import torch

import fastforks
from fastforks._core.half import fp16_accumulate
from fastforks.kernels import cudnn_hacc, sr_conv

warnings.filterwarnings("ignore")
m = fastforks.load("realesr-general-x4v3", mode="kernels", device="cuda")
net = m._runner.net
conv = net.body[-1]
dev = torch.device("cuda")
torch.manual_seed(0)
y = torch.randn(1, 64, 512, 512, device=dev).half().contiguous(memory_format=torch.channels_last).mul_(0.5)
lib = sr_conv.load(dev)


def cur():
    return torch.nn.Conv2d.forward(conv, y)  # overridden: _hacc_conv


def new():
    out = y.new_empty((1, 512, 512, conv.out_channels)).permute(0, 3, 1, 2)
    return lib.conv(y, conv.weight, conv.bias, out, scale=1.0)


img = torch.rand(1, 3, 2048, 2048, device=dev).mul_(1.2).sub_(0.1).half().contiguous(memory_format=torch.channels_last)


def post_cur():
    return img.float().clamp(0, 1)


_lo = torch.zeros(1, device=dev)
_hi = torch.ones(1, device=dev)


def post_new():  # float32 bounds with a dimension promote the clamp to float32: one pass, cast on load
    return torch.clamp(img, _lo, _hi)


def t(fn, k=5, r=7):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(r):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(k):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / k)
    return sorted(ts)[r // 2]


with torch.inference_mode(), fp16_accumulate():
    a, b = cur(), new()
    print(f"conv cur {t(cur):.3f} ms  new {t(new):.3f} ms  max |diff| {(a.float() - b.float()).abs().max().item():.3e}"
          f"  ref max {a.abs().max().item():.2f}", flush=True)
    a, b = post_cur(), post_new()
    print(f"post cur {t(post_cur):.3f} ms  new {t(post_new):.3f} ms  equal {torch.equal(a, b)}  "
          f"strides {a.stride()} {b.stride()}", flush=True)
