"""RIFE IFBlock / Head conv shapes (rife-4.25 at 1152x1920 padded): cudnn_hacc conv (bias fused) + add + leaky_relu_
(today's kernels path) vs one hitnet_conv launch (bias + residual + LeakyReLU 0.2 epilogue). GPU us per call (CUDA
graph of 20 calls, median of 7), max abs diff to an fp32 reference. usage: mb.py [ONLY_UNCOUNTED]"""
import sys

import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate
from fastforks.kernels import cudnn_hacc, hitnet_conv

sys.path.insert(0, "results/kgap_trt/dfine_relu")
from mb import gpu_us  # noqa: E402

dev = torch.device("cuda")
lib = hitnet_conv.load(dev)
cudnn_hacc.load(dev)
CL = torch.channels_last
torch.manual_seed(0)
print(torch.cuda.get_device_name(), flush=True)
# (name, C, K, H, W of the input, stride, residual, count per frame)
SHAPES = [
    ("lite b4 res C24", 24, 24, 288, 480, 1, True, 0), ("lite b0 res", 192, 192, 9, 15, 1, True, 0),
    ("720p b4 res", 32, 32, 192, 320, 1, True, 0), ("720p b3 res", 64, 64, 96, 160, 1, True, 0),
    ("b0 conv0b", 96, 192, 36, 60, 2, False, 1), ("b0 res", 192, 192, 18, 30, 1, True, 8),
    ("b1 conv0b", 64, 128, 72, 120, 2, False, 1), ("b1 res", 128, 128, 36, 60, 1, True, 8),
    ("b2 conv0b", 48, 96, 144, 240, 2, False, 1), ("b2 res", 96, 96, 72, 120, 1, True, 8),
    ("b3 conv0b", 32, 64, 288, 480, 2, False, 1), ("b3 res", 64, 64, 144, 240, 1, True, 8),
    ("b4 conv0b", 16, 32, 576, 960, 2, False, 1), ("b4 res", 32, 32, 288, 480, 1, True, 8),
    ("b1-4 conv0a 28->", 32, 64, 576, 960, 2, False, 0),  # C 28 is not 8 | C (here 32 as a stand-in)
    ("head cnn1/2", 16, 16, 576, 960, 1, False, 4),
]
tot_a = tot_b = 0.0
for name, c, k, h, w, st, res, cnt in SHAPES:
    if len(sys.argv) > 1 and cnt:
        continue
    x = torch.randn(1, c, h, w, device=dev).half().contiguous(memory_format=CL)
    wt = (torch.randn(k, c, 3, 3, device=dev) / (3 * c**0.5)).half().contiguous(memory_format=CL)
    b = (torch.randn(k, device=dev) * 0.1).half()
    ho, wo = (h - 1) // st + 1, (w - 1) // st + 1
    r = torch.randn(1, k, ho, wo, device=dev).half().contiguous(memory_format=CL) if res else None
    ref = F.conv2d(x.float(), wt.float(), b.float(), st, 1)
    ref = F.leaky_relu(ref + r.float() if res else ref, 0.2)
    y = torch.empty(1, k, ho, wo, device=dev, dtype=torch.float16, memory_format=CL)

    def old():
        with fp16_accumulate():
            o = cudnn_hacc.conv_half_acc(x, wt, b, (1, 1), (st, st), (1, 1), fuse_bias=True)
        if res:
            o = o + r
        return F.leaky_relu_(o, 0.2)

    def new():
        lib.conv(x, wt, b, r, y, (1, 1), (st, st), (1, 1), hitnet_conv.ACT_LEAKY)
        return y

    ea = (old().float() - ref).abs().max().item()
    eb = (new().float() - ref).abs().max().item()
    ta, tb = gpu_us(old), gpu_us(new)
    tot_a += cnt * ta
    tot_b += cnt * tb
    print(f"{name:18s} C{c} K{k} {h}x{w} s{st}: old {ta:7.1f} us (err {ea:.3g})  new {tb:7.1f} us (err {eb:.3g})  x{cnt}", flush=True)
print(f"per frame (counted shapes, one encode pair): old {tot_a / 1e3:.3f} ms new {tot_b / 1e3:.3f} ms", flush=True)
