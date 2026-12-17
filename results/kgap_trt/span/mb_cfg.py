"""sr_conv tile configs for SPAN's 48 -> 48 3x3 convs (silu / gate / bias-only epilogues) vs cudnn_hacc, 512x512.
usage: mb_cfg.py [C K H W [CFGS]]"""
import ctypes
import statistics
import sys

import torch

from fastforks._core.kernels import current_stream
from fastforks.kernels import cudnn_hacc, sr_conv
from fastforks.kernels.sr_conv import SrArgs, _pixel_stride

c, k, h, w = (int(v) for v in sys.argv[1:5]) if len(sys.argv) > 4 else (48, 48, 512, 512)
dev = torch.device("cuda")
torch.manual_seed(0)
lib = sr_conv.load(dev)
cudnn_hacc.load(dev)
cl = torch.channels_last
x = torch.randn(1, c, h, w, device=dev, dtype=torch.half).contiguous(memory_format=cl)
g = torch.randn(1, k, h, w, device=dev, dtype=torch.half).contiguous(memory_format=cl)
wt = (torch.randn(k, c, 3, 3, device=dev, dtype=torch.half) * 0.05).contiguous(memory_format=cl)
b = torch.randn(k, device=dev, dtype=torch.half) * 0.1
pr = torch.rand(k, device=dev, dtype=torch.half) * 0.3
out = torch.empty(1, k, h, w, device=dev, dtype=torch.half).contiguous(memory_format=cl)


MODES = ("bias", "leaky", "prelu", "silu", "gate")
CFGS = tuple(int(v) for v in sys.argv[5].split(",")) if len(sys.argv) > 5 else (1, 2, 3, 4, 5, 6, 7, 8, 9)


def run(cfg, mode):
    e = SrArgs(0, 1.0, 0.2, b.data_ptr(), out.data_ptr(), _pixel_stride(out))
    if mode == "leaky":
        e.scale = 0.2
    if mode == "prelu":
        e.mode, e.r = 2, pr.data_ptr()
    if mode == "silu":
        e.mode = 3
    if mode == "gate":
        e.mode, e.r, e.rs = 4, g.data_ptr(), _pixel_stride(g)
    rc = lib.lib.sr_conv3x3(cfg, x.data_ptr(), _pixel_stride(x), wt.data_ptr(), 1, h, w, c, k, ctypes.byref(e), current_stream())
    assert rc == 0, rc


def bench(fn):
    for _ in range(3):
        fn()
    meds = []
    for _ in range(3):
        ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(5)]
        for s, t in ev:
            s.record()
            for _ in range(10):
                fn()
            t.record()
        torch.cuda.synchronize()
        meds.append(statistics.median(s.elapsed_time(t) / 10 for s, t in ev))
    return statistics.median(meds)


with torch.inference_mode():
    ref = {}
    for mode in MODES:
        run(9, mode)
        ref[mode] = out.clone()
    print(f"{c}->{k} {h}x{w} cudnn_hacc conv+bias {bench(lambda: cudnn_hacc.conv_half_acc(x, wt, b, (1, 1), (1, 1))):.4f} ms")
    for cfg in CFGS:
        row = []
        for mode in MODES:
            t = bench(lambda: run(cfg, mode))
            d = (out.float() - ref[mode].float()).abs().max().item()
            row.append(f"{mode} {t:.4f} ms (diff {d:.1e})")
        print(f"cfg {cfg}: " + "  ".join(row))
