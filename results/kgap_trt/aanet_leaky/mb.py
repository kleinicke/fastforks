"""hitnet_conv tile configs on aanet's refinement block convs (32 -> 32, 3x3, dilation 1/2/4/8, bias + residual +
LeakyReLU 0.2): the fixed rule (analytic iterator for dilation > 1: cfg 113) vs the optimized iterator (cfg 13 / 15).
GPU us per call (CUDA graph of 20 calls, median of 7) and max abs error vs the fp32 reference. usage: mb.py"""
import sys

import torch
import torch.nn.functional as F

from fastforks.kernels import hitnet_conv

sys.path.insert(0, "results/kgap_trt/dfine_relu")
from mb import gpu_us  # noqa: E402

dev = torch.device("cuda")
lib = hitnet_conv.load(dev)
CL = torch.channels_last
torch.manual_seed(0)
print(torch.cuda.get_device_name(), flush=True)
for h, w in ((576, 960), (288, 480), (1104, 1920)):
    for d in (1, 2, 4, 8):
        x = torch.randn(1, 32, h, w, device=dev).half().contiguous(memory_format=CL)
        r = torch.randn_like(x)
        wt = (torch.randn(32, 32, 3, 3, device=dev) * 0.06).half().contiguous(memory_format=CL)
        b = (torch.randn(32, device=dev) * 0.1).half()
        ref = F.leaky_relu(F.conv2d(x.float(), wt.float(), b.float(), 1, d, d) + r.float(), 0.2)
        y = torch.empty_like(x)
        row = []
        for cfg in (-1, 13, 15, 113):
            def f(cfg=cfg):
                return lib.lib.hitnet_conv(cfg, x.data_ptr(), wt.data_ptr(), 1, h, w, 32, 32, 3, 3, d, d, 1, 1, d, d,
                                           b.data_ptr(), r.data_ptr(), y.data_ptr(), 7, torch.cuda.current_stream().cuda_stream)
            y.zero_()
            rc = f()
            torch.cuda.synchronize()
            if rc:
                row.append(f"cfg {cfg}: rc {rc}")
                continue
            err = (y.float() - ref).abs().max().item()
            row.append(f"cfg {cfg}: {gpu_us(f):.1f} us err {err:.3g}")
        print(f"{h}x{w} d{d}: " + "; ".join(row), flush=True)
