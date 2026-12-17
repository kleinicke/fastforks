"""Dense ReLU conv shapes of the D-FINE backbones (kernels, 800x1344 bench input -> 640x640 net input) and per shape
GPU us of cudnn_convolution_relu (current) vs fvm_conv conv_fused act=1 (tile rule), CUDA graph of 20 calls, median of
7. usage: shapes.py REF..."""
import collections
import sys
import warnings

import torch

import fastforks
from fastforks._core.bench import bench_inputs
from fastforks._optimize.conv_ops import conv_fused
from fastforks.detection import _convs

warnings.filterwarnings("ignore")
dev = torch.device("cuda")
seen = collections.Counter()
_orig = _convs.DepthwiseConvs.conv_relu


def rec(self, c, x):
    if _convs._fvm_ok(c):
        seen[(c.in_channels, c.out_channels, c.kernel_size[0], c.stride[0], c.padding[0], x.shape[2], x.shape[3])] += 1
    return _orig(self, c, x)


_convs.DepthwiseConvs.conv_relu = rec


class S:
    height, width = 800, 1344


sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mb import gpu_us  # noqa: E402

per_ref = {}
with torch.inference_mode():
    for ref in sys.argv[1:]:
        seen.clear()
        m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
        args, kw = bench_inputs(m, S)
        m(*args, **kw)
        torch.cuda.synchronize()
        per_ref[ref] = dict(seen)
        del m
        torch.cuda.empty_cache()
    shapes = sorted({s for d in per_ref.values() for s in d})
    t = {}
    for c, k, r, st, p, h, w in shapes:
        x = (torch.randn(1, c, h, w, device=dev) * 0.5).half().contiguous(memory_format=torch.channels_last)
        wt = (torch.randn(k, c, r, r, device=dev) / (c * r * r) ** 0.5).half().contiguous(memory_format=torch.channels_last)
        b = (torch.randn(k, device=dev) * 0.1).half()
        a = gpu_us(lambda: torch.cudnn_convolution_relu(x, wt, b, (st, st), (p, p), (1, 1), 1))
        f = gpu_us(lambda: conv_fused(x, wt, b, None, (p, p), (st, st), 1))
        t[(c, k, r, st, p, h, w)] = (a, f)
        print(f"C{c} K{k} {r}x{r}/s{st} {h}x{w}: cudnn {a:6.1f} fvm {f:6.1f} us ({f / a:.2f})", flush=True)
    for ref, d in per_ref.items():
        ta = sum(n * t[s][0] for s, n in d.items())
        tf = sum(n * t[s][1] for s, n in d.items())
        tb = sum(n * min(t[s]) for s, n in d.items())
        print(f"{ref}: {sum(d.values())} relu convs, cudnn {ta:.0f} us, fvm {tf:.0f} us, best-per-shape {tb:.0f} us")
