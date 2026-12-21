"""LOG 209 microbench 2: the ConvNeXt V1 trunk (`shared.convnext_trunk`) block front: fs `dwconv7_nhwc` (B = 1) or
fvm_conv dwconv (B > 1) + fvm_seg `ln_gather_h` vs `dw_conv.dw7_layer_norm`. us per call: in a CUDA graph of 50 calls,
median of 5 replays (mb2g.log; mb2.log = eager). Errors vs an fp32 conv + LN of the same fp16 operands."""
import statistics
import subprocess
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from fastforks.kernels import dw_conv
from fastforks.shared.convnext_trunk import Trunk

dev = torch.device("cuda")
dw_conv.load(dev)
commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"# {commit} + uncommitted, {torch.cuda.get_device_name()}, torch {torch.__version__}")
tr = Trunk.__new__(Trunk)
from fastforks._optimize import conv_ops
from fastforks.kernels import fs, fvm_seg
tr.ops, tr.fs, tr.seg = conv_ops, fs.load(dev), fvm_seg.load(dev)
tr._idx, tr._old, tr.eps = torch.arange(0, dtype=torch.int32, device=dev), [], 1e-6


def bench(fn):
    """us per call inside a replayed CUDA graph of 50 calls (the trunk runs graphed at B = 1): median of 5 replays."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(50):
            fn()
    for _ in range(3):
        gr.replay()
    meds = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        gr.replay()
        b.record()
        torch.cuda.synchronize()
        meds.append(a.elapsed_time(b) / 50 * 1e3)
    return statistics.median(meds)


g = torch.Generator(device=dev).manual_seed(0)
print("case | B C H W | trunk us | fused us | fused err max / mean | trunk err max / mean | fused vs trunk max / equal")
for name, bs, shapes in (
    ("tiny-224", 1, [(96, 56), (192, 28), (384, 14), (768, 7)]),
    ("base-224", 1, [(128, 56), (256, 28), (512, 14), (1024, 7)]),
    ("base-384", 1, [(128, 96), (256, 48), (512, 24), (1024, 12)]),
    ("large-224", 1, [(192, 56), (384, 28), (768, 14), (1536, 7)]),
    ("base-224-b8", 8, [(128, 56), (256, 28), (512, 14), (1024, 7)]),
):
    for c, s in shapes:
        x = torch.randn(bs, c, s, s, generator=g, device=dev).half().contiguous(memory_format=torch.channels_last)
        w = (torch.randn(c, 1, 7, 7, generator=g, device=dev) * 0.1).half()
        b = (torch.randn(c, generator=g, device=dev) * 0.1).half()
        lw = (1 + 0.1 * torch.randn(c, generator=g, device=dev)).half()
        lb = (0.1 * torch.randn(c, generator=g, device=dev)).half()
        rsc = w[:, 0].permute(1, 2, 0).contiguous()
        dwf, dbf = rsc.reshape(49, -1).float().contiguous(), b.float()

        def trunk():
            h = tr._dw(x, rsc, b, dwf, dbf)
            return tr._ln(h.permute(0, 2, 3, 1), (lw, lb))

        def fused():
            return dw_conv.dw7_layer_norm(x, rsc, b, lw, lb, 1e-6)

        ref = F.layer_norm(F.conv2d(x.float(), w.float(), b.float(), 1, 3, 1, c).permute(0, 2, 3, 1), (c,), lw.float(), lb.float(), 1e-6)
        yt, yf = trunk().float(), fused().float()
        et, ef = (yt - ref).abs(), (yf - ref).abs()
        tt, tf = bench(trunk), bench(fused)
        print(f"{name} | {bs} {c} {s} {s} | {tt:.1f} | {tf:.1f} | {ef.max():.2e} / {ef.mean():.2e} | {et.max():.2e} / {et.mean():.2e} | "
              f"{(yf - yt).abs().max():.2e} / {torch.equal(yf, yt)}", flush=True)
