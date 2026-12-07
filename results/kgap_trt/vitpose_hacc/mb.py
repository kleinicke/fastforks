"""LOG 207 microbench: vitpose-base kernels ops besides the token GEMMs at the bench batch (16 crops 256x192):
attention (SDPA vs flash_hacc), the two 4x4 s2 deconvs (torch cuDNN vs cudnn_hacc, + bias + ReLU), the patch
embedding (cuDNN conv vs im2col + fvm_conv GEMM). us per call, median of 7 x 10; max / mean abs error vs fp32.
usage: mb.py"""
import statistics

import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate
from fastforks._optimize.conv_ops import lin
from fastforks.kernels import cudnn_hacc, flash_hacc

dev = torch.device("cuda")
P, GH, GW, C, H = 16, 16, 12, 768, 12


def t_us(fn, n=10, rounds=7):
    for _ in range(3):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    r = []
    for _ in range(rounds):
        s.record()
        for _ in range(n):
            fn()
        e.record()
        e.synchronize()
        r.append(s.elapsed_time(e) * 1000 / n)
    return statistics.median(r)


def report(name, fns, ref):
    row, errs = {}, {}
    for k, fn in fns.items():
        d = (fn().float() - ref).abs()
        errs[k] = (d.max().item(), d.mean().item())
        row[k] = t_us(fn)
    print(f"{name}: " + " ".join(f"{k}={v:.1f}us" for k, v in row.items())
          + " | err " + " ".join(f"{k}={m:.2e}/{a:.1e}" for k, (m, a) in errs.items()), flush=True)


torch.manual_seed(0)
cudnn_hacc.load(dev)
with torch.inference_mode():
    qkv = torch.randn(P, GH * GW, 3, H, 64, device=dev).half()
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    report("attn", {"sdpa": lambda: F.scaled_dot_product_attention(q, k, v),
                    "hacc_m1": lambda: flash_hacc.attention(q, k, v, tiles=1),
                    "hacc_m2": lambda: flash_hacc.attention(q, k, v, tiles=2),
                    "hacc_m1_fs": lambda: flash_hacc.attention(q, k, v, tiles=1, fp16_scores=True)}, ref)
    for cin, hh, ww in ((C, GH, GW), (256, 2 * GH, 2 * GW)):
        x = torch.randn(P, cin, hh, ww, device=dev).half().contiguous(memory_format=torch.channels_last)
        w = (torch.randn(cin, 256, 4, 4, device=dev) / (cin * 4) ** 0.5).half()
        b = torch.randn(256, device=dev).half()
        ref = F.relu(F.conv_transpose2d(x.float(), w.float(), b.float(), 2, 1))
        report(f"deconv{cin}x{hh}x{ww}", {
            "torch": lambda: F.relu(F.conv_transpose2d(x, w, b, 2, 1)),
            "hacc": lambda: cudnn_hacc.deconv_half_acc(x, w, (1, 1), (2, 2)).add_(b[:, None, None]).relu_()}, ref)
    x = torch.rand(P, 3, 256, 192, device=dev).half()
    w = (torch.randn(C, 3, 16, 16, device=dev) / 28).half()
    b = torch.randn(C, device=dev).half()
    w4 = w.permute(0, 2, 3, 1).reshape(C, -1, 1, 1).contiguous(memory_format=torch.channels_last)
    ref = F.conv2d(x.float(), w.float(), b.float(), 16, 2).flatten(2).transpose(1, 2)

    def im2col():
        xp = F.pad(x, (2, 2, 2, 2))[:, :, : GH * 16, : GW * 16]
        cols = xp.view(P, 3, GH, 16, GW, 16).permute(0, 2, 4, 3, 5, 1).reshape(P * GH * GW, -1)
        with fp16_accumulate():
            return lin(cols, w4, b).view(P, GH * GW, C)

    report("patch", {"torch": lambda: F.conv2d(x, w, b, 16, 2).flatten(2).transpose(1, 2), "im2col_lin": im2col}, ref)
