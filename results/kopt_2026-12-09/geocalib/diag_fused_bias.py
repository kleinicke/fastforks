"""geocalib kernels mode: every routed conv run as module_conv, module_conv_fused_bias and fp32 (same fp16 input)."""
import numpy as np, torch, torch.nn.functional as F
from fastforks.kernels import cudnn_hacc
from fastforks import calibration

g = np.load("/home/florian/projects/experiments/017-fastforks-lib/golden/geocalib-pinhole@1.npz")
img = g["input"].round().astype(np.uint8)
plain, fused = cudnn_hacc.module_conv, cudnn_hacc.module_conv_fused_bias
rows = []

def probe(conv, x):
    yp = plain(conv, x)
    yf = fused(conv, x)
    xh = x.half().float()
    ref = F.conv2d(xh, conv.weight.float(), None if conv.bias is None else conv.bias.float(), conv.stride, conv.padding, conv.dilation)
    ep, ef = (yp.float() - ref).abs(), (yf.float() - ref).abs()
    inst = cudnn_hacc._instance()
    rows.append((tuple(x.shape), tuple(conv.weight.shape), conv.bias is not None, float(ref.abs().max()), float(ep.max()), float(ep.mean()), float(ef.max()), float(ef.mean()), bool(torch.isfinite(yf).all())))
    return yp

def run(fn):
    cudnn_hacc.module_conv = fn
    m = calibration.load("geocalib-pinhole", mode="kernels", device="cuda", cuda_graphs=False)
    for _ in range(2):
        r = m(img)
    return r

r = run(probe)
for row in rows[: len(rows) // 2]:
    print("x %-22s w %-18s bias %d |ref| %8.2f plain max %.4g mean %.3g fused max %.4g mean %.3g finite %d" % row)
for name, fn in (("plain", plain), ("fused", fused)):
    r = run(fn)
    K = r.intrinsics.cpu().numpy() if hasattr(r, "intrinsics") else r
    print(name, np.asarray(K).reshape(-1)[:6], "golden", g["intrinsics"].reshape(-1)[:6])
