"""Per-conv microbench of uvdoc's dilated convs: the current cuDNN fp16-accumulate dilated plan (tuned) vs the same
conv as space-to-batch phases (pad to a multiple of d, d*d sub-images, dense conv, interleave back).

usage: micro.py    (kernels mode; cuda events, median of 9 x 20 calls per conv; also checks the outputs)
"""
import json, statistics, time, warnings
import torch
import torch.nn.functional as F
warnings.filterwarnings("ignore")
import fastforks
from fastforks.shared import cnn_kernels as ck
from fastforks.kernels.cudnn_hacc import conv_half_acc

CL = torch.channels_last


def phase_pack(x, d):
    b, c, h, w = x.shape
    hd, wd = -(-h // d), -(-w // d)
    xh = x.permute(0, 2, 3, 1)  # NHWC view of the channels-last tensor
    xp = F.pad(xh, (0, 0, 0, wd * d - w, 0, hd * d - h))
    xs = xp.view(b, hd, d, wd, d, c).permute(2, 4, 0, 1, 3, 5).reshape(d * d * b, hd, wd, c)
    return xs.permute(0, 3, 1, 2), (b, h, w, hd, wd)


def phase_unpack(y, d, meta):
    b, h, w, hd, wd = meta
    k = y.shape[1]
    yh = y.permute(0, 2, 3, 1).reshape(d, d, b, hd, wd, k).permute(2, 3, 0, 4, 1, 5).reshape(b, hd * d, wd * d, k)
    return yh[:, :h, :w].permute(0, 3, 1, 2).contiguous(memory_format=CL)


def phase_conv(m, x):
    d = m.dilation[0]
    xs, meta = phase_pack(x, d)
    c = m.kernel_size[0] // 2
    y = conv_half_acc(xs, m.weight, None, [c, c], [1, 1], [1, 1], tune=True)
    return phase_unpack(y, d, meta)


def bench(f, n=20, reps=9):
    for _ in range(3): f()
    torch.cuda.synchronize()
    r = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(n): f()
        b.record(); torch.cuda.synchronize(); r.append(a.elapsed_time(b) / n * 1e3)
    return statistics.median(r)


m = fastforks.load("uvdoc", mode="kernels", device="cuda", cuda_graphs=False)
net = m._runner.net
inputs = {}
_raw = ck.conv_raw
def _rec(mod, x):
    if mod.dilation[0] > 1:
        inputs.setdefault(mod, x.detach().clone())
    return _raw(mod, x)
ck.conv_raw = _rec  # conv_ep looks it up as a module global
x = torch.rand(1, 3, 512, 512, device="cuda")
with torch.inference_mode():
    m(x)
ck.conv_raw = _raw
tot_a = tot_b = 0.0
with torch.inference_mode():
    for mod, xin in inputs.items():
        ya = ck.conv_raw(mod, xin)
        yb = phase_conv(mod, xin)
        err = float((ya.float() - yb.float()).abs().max() / ya.float().abs().max().clamp_min(1e-6))
        ta = bench(lambda: ck.conv_raw(mod, xin))
        tb = bench(lambda: phase_conv(mod, xin))
        tc = bench(lambda: conv_half_acc(phase_pack(xin, mod.dilation[0])[0], mod.weight, None, [mod.kernel_size[0] // 2] * 2, [1, 1], [1, 1], tune=True))
        tot_a += ta; tot_b += tb
        print(json.dumps({"in": list(xin.shape), "k": mod.kernel_size[0], "d": mod.dilation[0], "out_c": mod.weight.shape[0],
                          "dilated_us": round(ta, 1), "phase_us": round(tb, 1), "phase_pack_conv_us": round(tc, 1),
                          "rel_err": f"{err:.2e}"}), flush=True)
print("TOTAL", json.dumps({"convs": len(inputs), "dilated_us": round(tot_a, 1), "phase_us": round(tot_b, 1),
                           "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
