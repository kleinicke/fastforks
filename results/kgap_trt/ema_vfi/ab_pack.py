"""A/B: ema-vfi kernels U-Net on one packed NHWC buffer per scale (no decoder cat, no skip copy into the warp pack).

usage: ab_pack.py REF H W [B]
Buffer at scale i (s_i's size): [up output x | skip s_i | warped features of scale i + 1]. down_{i+1} reads [s_i | f],
the decoder block reads [x | s_i]; conv2 of each down block writes s_i into its slice (`cudnn_hacc.conv_into` +
in-place `sr_ops.bias_activation`), ema_warp samples into the feature slice, the up block's output is copied into x.
Kernels mode (no CUDA graph), bench inputs; base / new twice in one process; median of 7 x 5 calls; GPU kernel time;
outputs compared (max abs diff).
"""
import dataclasses, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
import torch.nn.functional as F
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.interpolation.models.ema_vfi import model as em
from fastforks.kernels import cudnn_hacc, ema_warp, sr_ops
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bsz = int(sys.argv[4]) if len(sys.argv) > 4 else 1
BASE = em._refine_warped
GATHER_INTO = "--gather-into" in sys.argv  # (needs a pitched deconv_gather; not available) placeholder


def _conv_into(seq, x, y):
    conv, act = seq[0], seq[1]
    cudnn_hacc.load(x.device).conv_into(x, conv.weight, y, conv.padding[0], conv.stride[0])
    sr_ops.bias_activation(y, conv.bias, act.weight)


def _fresh(seq, x):
    conv = seq[0]
    n, _, hh, ww = x.shape
    s = conv.stride[0]
    ho, wo = (hh + 2 * conv.padding[0] - 3) // s + 1, (ww + 2 * conv.padding[0] - 3) // s + 1
    y = torch.empty((n, conv.out_channels, ho, wo), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    _conv_into(seq, x, y)
    return y


def _deconv_into(seq, x, dest):
    deconv, act = seq[0], seq[1]
    n, _, hh, ww = x.shape
    z = torch.empty((n, deconv.parity.shape[0], hh + 1, ww + 1), device=x.device, dtype=x.dtype,
                    memory_format=torch.channels_last)
    cudnn_hacc.load(x.device).conv_into(x, deconv.parity, z, 1, 1)
    y = sr_ops.deconv_gather(z, deconv.bias, act.weight)
    if dest is None:
        return y
    dest.copy_(y)
    return dest


def PACKED(net, parts, features, stack):
    unet = net.unet
    flow = parts[-1]
    inputs = parts
    if pad := getattr(unet, "pad_in", 0):
        inputs = (*parts[:-1], features[0].new_zeros((1, 1, 1, 1)).expand(flow.shape[0], pad, *flow.shape[2:]), flow)
    x = ema_warp.stack(inputs, features[0], flow)
    bufs = []
    downs = (unet.down0, unet.down1, unet.down2, unet.down3)
    for i, d in enumerate(downs):
        flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        f = features[i + 1]
        n2, cf, fh, fw = f.shape
        n = n2 // 2
        cs = d.conv2[0].out_channels
        cx = 0 if i == len(downs) - 1 else cs
        buf = torch.empty((n, fh, fw, cx + cs + 2 * cf), device=f.device, dtype=f.dtype).permute(0, 3, 1, 2)
        t = _fresh(d.conv1, x)
        del x
        _conv_into(d.conv2, t, buf[:, cx : cx + cs])
        del t
        ema_warp._sample(f[:n], f[n:], flow, buf[:, cx + cs :], cf)
        bufs.append((buf, cx, cs))
        x = buf[:, cx:]
    features.clear()
    buf, _, _ = bufs.pop()
    y = _deconv_into(unet.up0, buf, None)
    del buf, x
    for up in (unet.up1, unet.up2, unet.up3):
        buf, cx, cs = bufs.pop()
        buf[:, :cx].copy_(y)
        y = _deconv_into(up, buf[:, : cx + cs], None)
        del buf
    return torch.sigmoid(unet.conv(y))


def SKIPOUT(net, parts, features, stack):
    """Variant 2: dense stack inputs as base; only the skips are written into [x | s] decoder buffers (strided output)."""
    unet = net.unet
    flow = parts[-1]
    inputs = parts
    if pad := getattr(unet, "pad_in", 0):
        inputs = (*parts[:-1], features[0].new_zeros((1, 1, 1, 1)).expand(flow.shape[0], pad, *flow.shape[2:]), flow)
    bufs = []
    downs = (unet.down0, unet.down1, unet.down2, unet.down3)
    for i, d in enumerate(downs):
        if i:
            flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        x = stack(inputs, features[i], flow)
        t = d.conv1(x)
        del x
        cs = d.conv2[0].out_channels
        if i < len(downs) - 1:
            buf = torch.empty((t.shape[0], t.shape[2], t.shape[3], 2 * cs), device=t.device, dtype=t.dtype).permute(0, 3, 1, 2)
            _conv_into(d.conv2, t, buf[:, cs:])
            bufs.append(buf)
            inputs = (buf[:, cs:],)
        else:
            inputs = (d.conv2(t),)
        del t
    flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
    y = unet.up0(stack(inputs, features[4], flow))
    features.clear()
    for up in (unet.up1, unet.up2, unet.up3):
        buf = bufs.pop()
        buf[:, : y.shape[1]].copy_(y)
        y = up(buf)
        del buf
    return torch.sigmoid(unet.conv(y))


VARS = {"base": BASE, "new": PACKED, "new2": SKIPOUT}


def setvar(var):
    em._refine_warped = VARS[var]


def med(fn, n=7, k=5):
    r = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(k): fn()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / k * 1e3)
    return statistics.median(r)


def gpu_ms(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    ev = p.key_averages()
    top = {e.key[:60]: round(e.device_time_total / 1e3, 3) for e in sorted(ev, key=lambda e: -e.device_time_total)[:14]}
    return sum(e.device_time_total for e in ev) / 1e3, top


def leaves(o):
    if isinstance(o, torch.Tensor): yield o
    elif hasattr(o, "frame"): yield o.frame
    elif isinstance(o, dict):
        for v in o.values(): yield from leaves(v)
    elif isinstance(o, (list, tuple)):
        for v in o: yield from leaves(v)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)  # eager: the patch must take effect
args, kw = bench_inputs(m, BenchSize(h, w, bsz))
outs = {}
with torch.inference_mode():
    for var in ("base", "new", "new2", "base", "new", "new2"):
        setvar(var)
        call = lambda: m(*args, **kw)
        for _ in range(5): call()
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = med(call)
        g, top = gpu_ms(call)
        outs[var] = [t.clone() for t in leaves(call())]
        print("AB", json.dumps({"ref": ref, "input": f"{bsz}x{h}x{w}", "var": var, "ms": round(ms, 3), "gpu_ms": round(g, 3),
                                "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                                "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20,
                                "commit": commit, "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
        print("TOP", var, json.dumps(top), flush=True)
    for v in ("new", "new2"):
        a, b = outs["base"], outs[v]
        d = max([(x.float() - y.float()).abs().max().item() for x, y in zip(a, b)], default=-1)
        print("OUT_DIFF", v, json.dumps({"ref": ref, "n": len(a), "max_abs": d}), flush=True)
