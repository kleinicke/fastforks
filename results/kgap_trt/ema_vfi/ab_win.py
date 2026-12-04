"""A/B: ema-vfi (1) MotionFormer windows by one index gather (pad + roll + partition and reverse + roll + crop in one
pass each), (2) U-Net down blocks writing their output straight into the next scale's stack buffer.

usage: ab_win.py REF H W [B]
Kernels mode (no CUDA graph), bench inputs; variants in one process twice; median of 7 x 5 calls; GPU kernel time;
outputs compared with base (max abs diff).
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
BASE_BLOCK, BASE_REFINE = em._former_block, em._refine_warped
CACHE = {}


def win_index(h, w, win, shift, device):
    key = (h, w, win, shift, device)
    if key in CACHE:
        return CACHE[key]
    wh, ww = win
    ph, pw = -h % wh, -w % ww
    hp, wp = h + ph, w + pw
    rows = ((torch.arange(hp) + shift[0]) % hp - ph // 2).view(hp // wh, 1, wh, 1)
    cols = ((torch.arange(wp) + shift[1]) % wp - pw // 2).view(1, wp // ww, 1, ww)
    valid = ((rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)).flatten()
    src = (rows.clamp(0, h - 1) * w + cols.clamp(0, w - 1)).flatten()
    inv = torch.empty(h * w, dtype=torch.long)
    inv[src[valid]] = torch.arange(src.numel())[valid]
    pad = (~valid).nonzero().flatten()
    CACHE[key] = out = (src.to(device), pad.to(device) if pad.numel() else None, inv.to(device))
    return out


def make_block(adv):
    def block(blk, x, cor_win, mask, h, w):
        win, shift = em._sizes(blk)
        b2, _, c = x.shape
        src, pad, inv = win_index(h, w, tuple(win), tuple(shift), x.device)
        if adv:
            xw = x[:, src]
            if pad is not None:
                xw[:, pad] = 0
        else:
            xw = x.index_select(1, src)
            if pad is not None:
                xw.index_fill_(1, pad, 0)
        xn = blk.norm1(xw.view(-1, win[0] * win[1], c))
        del xw
        half = xn.shape[0] // 2
        app, motion = em._attention(blk.attn, xn, torch.cat((xn[half:], xn[:half])), cor_win, mask)
        xn = xn.add_(app)
        del app
        xn, motion = xn.view(b2, -1, c), motion.view(b2, -1, motion.shape[-1])
        back = xn[:, inv] if adv else xn.index_select(1, inv)
        motion = motion[:, inv] if adv else motion.index_select(1, inv)
        return back + blk.mlp(blk.norm2(back), h, w), motion
    return block


def _conv_into(seq, x, y):
    conv, act = seq[0], seq[1]
    cudnn_hacc.load(x.device).conv_into(x, conv.weight, y, conv.padding[0], conv.stride[0])
    sr_ops.bias_activation(y, conv.bias, act.weight)


def _unused_fresh(seq, x):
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




def DOWNOUT(net, parts, features, stack):
    """Down blocks' conv2 writes into the next stack buffer's prefix (strided output), the warp samples behind it."""
    unet = net.unet
    flow = parts[-1]
    inputs = parts
    if pad := getattr(unet, "pad_in", 0):
        inputs = (*parts[:-1], features[0].new_zeros((1, 1, 1, 1)).expand(flow.shape[0], pad, *flow.shape[2:]), flow)
    x = stack(inputs, features[0], flow)
    skips = []
    for i, d in enumerate((unet.down0, unet.down1, unet.down2, unet.down3)):
        flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        f = features[i + 1]
        n2, cf, fh, fw = f.shape
        n = n2 // 2
        cs = d.conv2[0].out_channels
        buf = torch.empty((n, cs + 2 * cf, fh, fw), device=f.device, dtype=f.dtype, memory_format=torch.channels_last)
        t = d.conv1(x)
        del x
        _conv_into(d.conv2, t, buf[:, :cs])
        del t
        ema_warp._sample(f[:n], f[n:], flow, buf[:, cs:], cf)
        if i < 3:
            skips.append(buf[:, :cs])
        x = buf
    features.clear()
    y = unet.up0(x)
    del x
    for block in (unet.up1, unet.up2, unet.up3):
        y = block(torch.cat((y, skips.pop()), 1))
    return torch.sigmoid(unet.conv(y))


VARIANTS = {
    "base": (BASE_BLOCK, BASE_REFINE),
    "gather": (make_block(False), BASE_REFINE),
    "gidx": (make_block(True), BASE_REFINE),
    "down": (BASE_BLOCK, DOWNOUT),
    "both": (make_block(False), DOWNOUT),
}


def setvar(var):
    em._former_block, em._refine_warped = VARIANTS[var]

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
    for var in [*VARIANTS, *VARIANTS]:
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
    for v in [v for v in VARIANTS if v != "base"]:
        a, b = outs["base"], outs[v]
        d = max([(x.float() - y.float()).abs().max().item() for x, y in zip(a, b)], default=-1)
        print("OUT_DIFF", v, json.dumps({"ref": ref, "n": len(a), "max_abs": d}), flush=True)
