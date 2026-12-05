"""HED kernels prototype: each 3x3 conv one fvm_conv `conv_fused` with bias + ReLU in the epilogue, fvm_conv max pools,
the input `x - norm` packed to 8 channels, the 1-channel projections as 8-channel convs (channel 0 used).
Network + side-output fusion only, at the detect size of an H x W image. usage: proto.py [H W] [--prof]"""
import statistics
import sys
import time
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import synthetic_image
from fastforks._optimize import conv_ops

warnings.filterwarnings("ignore")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
h, w = (int(args[0]), int(args[1])) if args else (1080, 1920)
CL = torch.channels_last
m = fastforks.load("hed", mode="kernels", device="cuda")
r = m._runner
net = r.net


def pad_w(wt, k, c):
    out = wt.new_zeros(k, c, *wt.shape[2:])
    out[: wt.shape[0], : wt.shape[1]] = wt
    return out.contiguous(memory_format=CL)


def pad_b(b, k):
    out = b.new_zeros(k)
    out[: b.shape[0]] = b
    return out


class Fast:
    def __init__(self, net, proj8):
        self.norm = net.norm.data.float()

        self.blocks = []
        for i in range(1, 6):
            blk = getattr(net, f"block{i}")
            convs = []
            for c in blk.convs:
                wt = c.weight.data
                convs.append((pad_w(wt, wt.shape[0], 8) if wt.shape[1] == 3 else wt.contiguous(memory_format=CL), c.bias.data))
            p = blk.projection  # prepare_generic may have padded K to 8 already
            pw0, pb0 = p.weight.data[:1], p.bias.data[:1]
            pw = (pad_w(pw0, 8, pw0.shape[1]), pad_b(pb0, 8)) if proj8 else (pw0.contiguous(memory_format=CL), pb0)
            self.blocks.append((convs, pw))
        self.proj8 = proj8

    def sides(self, x):
        hh = conv_ops.input_nhwc8(x.float() - self.norm)
        out = []
        for i, (convs, (pw, pb)) in enumerate(self.blocks):
            if i:
                hh = conv_ops.maxpool(hh, (2, 2), (2, 2), (0, 0))
            for wt, b in convs:
                hh = conv_ops.conv_fused(hh, wt, b, None, (1, 1), (1, 1), 1)
            if self.proj8:
                out.append(conv_ops.conv_fused(hh, pw, pb, None, (0, 0), (1, 1), 0)[:, :1])
            else:
                out.append(F.conv2d(hh, pw, pb))
        return out


def fuse(sides, size):
    acc = sides[0][:, 0].float()
    for e in sides[1:]:
        acc = acc + F.interpolate(e.float(), size, mode="bilinear", align_corners=False)[:, 0]
    return torch.sigmoid(acc / len(sides))


def med(f, n=5, rounds=3, warm=3):
    for _ in range(warm):
        f()
    rs = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        rs.append(statistics.median(ts))
    return statistics.median(rs) * 1e3


img = synthetic_image(h, w, torch.device("cuda"))
with torch.inference_mode():
    from fastforks.edges._ops import to_detect, to_detect_cuda

    x = to_detect(img, r.ctx.params.short_side)
    xc = to_detect_cuda(img, r.ctx.params.short_side)
    print(f"detect {tuple(x.shape)}: to_detect vs cuda max {(x - xc).abs().max():.3e}")
    size = x.shape[-2:]
    xcl = x.contiguous(memory_format=CL)
    ref = fuse(net(xcl.half()), size)
    t_det0 = med(lambda: to_detect(img, r.ctx.params.short_side))
    t_det1 = med(lambda: to_detect_cuda(img, r.ctx.params.short_side))
    print(f"detect {t_det0:.3f} -> cuda {t_det1:.3f} ms")
    t0 = med(lambda: fuse(net(xcl.half()), size))
    print(f"net+fuse {t0:.3f} ms")
    for proj8 in (False, True):
        fast = Fast(net, proj8)
        new = fuse(fast.sides(x), size)
        d = (ref - new).abs()
        print(f"proj8 {proj8}: max {d.max():.3e} mean {d.mean():.3e} p99 {d.flatten().quantile(0.99):.3e}")
        print(f"  fast {med(lambda: fuse(fast.sides(x), size)):.3f} ms")
    if "--prof" in sys.argv:
        from collections import defaultdict

        from torch.profiler import ProfilerActivity, profile

        for name, f in (("ref", lambda: fuse(net(xcl.half()), size)), ("fast", lambda: fuse(fast.sides(x), size))):
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                f()
                torch.cuda.synchronize()
            agg = defaultdict(lambda: [0.0, 0])
            for ev in p.events():
                if ev.device_type.name == "CUDA":
                    agg[ev.name][0] += ev.device_time_total / 1e3
                    agg[ev.name][1] += 1
            print(name, f"sum {sum(v[0] for v in agg.values()):.3f} ms")
            for k, (t, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:14]:
                print(f"  {t:7.3f} {c:3d}x {k[:120]}")
