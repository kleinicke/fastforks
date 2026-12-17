"""PiDiNet kernels prototype: channels padded to multiples of 8, fvm_conv dwconv (+ReLU) and 1x1 conv_fused with the
residual in the epilogue, CSAM folded into MapReduce. Network only, at the detect size of a 1080x1920 image.
usage: proto.py [H W] [--prof]"""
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
m = fastforks.load("pidinet", mode="kernels", device="cuda")
r = m._runner
net = r.net


def rup(c):
    return (c + 7) // 8 * 8


def pad_w(wt, k, c):
    out = wt.new_zeros(k, c, *wt.shape[2:])
    out[: wt.shape[0], : wt.shape[1]] = wt
    return out.contiguous(memory_format=CL)


def pad_b(b, k):
    if b is None:
        return None
    out = b.new_zeros(k)
    out[: b.shape[0]] = b
    return out


class Fast:
    def __init__(self, net):
        c0 = net.init_block.weight.shape[0]
        self.init_w = pad_w(net.init_block.weight.data, rup(c0), 3)
        self.init_pad = net.init_block.padding
        self.blocks = []
        for s, n in ((1, 3), (2, 4), (3, 4), (4, 4)):
            for j in range(1, n + 1):
                b = getattr(net, f"block{s}_{j}")
                cin, cout = b.conv1.weight.shape[0], b.conv2.weight.shape[0]
                ci, co = rup(cin), rup(cout)
                wd = b.conv1.weight.data[:, 0].permute(1, 2, 0)  # [R, S, C]
                wdp = wd.new_zeros(*wd.shape[:2], ci)
                wdp[..., :cin] = wd
                sc = (pad_w(b.shortcut.weight.data, co, ci), pad_b(b.shortcut.bias.data, co)) if b.stride > 1 else None
                self.blocks.append((b.stride, wdp.contiguous(), b.conv1.padding, pad_w(b.conv2.weight.data, co, ci), sc))
        self.branches = []
        for i in range(4):
            cd, sa, mr = net.dilations[i], net.attentions[i], net.conv_reduces[i]
            cin = cd.conv1.weight.shape[1]
            w1 = pad_w(cd.conv1.weight.data, cd.conv1.weight.shape[0], rup(cin))
            dil = [(c.weight.data.contiguous(memory_format=CL), c.dilation, c.padding) for c in (cd.conv2_1, cd.conv2_2, cd.conv2_3, cd.conv2_4)]
            self.branches.append((w1, cd.conv1.bias.data, dil, sa.conv1, sa.conv2, mr.conv.weight.data, mr.conv.bias.data))
        self.cls = net.classifier

    def __call__(self, x):
        H, W = x.shape[2:]
        x = F.conv2d(x.contiguous(memory_format=CL), self.init_w, None, 1, self.init_pad)
        feats = []
        for k, (stride, wd, pad, w2, sc) in enumerate(self.blocks):
            if stride > 1:
                feats.append(x)
                x = conv_ops.maxpool(x, (2, 2), (2, 2), (0, 0))
            y = conv_ops.dwconv(x, wd, None, (1, 1), pad, 1)
            res = conv_ops.conv_fused(x, *sc, None, (0, 0), (1, 1), 0) if sc is not None else x
            x = conv_ops.conv_fused(y, w2, None, res, (0, 0), (1, 1), 0)
        feats.append(x)
        es = []
        for xi, (w1, b1, dil, c1, c2, wm, bm) in zip(feats, self.branches):
            hh = conv_ops.conv_fused(F.relu(xi), w1, b1, None, (0, 0), (1, 1), 0)
            s = None
            for wdl, d, p in dil:
                t = F.conv2d(hh, wdl, None, 1, p, d)
                s = t if s is None else s.add_(t)
            att = torch.sigmoid(c2(c1(F.relu(s))))
            e = torch.addcmul(bm, F.conv2d(s, wm), att) if False else F.conv2d(s, wm).mul_(att).add_(bm)
            es.append(F.interpolate(e, (H, W), mode="bilinear", align_corners=False))
        return torch.sigmoid(self.cls(torch.cat(es, 1)))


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
    x = (r._detect(img, r.ctx.params.short_side).flip(1) / 255).contiguous(memory_format=CL).half()
    fast = Fast(net)
    ref = net(x)[-1].float()
    new = fast(x).float()
    d = (ref - new).abs()
    print(f"input {tuple(x.shape)}: max {d.max():.3e} mean {d.mean():.3e} p99 {d.flatten().float().quantile(0.99):.3e}")
    t0 = med(lambda: net(x))
    t1 = med(lambda: fast(x))
    print(f"net {t0:.3f} ms -> fast {t1:.3f} ms")
    if "--prof" in sys.argv:
        from torch.profiler import ProfilerActivity, profile
        from collections import defaultdict

        for name, f in (("ref", lambda: net(x)), ("fast", lambda: fast(x))):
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
