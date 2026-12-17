"""gfpgan-v1.4 kernels prototype: the up ResBlocks' `out + upsample(skip(x))` as one seg_up.up_add (eager, no graphs)."""
import statistics
import time
import warnings

import torch
import torch.nn.functional as F

import fastforks
import fastforks.restoration.models.gfpgan.model as gm
from fastforks._core.bench import synthetic_image
from fastforks.kernels import seg_up

warnings.filterwarnings("ignore")
m = fastforks.load("gfpgan-v1.4", mode="kernels", device="cuda", cuda_graphs=False)
img = synthetic_image(512, 512, torch.device("cuda"))
orig = gm._resblock


def resblock(blk, x, conv):
    if blk.scale_factor < 1:
        out = F.leaky_relu_(conv(blk.conv1, x), 0.2)
        out = F.avg_pool2d(out, 2)
        out = F.leaky_relu_(conv(blk.conv2, out), 0.2)
        return out + conv(blk.skip, F.avg_pool2d(x, 2))
    out = F.leaky_relu_(conv(blk.conv1, x), 0.2)
    out = F.interpolate(out, scale_factor=2, mode="bilinear", align_corners=False)
    out = F.leaky_relu_(conv(blk.conv2, out), 0.2)
    z = conv(blk.skip, x)
    o = out.permute(0, 2, 3, 1)
    seg_up.up_add(z.permute(0, 2, 3, 1), o, o, tuple(out.shape[-2:]), relu=False)
    return out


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


with torch.inference_mode():
    ref = m(img).image.clone()
    t0 = med(lambda: m(img))
    gm._resblock = resblock
    new = m(img).image.clone()
    t1 = med(lambda: m(img))
    d = (ref - new).abs()
    gm._resblock = orig
    def down_only(blk, x, conv):
        return resblock(blk, x, conv) if blk.scale_factor < 1 else orig(blk, x, conv)
    gm._resblock = down_only
    dn = m(img).image.clone()
    t2 = med(lambda: m(img))
    dd = (ref - dn).abs()
    print(f"avgpool only {t2:.3f} ms; max {dd.max():.3e} mean {dd.mean():.3e}")
    print(f"eager {t0:.3f} -> up_add {t1:.3f} ms; max {d.max():.3e} mean {d.mean():.3e} p99 {d.flatten().quantile(0.99):.3e}")
