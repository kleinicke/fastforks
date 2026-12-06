"""torch_resize.pil_cl epilogue modes vs the DETR / R-CNN kernels inputs (LOG 188): `affine` vs `detr_ops.prepare`
+ addcmul (detr/model.py), `minus_bgr` + padded `out` vs `prepare` + flip / *255 / round / sub (rcnn/model.py), bit
for bit on random sizes (both pass orders), then GPU time per input step (CUDA-graph replays, us).
usage: exact2.py [CASES]"""
import sys

import torch

from fastforks.detection.models.detr.params import MEAN, STD
from fastforks.detection.models.rcnn.params import PIXEL_MEAN_BGR
from fastforks.kernels import detr_ops, torch_resize
from fastforks.shared.pil_resize import pil_passes

dev = torch.device("cuda")
g = torch.Generator().manual_seed(6)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
std = torch.tensor(STD, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
mean = torch.tensor(MEAN, device=dev, dtype=torch.float32).view(1, 3, 1, 1)
aff = torch.cat([(1 / std).flatten(), (-mean / std).flatten()]).contiguous()
bgr = torch.tensor(PIXEL_MEAN_BGR, device=dev, dtype=torch.float32)


def detr_ref(f, passes):
    x = detr_ops.prepare(f, passes)
    return None if x is None else torch.addcmul(-mean / std, x, 1 / std, out=torch.empty_like(x))


def padded(b, oh, ow, d=32):
    return torch.empty((b, 3, oh - oh % -d, ow - ow % -d), device=dev, dtype=torch.float16,
                       memory_format=torch.channels_last).zero_()


def rcnn_ref(f, passes, oh, ow):
    x = detr_ops.prepare(f, passes)
    if x is None:
        return None
    out = padded(x.shape[0], oh, ow)
    torch.sub(x.flip(1).mul_(255).round_(), bgr.view(1, 3, 1, 1), out=out[:, :, :oh, :ow])
    return out


def same(a, b):
    return a.shape == b.shape and a.stride() == b.stride() and torch.equal(a.view(torch.int16), b.view(torch.int16))


bad = [0, 0]
done = 0
with torch.inference_mode():
    for i in range(n):
        h, w = (int(v) for v in torch.randint(8, 2200, (2,), generator=g))
        if i % 5 == 0:
            h, w = 3 * w + 50, w
        oh, ow = (int(v) for v in torch.randint(32, 1400, (2,), generator=g))
        b = 1 + (i % 7 == 0)
        u8 = torch.randint(0, 256, (b, 3, h, w), generator=g, dtype=torch.uint8).to(dev)
        f = torch.div(u8, 255).float()
        passes = pil_passes(u8.shape, (oh, ow), dev)
        r1 = detr_ref(f, passes)
        g1 = torch_resize.pil_cl(u8, passes, affine=aff)
        if r1 is None or g1 is None:
            continue
        done += 1
        bad[0] += int(not same(g1, r1))
        r2 = rcnn_ref(f, passes, oh, ow)
        g2 = torch_resize.pil_cl(u8, passes, minus_bgr=bgr, out=padded(b, oh, ow))
        bad[1] += int(not same(g2, r2))
print(f"{done} cases: affine differs in {bad[0]}, minus_bgr differs in {bad[1]}", flush=True)


def gpu_us(fn):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(20):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(5):
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / 20)
    return sorted(ts)[2]


with torch.inference_mode():
    for h, w in ((480, 640), (800, 1344), (1080, 1920), (2160, 3840)):
        u8 = torch.randint(0, 256, (1, 3, h, w), dtype=torch.uint8, device=dev)
        s = 800 / min(h, w)
        oh, ow = (round(h * s), round(w * s)) if max(h, w) * s <= 1333 else (round(h * 1333 / max(h, w)), round(w * 1333 / max(h, w)))
        passes = pil_passes(u8.shape, (oh, ow), dev)
        t = [gpu_us(lambda: detr_ref(torch.div(u8, 255).float(), passes)),
             gpu_us(lambda: torch_resize.pil_cl(u8, passes, affine=aff)),
             gpu_us(lambda: rcnn_ref(torch.div(u8, 255).float(), passes, oh, ow)),
             gpu_us(lambda: torch_resize.pil_cl(u8, passes, minus_bgr=bgr, out=padded(1, oh, ow)))]
        print(f"{h}x{w} -> {oh}x{ow}: detr off {t[0]:.1f} on {t[1]:.1f} | rcnn off {t[2]:.1f} on {t[3]:.1f} us", flush=True)
