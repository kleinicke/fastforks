"""GPU time (CUDA-graph replays) of the classification preprocessing `scale(resize_crop(x, io), io)` per step."""
import torch
import torch.nn.functional as F

from fastforks._core.preprocess import resize_crop, scale


def t(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    for _ in range(3):
        g.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    meds = []
    for _ in range(5):
        s.record()
        for _ in range(10):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        meds.append(s.elapsed_time(e) / (10 * n) * 1e3)
    return sorted(meds)[2]


class IoS:
    def __init__(self, resize, crop, interp):
        self.resize, self.crop, self.interpolation = resize, crop, interp
        self.pad_square, self.stretch, self.input = None, False, "mean_std"
        self.mean, self.std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


import fastforks._core.preprocess as P  # noqa: E402
from fastforks.kernels import torch_resize as tr  # noqa: E402

P.mean_std = lambda io: (io.mean, io.std)
with torch.inference_mode():
    for hw in ((224, 224), (1080, 1920), (480, 640)):
        x = torch.rand((1, 3, *hw), device="cuda")
        for io in (IoS(256, 224, "bilinear"), IoS(235, 224, "bicubic"), IoS(248, 224, "bicubic")):
            full = t(lambda: scale(resize_crop(x, io), io))
            ro = t(lambda: resize_crop(x, io))
            h, w = hw
            r, c = io.resize, io.crop
            size = (r, max(1, int(w * r / h))) if h <= w else (max(1, int(h * r / w)), r)
            box = (round((size[0] - c) / 2), round((size[1] - c) / 2), c, c)
            cub = io.interpolation == "bicubic"
            ours = t(lambda: tr.resize_crop(x, size, box, cubic=cub, norm=(io.mean, io.std)))
            print(f"{hw} {r}/{c} {io.interpolation:8s} resize_crop {ro:6.1f} us  +scale {full:6.1f} us  ours {ours:6.1f} us")
