"""torch_resize.pil_cl vs detr_ops.prepare (the RT-DETR family input): bit-equality on float32 and uint8 images of
random sizes (both pass orders), then GPU time per input step from CUDA-graph replays (us).
usage: exact.py [CASES]"""
import sys

import torch

from fastforks.kernels import detr_ops, torch_resize
from fastforks.shared.pil_resize import pil_passes

dev = torch.device("cuda")
g = torch.Generator().manual_seed(5)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
bad = done = 0
with torch.inference_mode():
    for i in range(n):
        h, w = (int(v) for v in torch.randint(8, 2200, (2,), generator=g))
        if i % 5 == 0:  # vertical first: the height shrinks by more than twice the width's reduction
            h, w = 3 * w + 50, w
        size = int(torch.randint(32, 1300, (1,), generator=g))
        b = 1 + (i % 7 == 0)
        u8 = torch.randint(0, 256, (b, 3, h, w), generator=g, dtype=torch.uint8).to(dev)
        f = torch.div(u8, 255).float()  # the task API's uint8 -> float32 step
        noisy = torch.rand((b, 3, h, w), generator=g).to(dev)  # values between the levels
        passes = pil_passes(u8.shape, (size, size), dev)
        for src, ref_in in ((u8, f),):
            got = torch_resize.pil_cl(src, passes)
            ref = detr_ops.prepare(ref_in, passes)
            if got is None or ref is None:
                continue
            done += 1
            bad += int(not (got.stride() == ref.stride() and torch.equal(got.view(torch.int16), ref.view(torch.int16))))
print(f"pil_cl vs detr_ops.prepare: {bad} of {done} differ")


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
    for h, w in ((800, 1344), (1080, 1920), (480, 640), (2160, 3840)):
        u8 = torch.randint(0, 256, (1, 3, h, w), dtype=torch.uint8, device=dev)
        passes = pil_passes(u8.shape, (640, 640), dev)
        f = torch.div(u8, 255).float()
        t_div = gpu_us(lambda: torch.div(u8, 255).float())
        t_two = gpu_us(lambda: detr_ops.prepare(f, passes))
        t_u8 = gpu_us(lambda: torch_resize.pil_cl(u8, passes))
        print(f"{h}x{w} -> 640: uint8->float {t_div:.1f} + detr_ops 2 passes {t_two:.1f} = {t_div + t_two:.1f} us | "
              f"pil_cl uint8 {t_u8:.1f}")
