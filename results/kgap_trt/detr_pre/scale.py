"""pil_cl GPU time (us, CUDA-graph replays) over input / output sizes, next to detr_ops.prepare. usage: scale.py"""
import torch

from fastforks.kernels import detr_ops, torch_resize
from fastforks.shared.pil_resize import pil_passes

dev = torch.device("cuda")


def gpu_us(fn):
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
    for (h, w), (oh, ow) in (((800, 1344), (640, 640)), ((800, 1344), (320, 320)), ((800, 1344), (640, 320)),
                             ((800, 1344), (320, 640)), ((400, 672), (640, 640)), ((1600, 2688), (640, 640)),
                             ((800, 1344), (1280, 1280))):
        u8 = torch.randint(0, 256, (1, 3, h, w), dtype=torch.uint8, device=dev)
        f = u8.float() / 255
        p = pil_passes(u8.shape, (oh, ow), dev)
        t = gpu_us(lambda: torch_resize.pil_cl(u8, p))
        t2 = gpu_us(lambda: detr_ops.prepare(f, p))
        y = torch.empty((1, oh, ow, 3), dtype=torch.float16, device=dev)
        t3 = gpu_us(lambda: y.fill_(1))
        print(f"{h}x{w} -> {oh}x{ow}: v1 {int(p[0][0])} taps {p[0][1].shape[1]},{p[1][1].shape[1]} pil_cl {t:.1f} "
              f"detr_ops {t2:.1f} | fill of the output {t3:.1f}")
