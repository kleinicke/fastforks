"""GPU time of bl_cl (1080 x 1920 x 3 fp32 -> 1024² fp16 CL) over the row-block count, and of bl_f to 1080 x 1920."""
import torch

from fastforks.kernels import torch_resize as tr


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
    s.record()
    for _ in range(10):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / (10 * n) * 1e3


dev = "cuda"
with torch.inference_mode():
    img = torch.rand((1, 3, 1080, 1920), device=dev)
    lib = tr.load(img.device)
    y = torch.empty((1, 3, 1024, 1024), dtype=torch.float16, device=dev, memory_format=torch.channels_last)
    rh, rw = tr._scale(1080, 1024), tr._scale(1920, 1024)
    for g in (72, 144, 256, 288, 342, 512, 576, 1024):
        us = t(lambda: lib.launch("bl_cl", (g, 1, 1), (256, 1, 1), img, y, 1080, 1920, 1024, 1024, rh, rw,
                                  0.5, 0.5, 0.5, 1.0, 1.0, 1.0))
        print(f"bl_cl G {g:5d} {us:6.1f} us")
    for blk in (128, 64):
        us = t(lambda: lib.launch("bl_cl", (1024, 1, 1), (blk, 1, 1), img, y, 1080, 1920, 1024, 1024, rh, rw,
                                  0.5, 0.5, 0.5, 1.0, 1.0, 1.0))
        print(f"bl_cl G 1024 block {blk} {us:6.1f} us")
    y16 = torch.rand((1, 1, 1024, 1024), device=dev).half()
    out = torch.empty((1, 1, 1080, 1920), device=dev)
    rh2, rw2 = tr._scale(1024, 1080), tr._scale(1024, 1920)
    for g in (144, 288, 576, 1080):
        us = t(lambda: lib.launch("bl_norm_h", (g, 1, 1), (256, 1, 1), y16, out, tr.minmax(y16, 1e-8), 1, 1, 1024,
                                  1024, 1080, 1920, rh2, rw2))
        print(f"bl_norm_h(+minmax) G {g:5d} {us:6.1f} us")
