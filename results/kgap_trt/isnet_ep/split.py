"""GPU time of the two bilinear_minmax passes separately (1024² fp16 -> 1080 x 1920)."""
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
    y16 = torch.rand((1, 1, 1024, 1024), device=dev).half()
    lib = tr.load(y16.device)
    rh, rw = tr._scale(1024, 1080), tr._scale(1024, 1920)
    out = torch.empty((1, 1, 1080, 1920), device=dev)
    for g in (64, 128, 256, 512, 1080):
        part = torch.empty((1, g, 2), device=dev)
        a = t(lambda: lib.launch("blmm_h", (g, 1, 1), (256, 1, 1), y16, part, 1024, 1024, 1080, 1920, rh, rw))
        b = {
            g2: t(lambda: lib.launch("bl_mmnorm_h", (g2, 1, 1), (256, 1, 1), y16, part, out, g, 1e-8, 1024, 1024, 1080,
                                     1920, rh, rw))
            for g2 in (108, 216, 270, 540, 1080)
        }
        print(f"G {g:5d} blmm {a:6.1f} us  bl_mmnorm", {k: round(v, 1) for k, v in b.items()})
    print(f"bl_f write only {t(lambda: tr.bilinear(y16, (1080, 1920))):6.1f} us (fp16 out)")
    print(f"bl norm f32 {t(lambda: tr.bilinear(y16, (1080, 1920), norm=tr.minmax(y16, 1e-8))):6.1f} us")
