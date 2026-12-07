"""Patch-embedding convs (kernel = stride, C = 3) on cuDNN: NCHW C = 3 vs a channels-last zero-padded C = 4 buffer,
including the copy of the NCHW fp16 input into that buffer. us per call (median of 5 x 30), error vs fp32."""
import statistics, time, torch, torch.nn.functional as F
torch.backends.cudnn.benchmark = True
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(0)
SHAPES = [  # (B, H, W, k, N, pad)
    (16, 256, 192, 16, 768, 2), (1, 518, 518, 14, 384, 0), (1, 518, 518, 14, 1024, 0), (1, 518, 924, 14, 1024, 0),
    (4, 518, 518, 14, 1024, 0), (1, 1022, 1918, 14, 1024, 0), (1, 1024, 1024, 16, 768, 0), (1, 1024, 1024, 16, 1280, 0),
    (16, 224, 224, 16, 768, 0), (64, 224, 224, 16, 768, 0), (1, 384, 384, 16, 1024, 0), (1, 1024, 1024, 14, 1536, 0),
]
def t(f):
    for _ in range(5): f()
    torch.cuda.synchronize()
    ms = []
    for _ in range(5):
        torch.cuda.synchronize(); s = time.perf_counter()
        for _ in range(30): f()
        torch.cuda.synchronize(); ms.append((time.perf_counter() - s) / 30 * 1e6)
    return statistics.median(ms)
for b, h, w, k, n, p in SHAPES:
    x = (torch.rand(b, 3, h, w, generator=g, device=dev) * 4.6 - 2.1).half()
    wt = (torch.randn(n, 3, k, k, generator=g, device=dev) * 0.02).half()
    bias = torch.randn(n, generator=g, device=dev).half() * 0.1
    ref = F.conv2d(x.float(), wt.float(), bias.float(), k, p)
    w4 = F.pad(wt, (0, 0, 0, 0, 0, 1)).contiguous(memory_format=torch.channels_last)
    def c4():
        buf = x.new_empty((b, h, w, 4)).permute(0, 3, 1, 2)
        buf[:, 3].zero_()
        buf[:, :3] = x
        return F.conv2d(buf, w4, bias, k, p)
    xc = x.contiguous(memory_format=torch.channels_last)
    wc = wt.contiguous(memory_format=torch.channels_last)
    row = []
    for name, f in (("nchw", lambda: F.conv2d(x, wt, bias, k, p)), ("nhwc3 (no copy)", lambda: F.conv2d(xc, wc, bias, k, p)), ("c4+copy", c4)):
        us = t(f); o = f().float()
        row.append(f"{name} {us:7.1f} us err {(o - ref).abs().mean().item():.2e}")
    print(f"B{b} {h}x{w} k{k} N{n}: " + " | ".join(row), flush=True)
