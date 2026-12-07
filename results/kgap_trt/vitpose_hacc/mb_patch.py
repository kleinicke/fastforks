"""LOG 207: patch embedding (16x16 stride 16, pad 2, 3 -> 768, 16 crops 256x192) variants: us per call (median of 5 x 50) and error vs fp32."""
import statistics, sys, time, torch, torch.nn.functional as F
torch.backends.cudnn.benchmark = True
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(0)
x = (torch.rand(16, 3, 256, 192, generator=g, device=dev) * 4.6 - 2.1).half()
w = (torch.randn(768, 3, 16, 16, generator=g, device=dev) * 0.02).half()
b = torch.randn(768, generator=g, device=dev).half() * 0.1
ref = F.conv2d(x.float(), w.float(), b.float(), 16, 2)
def t(f):
    for _ in range(5): f()
    torch.cuda.synchronize()
    ms = []
    for _ in range(5):
        torch.cuda.synchronize(); s = time.perf_counter()
        for _ in range(50): f()
        torch.cuda.synchronize(); ms.append((time.perf_counter() - s) / 50 * 1e6)
    return statistics.median(ms)
xc = x.contiguous(memory_format=torch.channels_last)
wc = w.contiguous(memory_format=torch.channels_last)
x4 = F.pad(x, (0, 0, 0, 0, 0, 1)).contiguous(memory_format=torch.channels_last)
w4 = F.pad(w, (0, 0, 0, 0, 0, 1)).contiguous(memory_format=torch.channels_last)
x8 = F.pad(x, (0, 0, 0, 0, 0, 5)).contiguous(memory_format=torch.channels_last)
w8 = F.pad(w, (0, 0, 0, 0, 0, 5)).contiguous(memory_format=torch.channels_last)
v = {
    "conv nchw": lambda: F.conv2d(x, w, b, 16, 2),
    "conv nhwc c3": lambda: F.conv2d(xc, wc, b, 16, 2),
    "conv nhwc c4": lambda: F.conv2d(x4, w4, b, 16, 2),
    "conv nhwc c8": lambda: F.conv2d(x8, w8, b, 16, 2),
    "conv nhwc c8 + pad cost": lambda: F.conv2d(F.pad(x, (0, 0, 0, 0, 0, 5)).contiguous(memory_format=torch.channels_last), w8, b, 16, 2),
}
for k, f in v.items():
    us = t(f)
    o = f().float()
    print(f"{k:28s} {us:8.1f} us  max {(o - ref).abs().max().item():.2e} mean {(o - ref).abs().mean().item():.2e}", flush=True)
