import sys, torch, torch.nn.functional as F
from fastforks.kernels.cudnn_hacc import conv_half_acc
torch.manual_seed(0)
def t(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(5):
        s.record(); [fn() for _ in range(n)]; e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / n)
    return sorted(ts)[2]
print("benchmark flag", torch.backends.cudnn.benchmark)
for (n, c, k, h, w) in [(16, 64, 64, 192, 256), (16, 96, 96, 96, 128), (16, 416, 256, 96, 128), (16, 128, 128, 48, 64), (16, 64, 96, 192, 256)]:
    x = torch.randn(n, c, h, w, device="cuda").half().contiguous(memory_format=torch.channels_last)
    wt = (torch.randn(k, c, 3, 3, device="cuda") * 0.05).half().contiguous(memory_format=torch.channels_last)
    stride = 2 if c != k and c == 64 else 1
    r = {}
    torch.backends.cudnn.benchmark = False
    r["default"] = t(lambda: F.conv2d(x, wt, None, stride, 1))
    torch.backends.cudnn.benchmark = True
    r["bench"] = t(lambda: F.conv2d(x, wt, None, stride, 1))
    torch.backends.cudnn.benchmark = False
    r["hacc"] = t(lambda: conv_half_acc(x, wt, None, [1, 1], [stride, stride]))
    xn = x.contiguous(); wn = wt.contiguous()
    r["nchw"] = t(lambda: F.conv2d(xn, wn, None, stride, 1))
    fl = 2 * n * (h // stride) * (w // stride) * k * c * 9 / 1e9
    print((n, c, k, h, w, stride), {a: f"{b:.3f}ms {fl / b:.1f}TF" for a, b in r.items()})
