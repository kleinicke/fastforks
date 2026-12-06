"""Transposed conv (kernel = stride) into a concat slice: cuDNN transpose vs cuBLAS GEMM + scatter vs cuDNN 1x1 conv +
bias-add scatter; time, error vs float32, and the allocator's resident bytes after the first call (cuBLAS workspace)."""
import torch
import torch.nn.functional as F
from torch import nn

torch.manual_seed(0)


def ms(f, n=20):
    for _ in range(3):
        f()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def scatter_view(out, d, h, w, s):
    v = out.permute(0, 2, 3, 4, 1).unflatten(1, (d, s[0])).unflatten(3, (h, s[1])).unflatten(5, (w, s[2]))
    return v.permute(0, 1, 3, 5, 2, 4, 6, 7)


def gemm(up, x, out):
    n, cin, d, h, w = x.shape
    s = up.stride
    weight = up.weight.permute(0, 2, 3, 4, 1).reshape(cin, -1)
    taps = torch.addmm(up.bias.repeat(8), x.permute(0, 2, 3, 4, 1).reshape(-1, cin), weight)
    scatter_view(out, d, h, w, s).copy_(taps.view(n, d, h, w, *s, -1))


def conv1(up, x, out):
    n, cin, d, h, w = x.shape
    s, cout = up.stride, up.out_channels
    weight = up.weight.permute(2, 3, 4, 1, 0).reshape(-1, cin, 1, 1, 1).contiguous(memory_format=torch.channels_last_3d)
    taps = F.conv3d(x, weight)
    torch.add(taps.permute(0, 2, 3, 4, 1).view(n, d, h, w, *s, cout), up.bias, out=scatter_view(out, d, h, w, s))


with torch.inference_mode():
    for n, cin, cout, dims in [(1, 64, 32, (64, 64, 64)), (1, 128, 64, (32, 32, 32)), (2, 64, 32, (48, 48, 48))]:
        up = nn.ConvTranspose3d(cin, cout, 2, 2).cuda().half()
        x = torch.randn(n, cin, *dims, device="cuda").half().contiguous(memory_format=torch.channels_last_3d)
        ref32 = F.conv_transpose3d(x.float(), up.weight.float(), up.bias.float(), 2)
        buf = torch.empty(n, 2 * cout, *ref32.shape[2:], device="cuda", dtype=torch.half,
                          memory_format=torch.channels_last_3d)
        row = []
        for name, f in [("cudnn", lambda: buf[:, :cout].copy_(up(x))), ("gemm", lambda: gemm(up, x, buf[:, :cout])),
                        ("conv1x1", lambda: conv1(up, x, buf[:, :cout]))]:
            buf.zero_()
            f()
            err = (buf[:, :cout].float() - ref32).abs().max().item()
            row.append(f"{name} {ms(f):.3f} ms err {err:.2e}")
        print(f"{n}x{cin}->{cout} {dims}: " + "; ".join(row))
    torch.cuda.synchronize()
    print(f"allocated after all (cuBLAS workspace included if any): {torch.cuda.memory_allocated() / 2**20:.1f} MiB")
