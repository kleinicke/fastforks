"""D-FINE-X HGNetv2 dense ReLU conv shapes (640 input): cudnn_convolution_relu (fp32 acc, current) vs fvm_conv
conv_fused act=1 (fp16 acc) vs cudnn_hacc conv + relu_. GPU us per call (CUDA graph of 20 calls, median of 7) and max
abs error vs an fp32 conv of the same fp16 inputs. usage: mb.py"""
import torch

from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import cudnn_hacc, fvm_conv

dev = torch.device("cuda")
fvm_conv.load(dev)
hacc = cudnn_hacc.load(dev)
CL = torch.channels_last
# (C, K, R, H, stride, calls) from sites.py dfine-x-coco 800 1344
SHAPES = [(128, 128, 3, 80, 1, 11), (2560, 512, 1, 40, 1, 4), (64, 64, 3, 160, 1, 6), (512, 1024, 1, 40, 1, 5),
          (512, 128, 3, 80, 1, 1), (5120, 1024, 1, 20, 1, 1), (1024, 2048, 1, 20, 1, 2), (1280, 256, 1, 80, 1, 1),
          (4096, 1024, 1, 20, 1, 1), (256, 512, 1, 80, 1, 2), (2048, 512, 1, 40, 1, 1), (896, 256, 1, 80, 1, 1),
          (448, 64, 1, 160, 1, 1), (64, 32, 3, 320, 1, 1)]


def gpu_us(fn, n=20):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for _ in range(n):
            fn()
    gr.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(7):
        e0.record()
        gr.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3 / n)
    return sorted(ts)[3]


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), flush=True)
    tot = [0.0, 0.0, 0.0]
    with torch.inference_mode():
        for c, k, r, h, st, cnt in SHAPES:
            x = (torch.randn(1, c, h, h, device=dev) * 0.5).half().contiguous(memory_format=CL)
            w = (torch.randn(k, c, r, r, device=dev) / (c * r * r) ** 0.5).half().contiguous(memory_format=CL)
            b = (torch.randn(k, device=dev) * 0.1).half()
            p = r // 2
            ref = torch.relu(torch.nn.functional.conv2d(x.float(), w.float(), b.float(), st, p))
            fa = lambda: torch.cudnn_convolution_relu(x, w, b, (st, st), (p, p), (1, 1), 1)  # noqa: E731
            fb = lambda: conv_fused(x, w, b, None, (p, p), (st, st), 1)  # noqa: E731
            fc = lambda: hacc.conv(x, w, b, (p, p), (st, st), (1, 1)).relu_()  # noqa: E731
            res = []
            for i, f in enumerate((fa, fb, fc)):
                y = f()
                err = (y.float() - ref).abs().max().item()
                t = gpu_us(f)
                tot[i] += cnt * t
                res.append(f"{t:7.1f} us err {err:.2e}")
            print(f"C{c} K{k} {r}x{r} {h}^2 x{cnt}: cudnn " + " | fvm ".join(res[:2]) + " | hacc " + res[2], flush=True)
    print(f"weighted total us: cudnn {tot[0]:.0f} fvm {tot[1]:.0f} hacc {tot[2]:.0f}")
