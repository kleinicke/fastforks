"""omni-dc backbone 3x3 convs (float32, TF32, channels_last, padded 1008x1488 input): conv + bias + ReLU (+ residual)
as separate PyTorch calls vs cuDNN's fused `cudnn_convolution_relu` / `cudnn_convolution_add_relu`; median of 5 x 10."""
import statistics

import torch
import torch.nn.functional as F

torch.manual_seed(0)
cl = torch.channels_last


def bench(f):
    for _ in range(3):
        f()
    meds = []
    for _ in range(5):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(10):
            f()
        e.record()
        torch.cuda.synchronize()
        meds.append(s.elapsed_time(e) / 10)
    return statistics.median(meds)


with torch.inference_mode():
    for ci, co, h, w in ((64, 64, 1008, 1488), (128, 128, 504, 744), (64, 64, 504, 744), (128, 64, 1008, 1488)):
        x = torch.randn(1, ci, h, w, device="cuda").contiguous(memory_format=cl)
        r = torch.randn(1, co, h, w, device="cuda").contiguous(memory_format=cl)
        wt = (torch.randn(co, ci, 3, 3, device="cuda") * 0.05).contiguous(memory_format=cl)
        b = torch.randn(co, device="cuda")
        ref = F.relu(F.conv2d(x, wt, b, 1, 1))
        fused = torch.cudnn_convolution_relu(x, wt, b, (1, 1), (1, 1), (1, 1), 1)
        ref2 = F.relu(F.conv2d(x, wt, b, 1, 1) + r)
        fused2 = torch.cudnn_convolution_add_relu(x, wt, r, 1.0, b, (1, 1), (1, 1), (1, 1), 1)
        row = [
            f"{ci}->{co} {h}x{w}",
            f"conv {bench(lambda: F.conv2d(x, wt, None, 1, 1)):.3f}",
            f"conv+b+relu {bench(lambda: F.relu(F.conv2d(x, wt, b, 1, 1))):.3f}",
            f"fused_relu {bench(lambda: torch.cudnn_convolution_relu(x, wt, b, (1, 1), (1, 1), (1, 1), 1)):.3f}",
            f"conv+b+add+relu {bench(lambda: F.relu(F.conv2d(x, wt, b, 1, 1) + r)):.3f}",
            f"fused_add_relu {bench(lambda: torch.cudnn_convolution_add_relu(x, wt, r, 1.0, b, (1, 1), (1, 1), (1, 1), 1)):.3f}",
            f"maxdiff {(ref - fused).abs().max().item():.2e} / {(ref2 - fused2).abs().max().item():.2e}",
            f"cl {fused.is_contiguous(memory_format=cl)} {fused2.is_contiguous(memory_format=cl)}",
        ]
        print(" | ".join(row), flush=True)
        del x, r, ref, fused, ref2, fused2
