"""Fused head + accumulation (vol_head_accum_h) vs cuDNN head + bias add + vol_accum_h, per class count. ms per window."""

import torch

from fastforks.kernels import vol_norm

torch.manual_seed(0)
dev = "cuda"
cl = torch.channels_last_3d


def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / n)
    return sorted(ts)[2]


with torch.inference_mode():
    for shape, classes in [((128, 128, 128), 27), ((128, 128, 128), 19), ((112, 112, 128), 118), ((112, 112, 128), 64),
                           ((112, 112, 128), 40)]:
        head = torch.nn.Conv3d(32, classes, 1).to(dev, torch.float16, memory_format=cl).eval()
        feats = torch.randn(1, 32, *shape, device=dev, dtype=torch.float16).contiguous(memory_format=cl)
        g = torch.rand(shape, device=dev, dtype=torch.float16)
        acc0 = torch.randn(1, classes, *shape, device=dev, dtype=torch.float16).contiguous(memory_format=cl)[0]
        w32 = head.weight.reshape(classes, -1).float()

        def ref(acc=acc0.clone()):
            vol_norm.accumulate_(acc, head(feats)[0], g)
            return acc

        def fused(acc=acc0.clone()):
            vol_norm.head_accumulate_(acc, feats[0], w32, head.bias, g)
            return acc

        a, b = acc0.clone(), acc0.clone()
        vol_norm.accumulate_(a, head(feats)[0], g)
        vol_norm.head_accumulate_(b, feats[0], w32, head.bias, g)
        diff = (a.float() - b.float()).abs()
        print(f"{shape} C={classes}: cuDNN+accum {bench(ref):.3f} ms, fused {bench(fused):.3f} ms, "
              f"differing {(diff > 0).float().mean().item():.2e}, max {diff.max().item():.3e}")
