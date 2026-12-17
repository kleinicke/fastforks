"""_AvgPool (ResEnc skip, stride 2) variants on channels_last_3d fp16 maps of the nnfoundation-cnn 200^3 call (padded
224^3): time (median of 5 x 20 calls) and mismatches vs the current float32 strided-view sum."""
import statistics

import torch

from fastforks.volume._nnunet import _AvgPool

torch.manual_seed(0)
pool = _AvgPool((2, 2, 2))


def views_mean(x: torch.Tensor) -> torch.Tensor:
    """One fp16 reduction over a split view (float accumulation)."""
    n, c, d, h, w = x.shape
    v = x[:, :, : d // 2 * 2, : h // 2 * 2, : w // 2 * 2].permute(0, 2, 3, 4, 1)
    v = v.reshape(n, d // 2, 2, h // 2, 2, w // 2, 2, c) if not v.is_contiguous() else v.view(n, d // 2, 2, h // 2, 2, w // 2, 2, c)
    return v.mean(dim=(2, 4, 6)).permute(0, 4, 1, 2, 3)


def views_unfold(x: torch.Tensor) -> torch.Tensor:
    """Split view, float32 sum in the reference order (8 adds fused by torch: no)."""
    n, c, d, h, w = x.shape
    v = x[:, :, : d // 2 * 2, : h // 2 * 2, : w // 2 * 2].unflatten(2, (d // 2, 2)).unflatten(4, (h // 2, 2)).unflatten(6, (w // 2, 2))
    return v.sum(dim=(3, 5, 7), dtype=torch.float32).mul_(0.125).to(x.dtype)


def bench(f, x):
    for _ in range(3):
        f(x)
    meds = []
    for _ in range(5):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(20):
            f(x)
        e.record()
        torch.cuda.synchronize()
        meds.append(s.elapsed_time(e) / 20)
    return statistics.median(meds)


with torch.inference_mode():
    for c, n in ((32, 224), (64, 112), (128, 56), (256, 28), (320, 14)):
        x = torch.nn.functional.leaky_relu(torch.randn(1, c, n, n, n, device="cuda", dtype=torch.float16), 0.01)
        x = x.contiguous(memory_format=torch.channels_last_3d)
        ref = pool(x)
        row = [f"{c}x{n}^3"]
        for name, f in (("current", pool), ("mean", views_mean), ("sum32", views_unfold)):
            y = f(x)
            mism = (y != ref).sum().item()
            row.append(f"{name} {bench(f, x):.3f} ms mism {mism} cl {y.is_contiguous(memory_format=torch.channels_last_3d)}")
        print(" | ".join(row), flush=True)
        del x, ref, y
