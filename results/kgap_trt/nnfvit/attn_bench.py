"""nnfoundation-vit attention shape (1 x 16 heads x 13824 tokens x head 66, float16): SDPA backends by padded head
width; median of 5 x 5 calls; max / mean error vs a float32 reference on the first 1024 queries."""
import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.manual_seed(0)
n, h, d = 13824, 16, 66
q, k, v = (torch.randn(1, h, n, d, device="cuda", dtype=torch.float16) * s for s in (1.5, 1.5, 1.0))
ref = F.scaled_dot_product_attention(q[:, :, :1024].float(), k.float(), v.float(), scale=d**-0.5)


def bench(f):
    for _ in range(2):
        f()
    meds = []
    for _ in range(5):
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(5):
            f()
        e.record()
        torch.cuda.synchronize()
        meds.append(s.elapsed_time(e) / 5)
    return statistics.median(meds)


with torch.inference_mode():
    for name, be in (("flash", SDPBackend.FLASH_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION),
                     ("efficient", SDPBackend.EFFICIENT_ATTENTION)):
        for width in (72, 80, 96, 128):
            qp, kp, vp = (F.pad(t, (0, width - d)) for t in (q, k, v))
            try:
                with sdpa_kernel(be):
                    def f(qp=qp, kp=kp, vp=vp):
                        return F.scaled_dot_product_attention(qp, kp, vp, scale=d**-0.5)
                    o = f()[..., :d]
                    ms = bench(f)
                err = (o[:, :, :1024].float() - ref).abs()
                print(f"{name:9s} pad {width:3d}: {ms:7.2f} ms  max {err.max().item():.2e} mean {err.mean().item():.2e}",
                      flush=True)
            except RuntimeError as exc:
                print(f"{name:9s} pad {width:3d}: unsupported ({str(exc).splitlines()[0][:80]})", flush=True)

from fastforks.kernels import flash_hacc  # noqa: E402

with torch.inference_mode():
    qp, kp, vp = (F.pad(t, (0, 72 - d)) for t in (q, k, v))
    for scores in (False, True):
        for tiles in (1, 2):
            def g(scores=scores, tiles=tiles):
                return flash_hacc.attention(qp, kp, vp, tiles=tiles, scale_dim=d, fp16_scores=scores)
            o = g()[..., :d]
            ms = bench(g)
            err = (o[:, :, :1024].float() - ref).abs()
            print(f"flash_hacc pad 72 fp16_scores={scores} tiles={tiles}: {ms:7.2f} ms  max {err.max().item():.2e} "
                  f"mean {err.mean().item():.2e}", flush=True)
