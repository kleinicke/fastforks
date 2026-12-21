"""LayerNorm variants for nnfoundation-vit widths (13824 tokens): fp16 F.layer_norm with the fp16 affine (as loaded;
statistics in fp32 inside) vs the float32 path (convert, normalise, cast); time (median of 5 x 10) and max / mean diff vs the float32 path."""
import statistics

import torch
import torch.nn.functional as F

torch.manual_seed(0)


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
    for c in (1056, 2816):
        x = (torch.randn(1, 13824, c, device="cuda") * 3 + 0.5).half()
        w, b = (torch.rand(c, device="cuda") + 0.5).half().float(), (torch.randn(c, device="cuda") * 0.1).half().float()
        wh, bh = w.half(), b.half()
        ref = F.layer_norm(x.float(), (c,), w, b, 1e-6).half()
        mixed = F.layer_norm(x, (c,), wh, bh, 1e-6)
        d = (mixed.float() - ref.float()).abs()
        print(f"C={c} fp16 affine: diff max {d.max().item():.2e} mean {d.mean().item():.2e} "
              f"exact {(d == 0).float().mean().item():.4f}")
        print(f"C={c} float32 path {bench(lambda: F.layer_norm(x.float(), (c,), w, b, 1e-6).half()):.3f} ms, "
              f"fp16 {bench(lambda: F.layer_norm(x, (c,), wh, bh, 1e-6)):.3f} ms")
        xf = x.float()
        print(f"C={c} fp32 in -> fp16 out: {bench(lambda: F.layer_norm(xf, (c,), w, b, 1e-6).half()):.3f} ms")
