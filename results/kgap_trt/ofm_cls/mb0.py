"""OneFormer class projection microbench: einsum("bqc,bqhw->bchw") of probs [1, 250, 150] with a row strip
[1, 250, 139, 1920] (one 1080x1920 chunk): contiguous probs (ld 150, align2 GEMM) vs probs viewed out of a wider
buffer (ld 152 / 160 / 256) and variants; time (median of 20 after 5 warm-ups), max |diff| / differing vs contiguous."""
import statistics

import torch

torch.manual_seed(0)
q, c, rows, w = 250, 150, 139, 1920
stripe = torch.rand((1, q, rows, w), device="cuda").half()
probs = torch.rand((1, q, c + 1), device="cuda").softmax(-1)[..., :-1].half()


def timed(fn):
    for _ in range(5):
        fn()
    ts = []
    for _ in range(20):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def padded(ld):
    buf = torch.zeros((1, q, ld), device="cuda", dtype=torch.half)
    buf[..., :c] = probs
    return buf[..., :c]


def padded_t(ld):  # probs^T [1, c, q] contiguous rows of ld (>= q)
    buf = torch.zeros((1, c, ld), device="cuda", dtype=torch.half)
    buf[..., :q] = probs.transpose(1, 2)
    return buf[..., :q].transpose(1, 2)


with torch.inference_mode():
    ref = torch.einsum("bqc,bqhw->bchw", probs, stripe)
    cases = {"contig ld150": probs}
    for ld in (152, 160, 256):
        cases[f"ld{ld}"] = padded(ld)
    for ld in (256,):
        cases[f"T ld{ld}"] = padded_t(ld)
    for name, p in cases.items():
        out = torch.einsum("bqc,bqhw->bchw", p, stripe)
        t = timed(lambda p=p: torch.einsum("bqc,bqhw->bchw", p, stripe))
        d = (out.float() - ref.float()).abs().max().item()
        print(f"{name:14s} {t:.3f} ms  max|d| {d:.3g} differing {(out != ref).sum().item()}  stride {tuple(p.stride())}")
    # K padded to 256 (zero rows) with a [1, 256, rows, w] stripe: aligned K
    s256 = torch.zeros((1, 256, rows, w), device="cuda", dtype=torch.half)
    s256[:, :q] = stripe
    for ld in (152, 160):
        b = torch.zeros((1, 256, ld), device="cuda", dtype=torch.half)
        b[:, :q, :c] = probs
        p = b[..., :c]
        out = torch.einsum("bqc,bqhw->bchw", p, s256)
        t = timed(lambda p=p: torch.einsum("bqc,bqhw->bchw", p, s256))
        d = (out.float() - ref.float()).abs().max().item()
        print(f"K256 ld{ld}     {t:.3f} ms  max|d| {d:.3g} differing {(out != ref).sum().item()}")
    with torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction and torch.no_grad():
        pass
    print("argmax of ref chunk:", f"{timed(lambda: ref[0].argmax(0)):.3f} ms")
    print(torch.cuda.get_device_name(), torch.__version__)
