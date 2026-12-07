"""Microbench: maskformer masked cross-attention (Q = 250 queries, 8 heads, d = 32, keys N = 720 / 2880 / 11520, a
boolean keep mask [1, 1, Q, N]) as one SDPA call (current) vs split-KV: S key chunks batched as strided views into one
memory-efficient attention call with log-sum-exp, merged in float32. CUDA events, median of 3 x median of 9."""
import statistics

import torch
import torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"
Q, H, D = 250, 8, 32
E = H * D


def make(n, density=0.3):
    mem = torch.randn(n, 1, E, device=dev, dtype=torch.half)
    qin = torch.randn(Q, 1, E, device=dev, dtype=torch.half)
    w = torch.randn(3 * E, E, device=dev, dtype=torch.half) / E**0.5
    keep = torch.rand(1, 1, Q, n, device=dev) < density
    keep[..., :3, :] = False  # a few rows fully masked in some chunks
    keep[..., :3, 7] = True
    q = F.linear(qin, w[:E]).view(Q, 1, H, D).permute(1, 2, 0, 3)
    k = F.linear(mem, w[E : 2 * E]).view(n, 1, H, D).permute(1, 2, 0, 3)
    v = F.linear(mem, w[2 * E :]).view(n, 1, H, D).permute(1, 2, 0, 3)
    return q, k, v, keep


def base(q, k, v, keep):
    return F.scaled_dot_product_attention(q, k, v, attn_mask=keep)


def split(q, k, v, keep, s):
    n = k.shape[2]
    c = n // s
    # k / v: [1, H, N, D] views of [N, 1, H*D] memory -> [S, H, c, D] views
    ks = k.reshape(1, H, s, c, D)[0].transpose(0, 1) if False else k[0].unflatten(1, (s, c)).transpose(0, 1)
    vs = v[0].unflatten(1, (s, c)).transpose(0, 1)
    qs = q.expand(s, -1, -1, -1)
    bias = torch.zeros(keep.shape, device=dev, dtype=q.dtype).masked_fill_(keep.logical_not(), float("-inf"))
    bs = bias[0, 0].unflatten(1, (s, c)).transpose(0, 1)[:, None]  # [S, 1, Q, c]
    o, lse = torch.ops.aten._scaled_dot_product_efficient_attention(qs, ks, vs, bs.expand(-1, H, -1, -1), True)[:2]
    # a row with no kept key in a chunk returns lse 0 and output 0: its weight must be 0
    has = keep[0, 0].unflatten(1, (s, c)).any(-1).t()[:, None]  # [S, 1, Q]
    lse = lse[..., : q.shape[2]].masked_fill(has.logical_not(), float("-inf"))  # [S, H, Q]
    wgt = (lse - lse.amax(0)).exp_()
    wgt = wgt.div_(wgt.sum(0))
    return torch.einsum("shqd,shq->hqd", o.float(), wgt)[None].half()


def cudnn(q, k, v, keep):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    bias = torch.zeros(keep.shape, device=dev, dtype=q.dtype).masked_fill_(keep.logical_not(), float("-inf"))
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)


def bench(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(9):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        meds.append(statistics.median(ts))
    return statistics.median(meds)


with torch.inference_mode():
    for n in (720, 2880, 11520):
        q, k, v, keep = make(n)
        ref = base(q, k, v, keep)
        exact = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=keep)
        print(f"N={n:6d} base {bench(lambda: base(q, k, v, keep)):8.1f} us  err_vs_fp32 {(ref.float() - exact).abs().max().item():.2e}", flush=True)
        try:
            o = cudnn(q, k, v, keep)
            print(f"N={n:6d} cudnn {bench(lambda: cudnn(q, k, v, keep)):8.1f} us  err_vs_fp32 {(o.float() - exact).abs().max().item():.2e}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"N={n:6d} cudnn failed: {str(e)[:120]}", flush=True)
        for s in (2, 4, 8, 16):
            if n % s or (n // s) % 8:
                continue
            o = split(q, k, v, keep, s)
            err = (o.float() - exact).abs().max().item()
            print(f"N={n:6d} S={s:2d} {bench(lambda s=s: split(q, k, v, keep, s)):8.1f} us  err_vs_fp32 {err:.2e}  vs_base {(o - ref).abs().max().item():.2e}", flush=True)
