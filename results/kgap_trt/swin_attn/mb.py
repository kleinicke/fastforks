"""LOG 205 microbench: swin_attn kernels against swin_v1.fast's `_attention` (bias + mask add, SDPA) on the census
shapes (census.log). q, k, v are views into a packed qkv as in `_block_forward`; both outputs are reshaped to the
projection's [B, nW * N, C] input. Errors against an fp32 SDPA reference (max / mean abs).
usage: mb.py   (one line per shape: us per call, median of 7 x 20 calls; mb0.log ran the KC = 6 / 6 with 2 CTAs / 18
variants, mb1.log the kept KC = 6 kernel)"""
import statistics
import sys

import torch
import torch.nn.functional as F

import fastforks.shared.swin_v1.fast  # noqa: F401
from fastforks.kernels import swin_attn

fast = sys.modules["fastforks.shared.swin_v1.fast"]
dev = torch.device("cuda")
N, D = 144, 32


def t_us(fn, n=20, rounds=7):
    for _ in range(3):
        fn()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    r = []
    for _ in range(rounds):
        s.record()
        for _ in range(n):
            fn()
        e.record()
        e.synchronize()
        r.append(s.elapsed_time(e) * 1000 / n)
    return statistics.median(r)


# (B, grid h, grid w, heads); each with shift 0 and 6
SHAPES = [(5, 3, 3, 16), (5, 11, 11, 4), (5, 6, 6, 8), (5, 2, 2, 32),  # ben2
          (1, 6, 6, 24), (1, 22, 22, 6), (1, 3, 3, 24), (1, 11, 11, 12), (1, 3, 3, 48),  # birefnet / rmbg
          (1, 6, 6, 16), (1, 22, 22, 4),  # inspyrenet
          (2, 3, 5, 4), (3, 1, 2, 2)]  # odd grids, correctness
torch.manual_seed(0)
for b, gh, gw, nh in SHAPES:
    for shift in (0, 6):
        nw, c = gh * gw, nh * D
        qkv = (torch.randn(b, nw * N, 3 * c, device=dev) * 1.5).half()
        q, k, v = qkv.view(b, nw, N, 3, nh, D).permute(3, 0, 1, 4, 2, 5).unbind(0)
        bias = (torch.randn(nh, N, N, device=dev) * 2).half()
        g = fast._Geometry(gh * 12, gw * 12, 12, shift, dev, torch.float16)  # noqa: SLF001
        mask = g.mask

        def ref_fp32():
            add = bias.float()[None] + (0 if mask is None else mask.float())  # [nW or 1, nH, N, N]
            qf, kf, vf = (t.float().flatten(0, 1) for t in (q, k, v))
            o = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=add.repeat(b, 1, 1, 1) if mask is not None
                                               else add.expand(qf.shape[0], -1, -1, -1))
            return o.transpose(1, 2).reshape(b, nw * N, c)

        def cur():
            return fast._attention(q, k, v, bias[None], mask).reshape(b, nw * N, c)  # noqa: SLF001

        ref = ref_fp32()
        row = {}
        errs = {}
        o = cur()
        errs["cur"] = ((o.float() - ref).abs().max().item(), (o.float() - ref).abs().mean().item())
        row["cur"] = t_us(cur)
        def kf():
            return swin_attn.attention(q, k, v, bias, gw, shift).reshape(b, nw * N, c)
        o = kf()
        errs["kern"] = ((o.float() - ref).abs().max().item(), (o.float() - ref).abs().mean().item())
        row["kern"] = t_us(kf)
        gf = 4 * b * nw * nh * N * N * D / 1e9
        print(f"B{b} {gh}x{gw} nH{nh} shift{shift} {gf:.2f}GF " + " ".join(f"{k}={v:.1f}" for k, v in row.items())
              + " | err " + " ".join(f"{k}={m:.2e}/{a:.1e}" for k, (m, a) in errs.items()), flush=True)
