"""Microbench: LoFTR fine transformer, current kernels layout ([M, 25, C], sr_norm) vs the position-major layout
([25, M, C]: every (window, head) attention matrix is a uniform-stride view, the per-head GEMMs run on strided views
with no head transposes; v gets a ones column per head (bias) so k^T v also gives the key sum; the MLP's cat as an
addmm). Times in ms (median of 7 x 5 calls), max error vs the fp32 reference. usage: mb_fine2.py REF M [prof]"""
import copy
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks

warnings.filterwarnings("ignore")
ref, n = sys.argv[1], int(sys.argv[2])
m = fastforks.load(ref, mode="kernels", device="cuda")
tr = m._runner.net.loftr.loftr_fine
dev = torch.device("cuda")
torch.manual_seed(0)
f0 = torch.randn(n, 25, 128, device=dev).half()
f1 = torch.randn(n, 25, 128, device=dev).half()
ref32 = copy.deepcopy(tr).float()
for lay in ref32.layers:  # plain LayerNorm
    for nm in ("norm1", "norm2"):
        ln = getattr(lay, nm)
        ln.forward = torch.nn.LayerNorm.forward.__get__(ln)
PAD = 8


def prep(layer):
    c, h = layer.q_proj.weight.shape[0], layer.nhead
    d = c // h
    wq, wk, wv = (p.weight.detach() for p in (layer.q_proj, layer.k_proj, layer.v_proj))
    layer._wqk_t = torch.stack([wq.t(), wk.t()]).contiguous()  # [2, C, C]
    layer._wq_t, layer._wk_t = wq.t().contiguous(), wk.t().contiguous()
    wva = wv.new_zeros(h, d + PAD, c)
    wva[:, :d] = wv.view(h, d, c)
    layer._wva_t = wva.view(-1, c).t().contiguous()  # [C, H (D + 8)]
    bva = wv.new_zeros(h, d + PAD)
    bva[:, d] = 1
    layer._bva = bva.view(-1)
    layer._wm_t = layer.merge.weight.detach().t().contiguous()
    w1 = layer.mlp[0].weight.detach()
    layer._w1a_t, layer._w1b_t = w1[:, :c].t().contiguous(), w1[:, c:].t().contiguous()
    layer._w2_t = layer.mlp[2].weight.detach().t().contiguous()


def attn_pm(layer, x, src, same):
    """x, src: [S, N, C] position-major (rows j * N + i) -> message [S * N, C]."""
    s, nn_, c = x.shape
    h = layer.nhead
    d = c // h
    da = d + PAD
    xf, sf = x.view(-1, c), src.view(-1, c)
    if same:
        qk = torch.matmul(xf, layer._wqk_t)  # [2, T, C]
        q, k = qk[0], qk[1]
        F.elu_(qk).add_(1)
    else:
        q = F.elu_(xf @ layer._wq_t).add_(1)
        k = F.elu_(sf @ layer._wk_t).add_(1)
    va = torch.addmm(layer._bva, sf, layer._wva_t)  # [T, H (D + 8)], column D of each head = 1
    b = nn_ * h
    qb = q.as_strided((b, s, d), (d, nn_ * c, 1))
    kb = k.as_strided((b, s, d), (d, nn_ * c, 1))
    vb = va.as_strided((b, s, da), (da, nn_ * h * da, 1))
    kv = torch.baddbmm(kv_buf(b, d, da, x), kb.mT, vb, beta=0, alpha=1 / s)  # [B, D, D + 8]: kv / s | k mean
    num = torch.bmm(qb, kv)  # [B, S, D + 8]
    out = torch.empty_like(xf)
    torch.div(num[..., :d], num[..., d : d + 1].add_(1e-6 / s), out=out.as_strided((b, s, d), (d, nn_ * c, 1)))
    return out


_bufs = {}


def kv_buf(b, d, da, x):
    return x.new_empty(b, d, da)


def attn_pm5(layer, x, src, same):
    """v5: q, k by two plain GEMMs; num written by the bmm straight into the [T, C] layout, z as its own [S, N, H] map,
    then one in-place broadcast division."""
    s, nn_, c = x.shape
    h = layer.nhead
    d = c // h
    da = d + PAD
    xf, sf = x.view(-1, c), src.view(-1, c)
    q = F.elu_(xf @ layer._wq_t).add_(1)
    k = F.elu_(sf @ layer._wk_t).add_(1)
    va = torch.addmm(layer._bva, sf, layer._wva_t)
    b = nn_ * h
    qb = q.as_strided((b, s, d), (d, nn_ * c, 1))
    kb = k.as_strided((b, s, d), (d, nn_ * c, 1))
    vb = va.as_strided((b, s, da), (da, nn_ * h * da, 1))
    kv = torch.baddbmm(kv_buf(b, d, da, x), kb.mT, vb, beta=0, alpha=1 / s)
    out = torch.empty_like(xf)
    torch.bmm(qb, kv[..., :d], out=out.as_strided((b, s, d), (d, nn_ * c, 1)))
    z = x.new_empty(s, nn_, h)
    torch.bmm(qb, kv[..., d : d + 1], out=z.as_strided((b, s, 1), (1, nn_ * h, 1)))
    out.view(-1, h, d).div_(z.view(-1, h, 1).add_(1e-6 / s))
    return out


def attn_pm6(layer, x, src, same):
    """v6: as v4, the [num | z] bmm written position-major ([S, N, H, D + 8]), then one division into a contiguous
    [T, C]."""
    s, nn_, c = x.shape
    h = layer.nhead
    d = c // h
    da = d + PAD
    xf, sf = x.view(-1, c), src.view(-1, c)
    if same:
        qk = torch.matmul(xf, layer._wqk_t)  # [2, T, C]
        q, k = qk[0], qk[1]
        F.elu_(qk).add_(1)
    else:
        q = F.elu_(xf @ layer._wq_t).add_(1)
        k = F.elu_(sf @ layer._wk_t).add_(1)
    va = torch.addmm(layer._bva, sf, layer._wva_t)
    b = nn_ * h
    qb = q.as_strided((b, s, d), (d, nn_ * c, 1))
    kb = k.as_strided((b, s, d), (d, nn_ * c, 1))
    vb = va.as_strided((b, s, da), (da, nn_ * h * da, 1))
    kv = torch.baddbmm(kv_buf(b, d, da, x), kb.mT, vb, beta=0, alpha=1 / s)
    num = x.new_empty(s, nn_, h, da)
    torch.bmm(qb, kv, out=num.as_strided((b, s, da), (da, nn_ * h * da, 1)))
    return torch.div(num[..., :d], num[..., d : d + 1] + 1e-6 / s).view(-1, c)


ATT = {"v4": attn_pm, "v5": attn_pm5, "v6": attn_pm6}


def layer_pm(layer, x, src, same):
    c = x.shape[-1]
    msg = layer.norm1(ATT[VAR](layer, x, src, same) @ layer._wm_t)
    xf = x.view(-1, c)
    hid = torch.addmm(xf @ layer._w1a_t, msg, layer._w1b_t).relu_()
    return (layer.norm2(hid @ layer._w2_t).view_as(x)).add_(x)


VAR = "v4"
tr4 = copy.deepcopy(tr)
for lay in tr4.layers:
    prep(lay)


def run4(a, b):
    for lay, name in zip(tr4.layers, tr4.layer_names, strict=True):
        if name == "self":
            a, b = layer_pm(lay, a, a, True), layer_pm(lay, b, b, True)
        else:
            a = layer_pm(lay, a, b, False)
            b = layer_pm(lay, b, a, False)
    return a, b


def t(fn, k=5, r=7):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(r):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(k):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / k)
    return sorted(ts)[r // 2]


with torch.inference_mode():
    r0, r1 = ref32(f0.float(), f1.float())
    p0, p1 = f0.transpose(0, 1).contiguous(), f1.transpose(0, 1).contiguous()

    def v4():
        a, b = run4(p0, p1)
        return a.transpose(0, 1), b.transpose(0, 1)

    a, b = tr(f0, f1)
    err = max((a.float() - r0).abs().max().item(), (b.float() - r1).abs().max().item())
    print(f"v1_kernels: {t(lambda: tr(f0, f1)):.3f} ms  maxerr {err:.4f}  ref max {r0.abs().max().item():.2f}", flush=True)
    for VAR in ("v4", "v6"):
        a, b = v4()
        err = max((a.float() - r0).abs().max().item(), (b.float() - r1).abs().max().item())
        print(f"{VAR}_posmajor: {t(lambda: run4(p0, p1)):.3f} ms  maxerr {err:.4f}", flush=True)
    if "prof" in sys.argv:
        from collections import defaultdict

        from torch.profiler import ProfilerActivity, profile
        VAR = "v6"
        for name, fn in {"v6": lambda: run4(p0, p1)}.items():
            fn()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                fn()
                torch.cuda.synchronize()
            agg = defaultdict(lambda: [0.0, 0])
            for ev in p.events():
                if ev.device_type.name == "CUDA":
                    agg[ev.name][0] += ev.device_time / 1000
                    agg[ev.name][1] += 1
            print(f"--- {name} total {sum(v[0] for v in agg.values()):.3f} ms")
            for k, (tt, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:14]:
                print(f"{tt:8.3f} {c:3d}x {k[:120]}")
