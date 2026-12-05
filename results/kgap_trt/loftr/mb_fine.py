"""Microbench: LoFTR fine transformer (2 layers self / cross on [M, 25, 128] fp16 windows, the model's weights).
v0 current eager; v1 + sr_norm LayerNorm; v2 v1 + channel-major linear attention (projections as weight-broadcast
bmm, no head transposes, no cat); v3 torch.compile of v0 (reference ceiling). Times in ms (median of 7 x 5 calls), max
error vs the fp32 reference. usage: mb_fine.py REF M [compile]"""
import copy
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks.matching.models.loftr.net.loftr import LoFTREncoderLayer
from fastforks.shared.sr_layer_norm import fast_layer_norm

warnings.filterwarnings("ignore")
ref, n = sys.argv[1], int(sys.argv[2])
m = fastforks.load(ref, mode="kernels", device="cuda")
tr = m._runner.net.loftr.loftr_fine
dev = torch.device("cuda")
torch.manual_seed(0)
f0 = torch.randn(n, 25, 128, device=dev).half()
f1 = torch.randn(n, 25, 128, device=dev).half()
ref32 = copy.deepcopy(tr).float()
tr1 = copy.deepcopy(tr)
fast_layer_norm(tr1, dev)


def prep(layer: LoFTREncoderLayer):
    c, h = layer.q_proj.weight.shape[0], layer.nhead
    d = c // h
    wq, wk, wv = (p.weight.detach() for p in (layer.q_proj, layer.k_proj, layer.v_proj))
    # rows (head, part, d): the projections' output viewed [B * H, parts, D, L]
    layer._wqkv = torch.stack([w.view(h, d, c) for w in (wq, wk, wv)], 1).reshape(3 * c, c).contiguous()
    layer._wkv = torch.stack([w.view(h, d, c) for w in (wk, wv)], 1).reshape(2 * c, c).contiguous()
    layer._wq = wq.contiguous()
    layer._wm_t = layer.merge.weight.detach().t().contiguous()
    w1 = layer.mlp[0].weight.detach()
    layer._w1a_t, layer._w1b_t = w1[:, :c].t().contiguous(), w1[:, c:].t().contiguous()


def lin_attn_cm(layer, x, source, same):
    b, l, c = x.shape
    s = source.shape[1]
    h = layer.nhead
    d = c // h
    if same:
        qkv = torch.bmm(layer._wqkv.expand(b, -1, -1), x.mT).view(b * h, 3, d, l)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    else:
        q = torch.bmm(layer._wq.expand(b, -1, -1), x.mT).view(b * h, d, l)
        kv = torch.bmm(layer._wkv.expand(b, -1, -1), source.mT).view(b * h, 2, d, s)
        k, v = kv[:, 0], kv[:, 1]
    q = F.elu(q).add_(1)
    k = F.elu(k).add_(1)
    kv = torch.bmm(k, v.mT).div_(s)  # [BH, D, D]
    km = k.mean(2, keepdim=True, dtype=torch.float32).to(q.dtype)  # [BH, D, 1]
    num = torch.bmm(kv.mT, q)  # [BH, D, L]
    z = torch.bmm(km.mT, q).add_(1e-6 / s)  # [BH, 1, L]
    out = num.div_(z).view(b, c, l)
    return torch.bmm(out.mT, layer._wm_t.expand(b, -1, -1))  # [B, L, C]


def layer_v2(layer, x, source, same):
    msg = layer.norm1(lin_attn_cm(layer, x, source, same))
    hid = torch.addmm(
        (x.view(-1, x.shape[-1]) @ layer._w1a_t), msg.view(-1, msg.shape[-1]), layer._w1b_t
    ).relu_()
    out = layer.norm2(layer.mlp[2](hid)).view_as(x)
    return x + out


tr2 = copy.deepcopy(tr1)
for lay in tr2.layers:
    prep(lay)


def run2(a, b):
    for lay, name in zip(tr2.layers, tr2.layer_names, strict=True):
        if name == "self":
            a, b = layer_v2(lay, a, a, True), layer_v2(lay, b, b, True)
        else:
            a = layer_v2(lay, a, b, False)
            b = layer_v2(lay, b, a, False)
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
    variants = {"v0": lambda: tr(f0, f1), "v1": lambda: tr1(f0, f1), "v2": lambda: run2(f0, f1)}
    if "compile" in sys.argv:
        variants["v3"] = torch.compile(lambda: tr(f0, f1))
    for name, fn in variants.items():
        a, b = fn()
        err = max((a.float() - r0).abs().max().item(), (b.float() - r1).abs().max().item())
        print(f"{name}: {t(fn):.3f} ms  maxerr {err:.4f}", flush=True)
    if "prof" in sys.argv:
        from collections import defaultdict

        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            run2(f0, f1)
            torch.cuda.synchronize()
        agg = defaultdict(lambda: [0.0, 0])
        for ev in p.events():
            if ev.device_type.name == "CUDA":
                agg[ev.name][0] += ev.device_time / 1000
                agg[ev.name][1] += 1
        for k, (tt, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:20]:
            print(f"{tt:8.3f} {c:3d}x {k[:140]}")
