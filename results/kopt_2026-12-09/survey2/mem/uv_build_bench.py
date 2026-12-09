"""Per-call view-plane uv table build variants (MoGe kernels neck): CUDA time per build, max diff vs the CPU addmm."""
import sys

import torch

import fastforks.depth as task
from fastforks.depth.models.moge import model as mm

ref, (h, w) = sys.argv[1], (994, 1482)
m = task.load(ref, mode="kernels", device="cuda")
r = m._runner
rows, cols = mm.grid(h, w, r.ctx.params.resolution_level)
a, dev = w / h, torch.device("cuda")
print(f"== {ref} {h}x{w}: grid {rows}x{cols}, levels {[(rows << i, cols << i, wt.shape[0]) for i, (wt, _) in enumerate(r.neck_uv)]}")


def ref_tables():
    out = []
    for i, (wt, bias) in enumerate(r.neck_uv):
        uv = mm.view_plane_uv(cols << i, rows << i, a, "cpu")
        out.append(torch.addmm(bias.cpu(), uv.reshape(-1, 2), wt.cpu().t()).half().view(1, rows << i, cols << i, -1))
    return out


def v_cast(i, wt, bias):  # current: fp32 broadcast add, half out
    u, v = mm._plane_axes(cols << i, rows << i, a, dev)
    t = torch.empty((1, rows << i, cols << i, wt.shape[0]), device=dev, dtype=torch.float16)
    torch.add(torch.addcmul(bias, u[:, None], wt[:, 0]), v[:, None, None] * wt[:, 1], out=t[0])
    return t


def v_half(i, wt, bias):  # fp16 parts, half broadcast add
    u, v = mm._plane_axes(cols << i, rows << i, a, dev)
    t = torch.empty((1, rows << i, cols << i, wt.shape[0]), device=dev, dtype=torch.float16)
    torch.add(torch.addcmul(bias, u[:, None], wt[:, 0]).half(), (v[:, None, None] * wt[:, 1]).half(), out=t[0])
    return t


def v_mm(i, wt, bias):  # fp32 GEMM [h, 2] @ [2, w * C] (v, 1) x (w_v tiled, bias + u w_u), then half
    u, v = mm._plane_axes(cols << i, rows << i, a, dev)
    c = wt.shape[0]
    rhs = torch.stack([wt[:, 1].repeat(cols << i), torch.addcmul(bias, u[:, None], wt[:, 0]).reshape(-1)])
    lhs = torch.stack([v, torch.ones_like(v)], 1)
    return torch.mm(lhs, rhs).half().view(1, rows << i, cols << i, c)


def v_rep(i, wt, bias):  # row of fp16 (bias + u w_u) repeated, then += v w_v per row (both contiguous-ish)
    u, v = mm._plane_axes(cols << i, rows << i, a, dev)
    t = torch.empty((1, rows << i, cols << i, wt.shape[0]), device=dev, dtype=torch.float32)
    t[0] = torch.addcmul(bias, u[:, None], wt[:, 0])
    t[0] += v[:, None, None] * wt[:, 1]
    return t.half()


def _split(x):
    hi = x.half()
    return hi, (x - hi.float()).half()


def v_mm16(i, wt, bias):  # fp16 GEMM, fp32 accumulation, one fp16 rounding: hi / lo splits keep fp32-level terms
    u, v = mm._plane_axes(cols << i, rows << i, a, dev)
    hh, ww, c = rows << i, cols << i, wt.shape[0]
    vh, vl = _split(v)
    ah, al = _split(torch.addcmul(bias, u[:, None], wt[:, 0]).reshape(-1))
    wh, wl = (p.repeat(ww) for p in _split(wt[:, 1]))
    one = torch.ones_like(vh)
    lhs = torch.zeros((hh, 8), device=dev, dtype=torch.float16)
    lhs[:, :5] = torch.stack([vh, vh, vl, one, one], 1)
    rhs = torch.zeros((8, ww * c), device=dev, dtype=torch.float16)
    rhs[:5] = torch.stack([wh, wl, wh, ah, al])
    t = torch.empty((1, hh, ww, c), device=dev, dtype=torch.float16)
    torch.mm(lhs, rhs, out=t[0].view(hh, ww * c))
    return t


_parts = {}


def _flat_parts(i, wt, bias):  # per size, small: (bias + u w_u) flat [w * C], w_v tiled [w * C], v [h]
    if i not in _parts:
        u, v = mm._plane_axes(cols << i, rows << i, a, dev)
        _parts[i] = (torch.addcmul(bias, u[:, None], wt[:, 0]).reshape(1, -1), wt[:, 1].repeat(cols << i)[None], v[:, None])
    return _parts[i]


def v_flat(i, wt, bias):  # one 2-D broadcast addcmul [h, w * C], half out, small parts cached
    ar, wr, v = _flat_parts(i, wt, bias)
    t = torch.empty((1, rows << i, cols << i, wt.shape[0]), device=dev, dtype=torch.float16)
    torch.addcmul(ar, v, wr, out=t[0].view(rows << i, -1))
    return t


def v_cast_c(i, wt, bias):  # `cast` with the small parts cached (launch count only)
    ar, wr, v = _flat_parts(i, wt, bias)
    t = torch.empty((1, rows << i, cols << i, wt.shape[0]), device=dev, dtype=torch.float16)
    torch.add(ar.view(1, cols << i, -1), (v * wt[:, 1])[:, None], out=t[0])
    return t


want = ref_tables()
torch.backends.cuda.matmul.allow_tf32 = False
for name, f in (("cast", v_cast), ("half", v_half), ("mm", v_mm), ("flat", v_flat), ("cast_c", v_cast_c)):
    got = [f(i, wt, bias) for i, (wt, bias) in enumerate(r.neck_uv)]
    diff = max((g.float().cpu() - x.float()).abs().max().item() for g, x in zip(got, want))
    ne = sum((g.cpu() != x).sum().item() for g, x in zip(got, want))
    for _ in range(3):
        [f(i, wt, bias) for i, (wt, bias) in enumerate(r.neck_uv)]
    ts = []
    for _ in range(9):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        [f(i, wt, bias) for i, (wt, bias) in enumerate(r.neck_uv)]
        e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    ts.sort()
    print(f"{name:5s} median {ts[4]:.3f} ms  max|diff| {diff:.3g}  elements differing {ne}")
