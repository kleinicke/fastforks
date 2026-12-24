"""Inference-only fast path for S2M2 (general: any input size, no per-size compile / autotune / cudnn.benchmark).

prepare_kernels(model) then model.forward_fast(img0, img1) (images [1,3,H,W], values 0..255, padded /32).
  - pure fp16 weights + activations, channels_last everywhere: conv <-> transformer permutes become free views
    (upstream: NCHW tensors -> cuDNN nchw<->nhwc conversions + .contiguous() copies, ~10 % of the time)
  - convs and linear layers with their bias, activation and residual in one kernel (`conv_ops`), the
    ConvGRU's with its gate math (`gru_conv`); they write straight into the buffers the next ones read
  - attention: fused q|k|v projection, SDPA on strided views (no head transposes), residual folded into the output
    projection; the relative-PE attention of the feature pyramid no longer builds the [N, N, 32] PE tensor (2.1 GB at
    Midd-F): pe_sum = attention marginals over rows / columns x small 1D tables (exact)
  - Unet / MRT up path: 1x1 conv before bilinear x2 (linear ops commute; 4x fewer conv FLOPs)
  - initial disparity (optimal transport): rows are independent -> processed in row chunks (bounded memory), fp32
  - refinement: disparity / conf / occ kept fp32; cost-volume lookup = 1D linear interpolation by gather with fp32
    coordinates (upstream: grid_sample with fp16 coordinates, 0.5 px steps beyond x = 512)
  - CNN backbone one image at a time, GroupNorm as 2 in-place passes; full-res tail (upsampling) without 9x unfold
"""

import math
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import CubinModule, linear
from fastforks._core.patch import base_type, is_base, override
from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc, gru_conv
from fastforks.kernels import s2m2 as s2m2_kernels
from fastforks.kernels.cudnn_hacc import conv_half_acc
from fastforks.shared.row_strips import row_strips

from ..net.attentions import BasicAttnBlock, ConvBlock2D, CrossAttn, GlobalAttnBlock, SelfAttn
from ..net.feature_fusion import FeatureFusion
from ..net.refinenet import ConvGRU, GlobalRefiner, LocalRefiner
from ..net.stacked_MRT import MRT, StackedMRT
from ..net.submodules import CNNEncoder, DispInit, UpsampleMask1x, UpsampleMask4x
from ..net.unet import Unet
from ..net.utils import custom_sinc

CL = torch.channels_last
OT_BYTES = 512 * 2**20  # working-set budget of one optimal-transport row chunk
# on-the-fly cost volume (no [h, w, w] correlation volume) when the volume would exceed CV_OTF_BYTES: the lookup path then
# keeps the two LayerNormed feature maps, 2*h*w*C fp16, instead of h*w*w fp16
CV_OTF_BYTES = 256 * 2**20
# low-memory mode for very large inputs (exact; slower GRU): ConvGRU in row strips instead of full-size fused buffers,
# when one image's 1/4-res C-channel map exceeds LOWMEM_BYTES (XL: > ~16 MP input)
LOWMEM_BYTES = 768 * 2**20
GRU_STRIP_BYTES = 128 * 2**20
CV_CHUNK_BYTES = 256 * 2**20  # correlation rows materialized at a time for the optimal transport (on-the-fly mode)
ATTN_BYTES = 256 * 2**20  # budget of one explicit (relative-PE) attention score chunk


def _cl(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous(memory_format=CL)


# ------------------------------------------------------------------------------------------------ convs
RELU, GELU, SIGMOID = 1, 5, 9  # activation codes of `conv_ops`
ACT: dict[type, int] = {nn.GELU: GELU, nn.ReLU: RELU, nn.Sigmoid: SIGMOID}
_K = [None]
_GRU: list[Any] = [None]


def kern() -> CubinModule:
    """s2m2 kernels of the device prepare_kernels() ran on (one device per process)."""
    return cast("CubinModule", _K[0])


def conv(
    m: nn.Module, x: torch.Tensor, act: int = 0, r: torch.Tensor | None = None, out: torch.Tensor | None = None
) -> torch.Tensor:
    """act(conv(x) + b (+ r)) of the prepared Conv2d m; out: a channels-last tensor or channel slice to write into."""
    m = cast("Any", m)
    return conv_half_acc(x, m.weight, m.bias, m.padding, m.stride, m.dilation, res=r, act=act, out=out)


def _conv_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return conv(self, x)


def lin(
    w: torch.Tensor,
    b: torch.Tensor | None,
    x: torch.Tensor,
    act: int = 0,
    r: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """act(x @ w[K, C]^T + b (+ r)) of rows x [..., C] in one pass, b fp32; out: dense [P, K] destination."""

    def rows(t: torch.Tensor) -> torch.Tensor:  # [1, C, P, 1]
        return t.reshape(1, -1, 1, t.shape[-1]).permute(0, 3, 1, 2)

    r4, o4 = (None if t is None else rows(t) for t in (r, out))
    y = conv_ops.conv_fused(rows(x), w[:, :, None, None], None, r4, (0, 0), (1, 1), act, shift=b, out=o4)
    return y.permute(0, 2, 3, 1).view(*x.shape[:-1], w.shape[0])


def run_seq(seq: nn.Module, x: torch.Tensor, r: torch.Tensor | None = None) -> torch.Tensor:
    """nn.Sequential with each conv's activation in its epilogue; r = residual of the last module, a conv."""
    mods = list(cast("nn.Sequential", seq))
    while mods:
        m = mods.pop(0)
        if not is_base(m, nn.Conv2d):
            x = m(x)
            continue
        act = ACT.get(base_type(mods[0]), 0) if mods else 0
        if act:
            mods.pop(0)
        x = conv(m, x, act, None if mods else r)
    return x


STRIP_BYTES = 32 * 2**20  # inputs of one row strip of a local (conv / row-attention) block


def strips(fn: Callable[..., torch.Tensor], xs: list[torch.Tensor], halo: int) -> torch.Tensor:
    """`row_strips` with strips of STRIP_BYTES."""
    per_row = sum(x.shape[0] * x.shape[1] for x in xs) * xs[0].shape[3] * xs[0].element_size()
    return row_strips(fn, xs, max(8, STRIP_BYTES // per_row), halo)


def strips_inplace(fn: Callable[..., torch.Tensor], x: torch.Tensor, halo: int) -> torch.Tensor:
    """x = fn(x) for a local block (receptive field +-halo rows, C_out == C_in) in row strips written back into x: the
    original halo rows above each strip are saved before they are overwritten (no second full-size map). Same strip
    inputs as strips() -> same result."""
    N, C, H, W = x.shape
    rows = max(8, STRIP_BYTES // (N * C * W * x.element_size()))
    if rows + 2 * halo >= H:
        return fn(x)
    prev = None  # original rows [r0 - halo, r0)
    for r0 in range(0, H, rows):
        r1 = min(H, r0 + rows)
        cur = x[:, :, r0 : min(H, r1 + halo)]
        y = fn(cur if prev is None else torch.cat([prev, cur], 2))
        top = 0 if prev is None else prev.shape[2]
        prev = x[:, :, max(r0, r1 - halo) : r1].clone() if r1 < H else None
        x[:, :, r0:r1] = y[:, :, top : top + r1 - r0]
        del y
    return x


def strips_into_inplace(fn: Callable[..., torch.Tensor], x: torch.Tensor, halo: int) -> torch.Tensor:
    """strips_into(fn, [x], halo, C) writing each image's result rows back into x (C_out == C_in): the original halo
    rows above a strip are saved before they are overwritten; fn reads its strip input before writing dst."""
    N, C, H, W = x.shape
    rows = max(8, STRIP_BYTES // (C * W * x.element_size())) * N
    if rows + 2 * halo >= H:
        rows = H
    for i in range(N):
        prev = None
        for r0 in range(0, H, rows):
            r1 = min(H, r0 + rows)
            cur = x[i : i + 1, :, r0 : min(H, r1 + halo)]
            inp = cur if prev is None else torch.cat([prev, cur], 2)
            top = 0 if prev is None else prev.shape[2]
            prev = x[i : i + 1, :, max(r0, r1 - halo) : r1].clone() if r1 < H else None
            fn([inp], top, r1 - r0, x[i : i + 1, :, r0:r1])
            del inp, cur
    return x


def strips_into(fn: Callable[..., torch.Tensor], xs: list[torch.Tensor], halo: int, cout: int) -> torch.Tensor:
    """strips() per image for blocks that write their result rows straight into the output (no per-strip copy):
    fn(strip_xs, top, nrows, dst) writes rows [top, top + nrows) of the strip's result into dst, a dense channels-last
    [1, cout, nrows, W] view of the output."""
    N, _, H, W = xs[0].shape
    per_row = sum(x.shape[1] for x in xs) * W * xs[0].element_size()
    rows = max(8, STRIP_BYTES // per_row) * N
    out = torch.empty((N, cout, H, W), device=xs[0].device, dtype=xs[0].dtype, memory_format=CL)
    for i in range(N):
        for r0 in range(0, H, rows if rows + 2 * halo < H else H):
            r1 = min(H, r0 + rows) if rows + 2 * halo < H else H
            a, b = max(0, r0 - halo), min(H, r1 + halo)
            fn([x[i : i + 1, :, a:b] for x in xs], r0 - a, r1 - r0, out[i : i + 1, :, r0:r1])
    return out


def _up2x_into(y: torch.Tensor, dst: torch.Tensor, ys: torch.Tensor, oy0: int = 0, nrows: int | None = None) -> None:
    """bilinear x2 of channels-last y into dst (pointer of a channels-last tensor or slot view, pixel stride ys);
    only output rows [oy0, oy0 + nrows) if given."""
    N, C, H, W = y.shape
    nrows = 2 * H if nrows is None else nrows
    k = kern()
    k.launch("up2x_nhwc8", *linear(N * nrows * 2 * W * (C // 8)), y, dst, N, H, W, C, ys, oy0, nrows)


def ff_up(ff: nn.Module, z_skip: torch.Tensor, seq: nn.Module, z_low: torch.Tensor) -> torch.Tensor:
    """FeatureFusion(z_skip, Sequential(Upsample(x2 bilinear), Conv1x1)(z_low)) without materializing the upsampled tensor
    or the concat copy: conv before upsampling (exact up to rounding); z_skip is copied into slot 0 of the concat buffer,
    the x2 upsampling kernel writes slot 1, the gate mix reads both slots."""
    y = conv(cast("Any", seq)[1], z_low)
    N, C, _, _ = y.shape
    H, W = z_skip.shape[-2:]
    # per-image row strips: the concat buffer exists only for one strip (memory), output rows written in place
    out = torch.empty((N, C, H, W), device=y.device, dtype=y.dtype, memory_format=CL)
    rows = max(8, STRIP_BYTES // (2 * C * W * y.element_size()))
    for i in range(N):
        for r0 in range(0, H, rows):
            r1 = min(H, r0 + rows)
            zc = torch.empty((1, 2 * C, r1 - r0, W), device=y.device, dtype=y.dtype, memory_format=CL)
            zc[:, :C] = z_skip[i : i + 1, :, r0:r1]
            _up2x_into(y[i : i + 1], zc[:, C:], 2 * C, r0, r1 - r0)
            _ff_core(ff, zc, 0, out[i : i + 1, :, r0:r1])
            del zc
    return out


def ff_down(ff: nn.Module, z_skip: torch.Tensor, seq: nn.Module, z_hi: torch.Tensor) -> torch.Tensor:
    """FeatureFusion(z_skip, Sequential(AvgPool2d(2), Conv1x1)(z_hi)) with the 1x1 conv writing straight into slot 1 of
    the concat buffer."""
    pool, conv1 = cast("Any", seq)
    N, C, H, W = z_skip.shape
    p = pool(z_hi)
    zc = torch.empty((N, 2 * C, H, W), device=p.device, dtype=p.dtype, memory_format=CL)
    conv(conv1, p, out=zc[:, C:])
    del p
    zc[:, :C] = z_skip
    return strips_into(lambda t, top, n, dst: _ff_core(ff, t[0], top, dst), [zc], 0, C)


def _ff_core(self: nn.Module, z: torch.Tensor, top: int, dst: torch.Tensor) -> None:
    """FeatureFusion on one image's strip z = [z0 | z1], whose rows from `top` on are those of dst; the first convs read
    the others (halo)."""
    m, C, n = cast("Any", self), dst.shape[1], dst.shape[2]
    z = _cl(z)

    def two(seq: nn.Module, act: int = 0, out: torch.Tensor | None = None) -> torch.Tensor:
        c0, _, c1 = cast("nn.Sequential", seq)[:3]
        return conv(c1, conv(c0, z, GELU)[:, :, top : top + n], act, out=out)

    w = two(m.feature_gate, SIGMOID)
    two(m.feature_fusion, out=dst)
    z = z[:, :, top : top + n]
    kern().launch("gate_mix8", *linear(dst.numel() // 8), dst, w, z, z[:, C:], dst.numel() // C, C, 2 * C)


def _ln(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, x.shape[-1:])


# ------------------------------------------------------------------------------------------------ conv blocks
def _ff_forward(self: nn.Module, z0: torch.Tensor, z1: torch.Tensor) -> torch.Tensor:
    """The FeatureFusion with 3x3 convs, in row strips."""
    return strips_into(lambda t, top, n, dst: _ff_core(self, torch.cat(t, 1), top, dst), [z0, z1], 1, z0.shape[1])


def _convblock_forward(self: nn.Module, z: torch.Tensor) -> torch.Tensor:
    """ConvBlock2D in place (no call site reuses its input: Unet enc*/dec* get temporaries)."""
    return strips_into_inplace(lambda t, top, n, dst: _convblock_core(self, _cl(t[0]), top, n, dst), _cl(z), 2)


def _convblock_core(self: nn.Module, z: torch.Tensor, top: int, n: int, dst: torch.Tensor) -> None:
    """3x3 path on the strip with halo; the pointwise 1x1 path only on the strip's own rows, its last conv adds the 3x3
    path as residual and writes the output rows straight into dst."""
    m = cast("Any", self)
    a = run_seq(m.convs, z)
    c0, act, c1 = m.convs_1x
    conv(c1, conv(c0, z[:, :, top : top + n], ACT[base_type(act)]), r=a[:, :, top : top + n], out=dst)


# ------------------------------------------------------------------------------------------------ attention
def _heads(t: torch.Tensor, n: int, heads: int, hd: int) -> torch.Tensor:
    """[..., heads*hd] (any batch dims flattened to n sequences) -> [n, heads, L, hd] strided view."""
    return t.reshape(n, -1, heads, hd).transpose(1, 2)


def _qkv(attn: nn.Module, zn: torch.Tensor) -> torch.Tensor:
    return lin(attn._wqkv, None, zn)  # v bias folded into attn._pbias (softmax rows sum to 1)


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor | None:
    """flash attention needs head_dim <= 256; above (XL level 0: one 384-d head) PyTorch falls back to the sm80
    mem-efficient kernel, slower here than explicit fp16 matmul + softmax (called on row strips: bounded memory)."""
    if q.shape[-1] <= 256:
        o = F.scaled_dot_product_attention(q, k, v)
        if out is not None:
            out.copy_(o.transpose(1, 2).reshape(out.shape))
        return o
    if q.shape[-1] == 384 and q.dtype == torch.half and q.is_cuda:
        y = _attn384(q, k, v, out)
        if y is not False:
            return y
    n, h, L, d = q.shape
    q3, k3, v3 = (t.reshape(n * h, t.shape[2], d) for t in (q, k, v))  # views for the strided q|k|v slices
    a = torch.baddbmm(
        q3.new_empty(()).expand(n * h, L, k3.shape[1]),
        q3,
        k3.transpose(1, 2),
        beta=0,
        alpha=d**-0.5,
    ).softmax(-1)  # scale inside the GEMM: no extra pass over q
    if out is not None and h == 1:  # [n, L, d] rows of the caller's merged output buffer: no merge / cat copy
        torch.bmm(a, v3, out=out.view(n, L, d))
        return None
    o = torch.bmm(a, v3).view(n, h, L, d)
    if out is not None:
        out.copy_(o.transpose(1, 2).reshape(out.shape))
    return o


def _attn384(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor | bool:
    """attn_d384 kernel (s2m2_kernels.cu, flash-style, fp16-accumulate MMAs) on [n, H, L, 384] strided views sharing
    strides (q|k|v slices of one projection, or of two same-shaped ones). Writes out ([n*L, 384] rows, H == 1) or
    returns o [n, H, L, 384]; False if the layout is not supported."""
    n, H, L, d = q.shape
    st = q.stride()
    if (
        k.stride() != st
        or v.stride() != st
        or st[3] != 1
        or k.shape != q.shape
        or v.shape != q.shape
        or any((t.data_ptr() % 16) or (st[2] % 8) for t in (q, k, v))
    ):
        return False
    if out is not None and H == 1:
        o, ost, ret = out, (L * d, 0, d), None
    else:
        o = torch.empty((n, H, L, d), device=q.device, dtype=q.dtype)
        ost, ret = o.stride()[:3], o
    kern().launch(
        "attn_d384",
        *(((L + 63) // 64, n * H, 1), (128, 1, 1)),
        q,
        k,
        v,
        o,
        st[0],
        st[1],
        st[2],
        *ost,
        H,
        L,
        float(d**-0.5),
        smem=2 * 32 * (384 + 8) * 2,
    )
    if out is not None and ret is not None:
        out.copy_(ret.transpose(1, 2).reshape(out.shape))
    return ret


def _merge(o: torch.Tensor) -> torch.Tensor:
    """[n, heads, L, hd] -> [n*L, heads*hd]."""
    n, h, L, d = o.shape
    return o.transpose(1, 2).reshape(n * L, h * d)


def _cross(attn: nn.Module, z: torch.Tensor, seq_shape: tuple[int, ...]) -> torch.Tensor:
    """symmetric cross attention between the two batch halves of z (NHWC or [B, N, C]), residual included,
    out of place (z may be a block input that is still needed). seq_shape = (sequences per half, length)."""
    zn = _ln(z)
    qkv = _qkv(attn, zn)
    del zn
    D = attn.num_heads * attn.head_dim
    B = z.shape[0] // 2
    q, k, v = qkv[..., :D], qkv[..., D : 2 * D], qkv[..., 2 * D :]
    n = seq_shape[0]

    def hv(t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return _heads(t[s], n, attn.num_heads, attn.head_dim)

    a, b = slice(0, B), slice(B, None)
    if attn.head_dim > 256:  # explicit path writes both halves into one buffer (no cat)
        o = torch.empty((z.numel() // z.shape[-1], D), device=z.device, dtype=z.dtype)
        half = o.shape[0] // 2
        sdpa(hv(q, a), hv(k, b), hv(v, b), out=o[:half])
        sdpa(hv(q, b), hv(k, a), hv(v, a), out=o[half:])
        del qkv, q, k, v
        return lin(attn.proj.weight, attn._pbias, o, r=z).view(z.shape)
    xo = sdpa(hv(q, a), hv(k, b), hv(v, b))
    yo = sdpa(hv(q, b), hv(k, a), hv(v, a))
    del qkv, q, k, v
    o = torch.cat([_merge(xo), _merge(yo)], 0)
    del xo, yo
    return lin(attn.proj.weight, attn._pbias, o, r=z).view(z.shape)


def _self(attn: nn.Module, z: torch.Tensor, n: int, pe: torch.Tensor | None = None) -> torch.Tensor:
    """self attention over n sequences of z (flattened) + residual; returns the new z."""
    zn = _ln(z)
    qkv = _qkv(attn, zn)
    del zn
    D = attn.num_heads * attn.head_dim
    q, k, v = (_heads(qkv[..., i * D : (i + 1) * D], n, attn.num_heads, attn.head_dim) for i in range(3))
    if pe is None:
        o = sdpa(q, k, v)
    else:
        o = _attn_rel_pe(attn, q, k, v, pe)
    del qkv, q, k, v
    return lin(attn.proj.weight, attn._pbias, _merge(o), r=z).view(z.shape)


def _attn_rel_pe(attn: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
    """softmax(q k^T * scale) v + pe_proj(sum_j attn_ij pe_ij), without the [N, N, 32] pe tensor:
    pe_ij = .5 [px(x_i - x_j) | py(y_i - y_j)], so sum_j attn_ij px(.) = sum_{x_j} (sum_{y_j} attn_ij) Tx[x_i, x_j]."""
    Tx, Ty, h, w = pe
    n, H, N, hd = q.shape
    d2 = (hd + w + h + 7) // 8 * 8
    if d2 <= 256:
        return _attn_rel_pe_flash(attn, q, k, v, pe, d2)
    out = torch.empty((n, H, N, hd), device=q.device, dtype=q.dtype)
    per = max(1, ATTN_BYTES // (N * N * 2 * 3))
    qf, kf, vf, of = (t.reshape(n * H, N, hd) for t in (q, k, v, out))
    for s in range(0, n * H, per):
        e = min(n * H, s + per)
        a = torch.bmm(qf[s:e] * attn.scale, kf[s:e].transpose(1, 2)).softmax(-1)  # [c, N, N]
        o = torch.bmm(a, vf[s:e])
        # marginals of the attention over yj / xj (i = (yi, xi), j = (yj, xj)) as GEMVs with a ones vector (fp32
        # accumulation, contiguous reads; a strided sum over yj is ~10x slower)
        a3 = a.view(-1, h, w)
        mx = torch.matmul(a.new_ones((1, 1, h)), a3).view(e - s, h, w, w)  # [c, yi, xi, xj]
        my = torch.matmul(a3, a.new_ones((1, w, 1))).view(e - s, h, w, h)  # [c, yi, xi, yj]
        del a, a3
        pex = torch.einsum("cyax,axd->cyad", mx, Tx)
        pey = torch.einsum("cyaj,yjd->cyad", my, Ty)
        ps = torch.cat([pex, pey], -1).view(e - s, N, -1)
        of[s:e] = lin(attn.pe_proj.weight, attn.pe_proj._b32, ps, r=o)
    return out


def _attn_rel_pe_flash(
    attn: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, pe: torch.Tensor, d2: torch.Tensor
) -> torch.Tensor:
    """_attn_rel_pe with ONE flash-attention call and no [N, N] score tensor: the attention marginals over y_j / x_j are
    attention outputs for one-hot values, so V' = [v | onehot(x_j) | onehot(y_j)] (q, k zero-padded to the same width;
    zeros do not change the scores) gives o, mx[i, x_j] = sum_yj a_ij and my[i, y_j] = sum_xj a_ij in one pass."""
    Tx, Ty, h, w = pe
    n, H, N, hd = q.shape
    dev, dt = q.device, q.dtype
    Q = torch.zeros((n, H, N, d2), device=dev, dtype=dt)
    K = torch.zeros((n, H, N, d2), device=dev, dtype=dt)
    V = torch.zeros((n, H, N, d2), device=dev, dtype=dt)
    Q[..., :hd] = q
    K[..., :hd] = k
    V[..., :hd] = v
    j = torch.arange(N, device=dev)[:, None]
    # one-hot rows by comparison: an index_put of the scalar 1 copies it from the host (no CUDA graph capture)
    oh = torch.cat((j % w == torch.arange(w, device=dev), j // w == torch.arange(h, device=dev)), 1)
    V[..., hd : hd + w + h] = oh.to(dt)
    o2 = F.scaled_dot_product_attention(Q, K, V, scale=attn.scale)
    del Q, K, V
    c = n * H
    o = o2[..., :hd]
    mx = o2[..., hd : hd + w].reshape(c, h, w, w)  # [c, yi, xi, xj]
    my = o2[..., hd + w : hd + w + h].reshape(c, h, w, h)  # [c, yi, xi, yj]
    pex = torch.einsum("cyax,axd->cyad", mx, Tx)
    pey = torch.einsum("cyaj,yjd->cyad", my, Ty)
    ps = torch.cat([pex, pey], -1).view(c, N, -1)
    out = lin(attn.pe_proj.weight, attn.pe_proj._b32, ps, r=o.reshape(c, N, hd).contiguous())
    return out.view(n, H, N, hd)


def _pe_tables(
    h: int, w: int, pe_dim: int, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """1D halves of utils.get_pe (same arithmetic in `dtype`): Tx[x_i, x_j] = .5 * pe_x[x_i - x_j + w - 1], Ty likewise."""

    def table(L_n: int) -> torch.Tensor:
        L = 2 * L_n + 1
        sig = 5 / pe_dim
        pos = torch.linspace(-3, 3, L, device=device).to(dtype).tanh()
        dim_t = torch.linspace(-1, 1, pe_dim // 2, device=device).to(dtype)
        p = custom_sinc((dim_t[None, :] - pos[:, None]) / sig)
        p = F.normalize(p, p=2, dim=-1)
        i = torch.arange(L_n, device=device)
        return (0.5 * p[(i[:, None] - i[None, :]) + L_n - 1]).to(dtype).contiguous()

    return table(w), table(h)


def _ffn_(ffn: nn.Module, z: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """FFN block with residual; out: dense [P, C] destination (rows of the block's output strip: no strip copy)."""
    l1, _, l2 = cast("Any", ffn).ffn
    return lin(l2.weight, l2._b32, lin(l1.weight, l1._b32, _ln(z), act=GELU), r=z, out=out)


def _attn_pair(attn: nn.Module, z0: torch.Tensor, z1: torch.Tensor, cross: bool) -> list[torch.Tensor]:
    """(cross or self) attention + residual on the two images' row strips z0, z1 [1, rows, W, C] (dense views), each
    processed on its own (no copy of the two strips into one batch). Cross: image 0 attends to image 1 and vice versa."""
    D = attn.num_heads * attn.head_dim
    qkv = [_qkv(attn, _ln(z)) for z in (z0, z1)]
    n = z0.shape[0] * z0.shape[1]

    def hv(t: torch.Tensor, i: int) -> torch.Tensor:
        return _heads(t[..., i * D : (i + 1) * D], n, attn.num_heads, attn.head_dim)

    res = []
    for a in (0, 1):
        b = 1 - a if cross else a
        q, k, v = hv(qkv[a], 0), hv(qkv[b], 1), hv(qkv[b], 2)
        if attn.head_dim > 256:
            o = torch.empty((z0.numel() // z0.shape[-1], D), device=z0.device, dtype=z0.dtype)
            sdpa(q, k, v, out=o)
        else:
            o = _merge(sdpa(q, k, v))
        res.append(o)
    del qkv
    return [lin(attn.proj.weight, attn._pbias, o, r=z).view(z.shape) for o, z in zip(res, (z0, z1), strict=True)]


def _basic_attn_pair_forward(self: nn.Module, z: torch.Tensor) -> torch.Tensor:
    """BasicAttnBlock on the 2-image channels-last z in row strips; per strip the two images' rows are dense views
    (inputs read in place) and the last FFN writes straight into the output rows (no strip copies)."""
    N, C, H, W = z.shape
    z = _cl(z)
    rows = max(8, STRIP_BYTES // (N * C * W * z.element_size()))
    # in place: a strip's output rows depend only on the same input rows, which are fully read (into new tensors) by the
    # first attention of the strip; no call site reuses the block input (forward_fast keeps its own copy of py4[0])
    out = z
    for r0 in range(0, H, rows):
        r1 = min(H, r0 + rows)
        zs = [z[i : i + 1, :, r0:r1].permute(0, 2, 3, 1) for i in (0, 1)]  # [1, rows, W, C] dense views
        zs = _attn_pair(self.cross_attn.attn, zs[0], zs[1], True)
        zs = [_ffn_(self.ffn_c, t) for t in zs]
        zs = _attn_pair(self.self_attn.attn, zs[0], zs[1], False)
        for i, t in enumerate(zs):
            dst = out[i : i + 1, :, r0:r1].permute(0, 2, 3, 1)
            if not dst.is_contiguous():  # the FFN kernel writes through a flat view
                raise RuntimeError("FFN output slice must be contiguous")
            _ffn_(self.ffn, t, out=dst.view(-1, C))
        del zs
    return out


def _basic_attn_forward(self: nn.Module, z: torch.Tensor, pe: torch.Tensor | None = None) -> torch.Tensor:
    """1D (row-wise) attention block on a channels-last [B, C, H, W] tensor, in row strips; returns channels-last."""
    N, C, H, W = z.shape
    if N == 2 and max(8, STRIP_BYTES // (N * C * W * z.element_size())) < H:
        return _basic_attn_pair_forward(self, z)  # several strips: avoid the strip copies (one strip: no copies anyway)
    return strips(lambda t: _basic_attn_core(self, t), [z], 0)


def _basic_attn_core(self: nn.Module, z: torch.Tensor) -> torch.Tensor:
    zh = z.permute(0, 2, 3, 1).contiguous()  # free view for channels-last input
    B2, H, W, C = zh.shape
    zh = _cross(self.cross_attn.attn, zh, (B2 // 2 * H, W))  # out of place: the block input stays intact
    zh = _ffn_(self.ffn_c, zh)
    zh = _self(self.self_attn.attn, zh, B2 * H)
    zh = _ffn_(self.ffn, zh)
    return zh.permute(0, 3, 1, 2)


def _global_attn_forward(self: nn.Module, z: torch.Tensor, pe: torch.Tensor | None = None) -> torch.Tensor:
    zh = z.permute(0, 2, 3, 1).contiguous()
    B, H, W, C = zh.shape
    zh = zh.view(B, H * W, C)
    if self.cross_attn is not None:
        zh = _cross(self.cross_attn.attn, zh, (B // 2, H * W))
        zh = _ffn_(self.ffn_c, zh)
    zh = _self(self.self_attn.attn, zh, B, pe if self.self_attn.attn.use_pe else None)
    zh = _ffn_(self.ffn, zh)
    return zh.view(B, H, W, C).permute(0, 3, 1, 2)


# ------------------------------------------------------------------------------------------------ unet / MRT
def _unet_forward(self: nn.Module, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pe = None
    if self.use_pe:
        H, W = z.shape[-2:]
        h, w = H // 8, W // 8
        Tx, Ty = _pe_tables(h, w, 32, z.dtype, z.device)
        pe = (Tx, Ty, h, w)
    z0 = self.enc0(z)
    z1 = self.enc1(run_seq(self.down_conv0, z0))
    z2 = self.enc2(run_seq(self.down_conv1, z1))
    z3 = run_seq(self.down_conv2, z2)
    for block in self.enc3s:
        z3 = block(z3, pe)
    for block in self.dec3s:
        z3 = block(z3, pe)
    z2n = self.dec2(ff_up(self.concat_conv2, z2, self.up_conv2, z3))
    del z2
    z1n = self.dec1(ff_up(self.concat_conv1, z1, self.up_conv1, z2n))
    del z1
    z0n = self.dec0(ff_up(self.concat_conv0, z0, self.up_conv0, z1n))
    return z0n, z1n, z2n, z3


def _mrt_forward(
    self: nn.Module,
    z0: torch.Tensor,
    z1: torch.Tensor | None = None,
    z2: torch.Tensor | None = None,
    z3: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(
        z0, list
    ):  # list input (emptied here): the caller holds no reference, inputs freed as soon as replaced
        zs = z0
        z0, z1, z2, z3 = zs
        zs.clear()
    z0 = self.enc_attn0(z0)
    z1 = self.enc_attn1(ff_down(self.down_concat1, z1, self.down_conv0, z0))
    z2 = self.enc_attn2(ff_down(self.down_concat2, z2, self.down_conv1, z1))
    z3 = ff_down(self.down_concat3, z3, self.down_conv2, z2)
    for block in self.enc_attn3s:
        z3 = block(z3)
    for block in self.dec_attn3s:
        z3 = block(z3)
    z2 = self.dec_attn2(ff_up(self.up_concat2, z2, self.up_conv2, z3))
    z1 = self.dec_attn1(ff_up(self.up_concat1, z1, self.up_conv1, z2))
    z0 = self.dec_attn0(ff_up(self.up_concat0, z0, self.up_conv0, z1))
    return z0, z1, z2, z3


def _stacked_forward(
    self: nn.Module,
    z0: torch.Tensor,
    z1: torch.Tensor | None = None,
    z2: torch.Tensor | None = None,
    z3: torch.Tensor | None = None,
) -> torch.Tensor:
    if isinstance(z0, list):  # list input (emptied): no reference to the pyramid kept while the MRTs run
        zs = list(z0)
        z0.clear()
        for u in self.uformer_list:
            zs = list(u(zs))
        return zs[0]
    for u in self.uformer_list:
        z0, z1, z2, z3 = u(z0, z1, z2, z3)
    return z0


# ------------------------------------------------------------------------------------------------ backbone
def _group_norm_(x: torch.Tensor, gn: nn.Module) -> torch.Tensor:
    """GroupNorm in place on a channels-last tensor (2 passes: stats, x*s + t)."""
    N, C, H, W = x.shape
    G = gn.num_groups
    if x.dtype == torch.half and x.is_contiguous(memory_format=CL) and (C // G) % 8 == 0 and G <= 32 and C // 8 <= 256:
        k = kern()
        CV = C // 8
        # deterministic: per-block fp64 partials (fixed-order block reduction, no atomics), summed here in fixed order
        ppb = max(1, 256 // CV)
        nb = min((H * W + ppb - 1) // ppb, 1024)
        part = torch.empty((N, nb, G, 2), device=x.device, dtype=torch.float64)
        k.launch("gn_stats", *((nb, N, 1), (ppb * CV, 1, 1)), x, part, 0, H * W, C, G)
        acc = part.sum(dim=1)
        cnt = float(H * W * (C // G))
        mean = acc[..., 0] / cnt
        k.launch(
            "gn_stats",
            *((nb, N, 1), (ppb * CV, 1, 1)),
            x,
            part,
            mean.float().contiguous(),
            H * W,
            C,
            G,
        )
        var = part[..., 1].sum(dim=1) / cnt
        rstd = torch.rsqrt(var.float() + gn.eps)
        s = rstd.repeat_interleave(C // G, dim=1) * gn.weight.float()
        k.launch(
            "affine_nc8",
            *linear(N * H * W * CV),
            x,
            s.contiguous(),
            gn.bias.float().contiguous(),
            mean.float().contiguous(),
            H * W,
            C,
            N,
            G,
        )
        return x
    xf = x.float().reshape(N, G, -1)
    variance, mean = torch.var_mean(xf, dim=-1, correction=0, keepdim=True)
    y = ((xf - mean) * torch.rsqrt(variance + gn.eps)).reshape_as(x)
    x.copy_(y * gn.weight.float().view(1, C, 1, 1) + gn.bias.float().view(1, C, 1, 1))
    return x


STEM_HALO = 8  # full-res rows: conv1_down 5x5/2 (2) + 3x3 at 1/2 (2), kept even


def _encoder_forward(self: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """conv0 + conv1_down (full-res part, local) in row strips, GroupNorm on the whole 1/2-res map (2 passes),
    conv2 + residual in strips."""

    def stem(t: torch.Tensor) -> torch.Tensor:
        return run_seq(self.conv1_down, run_seq(self.conv0, t))

    rows = max(64, (STRIP_BYTES // (self.norm1.num_channels * x.shape[3])) // 2 * 2)  # C-ch half-res output per row
    x2 = row_strips(stem, [x], rows, STEM_HALO, 2)
    x2 = _group_norm_(x2, self.norm1)

    def blk(t: torch.Tensor) -> torch.Tensor:
        t = _cl(t)
        return run_seq(self.conv2, t, r=t)

    x2 = strips_inplace(blk, x2, 2)
    return self.conv2_down(x2), x2


# ------------------------------------------------------------------------------------------------ disparity init
def _dispinit_forward(
    self: nn.Module, feature: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """optimal transport per image row (rows are independent problems) in row chunks, fp32 Sinkhorn on the fp16
    correlation (as upstream under autocast); soft-argmax window and disparity in fp32.
    Returns disparity, conf, occ [1,1,h,w] fp32 and the raw correlation [h, w, w] fp16."""
    if feature.shape[0] != 2:
        raise ValueError(f"batch size 1 only (left + right features), got {feature.shape[0]}")
    if _use_otf(*feature.shape[2:], feature.shape[1]):
        return _dispinit_otf(self, feature)
    f = F.layer_norm(
        feature.permute(0, 2, 3, 1).contiguous(),
        feature.shape[1:2],
        self.layer_norm.weight,
        self.layer_norm.bias,
        self.layer_norm.eps,
    )
    h, w = f.shape[1:3]
    cv = torch.bmm(f[0], f[1].transpose(1, 2))  # [h, w(left i), w(right j)]
    del f
    dev = cv.device
    if cv.is_contiguous():
        return _ot_kernels(self, cv, h, w)
    mask = torch.triu(torch.ones((w, w), dtype=torch.bool, device=dev), diagonal=1) if self.use_positivity else None
    marg = torch.cat([torch.ones([w], device=dev), torch.full([1], float(w), device=dev)]) / (2 * w)
    lm = marg.log()
    log_const = math.log(2 * w)
    disp = torch.empty((h, w), device=dev)
    conf = torch.empty((h, w), device=dev)
    occ = torch.empty((h, w), device=dev)
    xg = torch.arange(w, device=dev, dtype=torch.float32)
    rows = max(1, OT_BYTES // ((w + 1) ** 2 * 4 * 4))
    pl = 2
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        a = cv[r0:r1].float()
        if mask is not None:
            a.masked_fill_(mask, -1e4)
        a = F.pad(a, (0, 1, 0, 1))  # dustbins
        v = lm - torch.logsumexp(a, dim=1)
        u = lm - torch.logsumexp(a + v[:, None, :], dim=2)
        for _ in range(self.ot_iter - 1):
            v = lm - torch.logsumexp(a + u[:, :, None], dim=1)
            u = lm - torch.logsumexp(a + v[:, None, :], dim=2)
        a.add_(u[:, :, None]).add_(v[:, None, :])
        p = a[:, :-1, :-1].add_(log_const).exp_()  # [r, w, w] view
        if mask is not None:
            p.masked_fill_(mask, 0)
        am = p.argmax(dim=2, keepdim=True)
        c = torch.zeros((r1 - r0, w, 1), device=dev, dtype=p.dtype)
        cl = torch.zeros((r1 - r0, w, 1), device=dev, dtype=p.dtype)
        for k in range(2 * pl + 1):
            idx = am + (k - pl)
            ok = (idx >= 0) & (idx < w)
            wt = torch.gather(p, 2, idx.clamp(0, w - 1)).mul_(ok)
            c += wt
            cl += wt * idx
        eps = 1e-4
        disp[r0:r1] = (xg.to(p.dtype) - ((cl + eps) / (c + eps)).squeeze(2)).float()
        conf[r0:r1] = c.squeeze(2)
        occ[r0:r1] = p.sum(dim=2)
        del a, p
    return disp[None, None], conf[None, None], occ[None, None], cv


def _use_otf(h: int, w: int, C: int) -> bool:
    return C in (64, 128, 192, 256, 384, 512) and h * w * w * 2 > CV_OTF_BYTES


def _dispinit_otf(
    self: nn.Module, feature: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """on-the-fly variant: the LayerNormed features and their correlation are materialized only CV_CHUNK_BYTES worth of
    rows at a time for the optimal transport (rows are independent; same LayerNorm, cuBLAS GEMM and OT kernels per
    chunk), and the refinement lookups recompute their few correlations from the raw transformer output (kept anyway
    for the refiners) + per-pixel LayerNorm statistics (OtfCostVolume)."""
    _, C, h, w = feature.shape
    x = feature.permute(0, 2, 3, 1)
    if not x.is_contiguous():
        x = x.contiguous()
    ln = self.layer_norm
    rows = max(1, min(h, CV_CHUNK_BYTES // (w * w * 2)))
    buf = torch.empty((rows, w, w), device=x.device, dtype=x.dtype)
    disp, conf, occ = (torch.empty((h, w), device=x.device) for _ in range(3))
    ms = torch.empty((2, h, w, 2), device=x.device)
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        xc = x[:, r0:r1]
        f = F.layer_norm(xc, (C,), ln.weight, ln.bias, ln.eps)
        var, mean = torch.var_mean(xc.float(), dim=-1, unbiased=False)
        ms[:, r0:r1, :, 0] = mean
        ms[:, r0:r1, :, 1] = torch.rsqrt(var + ln.eps)
        del var, mean
        cv = torch.bmm(f[0], f[1].transpose(1, 2), out=buf[: r1 - r0])
        del f
        _ot_kernels(self, cv, r1 - r0, w, (disp[r0:r1], conf[r0:r1], occ[r0:r1]))
    del buf
    return (
        disp[None, None],
        conf[None, None],
        occ[None, None],
        OtfCostVolume(x, ms, ln.weight.float().contiguous(), ln.bias.float().contiguous()),
    )


def _ot_kernels(
    self: nn.Module, cv: torch.Tensor, h: int, w: int, outs: list[torch.Tensor] | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sinkhorn + soft-argmax as 2 + 2 (ot_iter - 1) + 1 sync-free kernels on the fp16 correlation (s2m2_kernels.cu):
    same fp32 math as the chunked path, no [rows, w+1, w+1] fp32 tensors (~6 passes over 4x the data)."""
    dev = cv.device
    marg = torch.cat([torch.ones([1]), torch.full([1], float(w))]) / (2 * w)  # fp32, as the torch path
    lm_a, lm_d = (float(x) for x in marg.log())
    pos = 1 if self.use_positivity else 0
    u = torch.empty((h, w + 1), device=dev)
    v = torch.empty((h, w + 1), device=dev)
    k = kern()
    col = ((w + 1 + 31) // 32, h, 1), (32, 8, 1)
    nrow = h * (w + 1)
    row = ((nrow * 32 + 255) // 256, 1, 1), (256, 1, 1)
    k.launch("ot_col_lse", *col, cv, 0, v, w, pos, lm_a, lm_d)
    k.launch("ot_row_lse", *row, cv, v, u, h, w, pos, lm_a, lm_d)
    for _ in range(self.ot_iter - 1):
        k.launch("ot_col_lse", *col, cv, u, v, w, pos, lm_a, lm_d)
        k.launch("ot_row_lse", *row, cv, v, u, h, w, pos, lm_a, lm_d)
    disp, conf, occ = outs if outs is not None else (torch.empty((h, w), device=dev) for _ in range(3))
    k.launch(
        "ot_final",
        *((((h * w) * 32 + 255) // 256, 1, 1), (256, 1, 1)),
        cv,
        u,
        v,
        h,
        w,
        pos,
        float(math.log(2 * w)),
        disp,
        conf,
        occ,
    )
    return disp[None, None], conf[None, None], occ[None, None], cv


class OtfCostVolume:
    """FastCostVolume lookups (radius 4) without the [h, w, w] volume (cv_lookup_otf kernel): correlations recomputed
    from the raw features x [2, h, w, C] fp16 with LayerNorm statistics ms [2, h, w, 2] (mean, rstd) and affine g, b.
    Same positions / fp16 correlation values / interpolation as FastCostVolume."""

    def __init__(self, x: torch.Tensor, ms: torch.Tensor, g: torch.Tensor, b: torch.Tensor) -> None:
        self.x, self.ms, self.g, self.b = x, ms, g, b
        self.h, self.w, self.C = x.shape[1:]
        W1, W2 = self.w, self.w // 2
        self.s1, self.s2 = W1 / (W1 - 1), W2 / (W2 - 1)

    def __call__(self, disp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = self.h, self.w
        d = disp.reshape(h * w).contiguous()
        o1 = torch.empty((h * w, 9), device=d.device, dtype=torch.half)
        o2 = torch.empty((h * w, 9), device=d.device, dtype=torch.half)
        k = kern()
        nb = min((h * w + 7) // 8, 65535 * 4)
        k.launch(
            "cv_lookup_otf",
            *((nb, 1, 1), (256, 1, 1)),
            self.x,
            self.ms,
            self.g,
            self.b,
            d,
            o1,
            o2,
            h,
            w,
            self.C,
            self.s1,
            0.5 * self.s2,
            self.s2,
        )

        def f(c: torch.Tensor) -> torch.Tensor:
            return c.view(1, h, w, 9).permute(0, 3, 1, 2)

        return f(o1), f(o2)


class FastCostVolume:
    """local correlation lookup (radius r) at full and half disparity resolution: 1D linear interpolation along the
    right-image axis with zero padding, fp32 coordinates. Sample position x * W / (W - 1) - 0.5 (W = cost-volume width
    of the level) == the lookup of the released weights (upstream 92319f1: x / (W - 1) normalisation sampled with
    align_corners=False); upstream 8f3bd78 samples at exactly x (+0.5 px, costs S Midd-H EPE +0.13)."""

    def __init__(self, cv: torch.Tensor, radius: int) -> None:
        h, w, w2 = cv.shape
        self.h, self.w = h, w
        self.cv = cv.reshape(h * w, w2)
        # level 2 (avg_pool1d(2) of cv) is not stored: its samples are read as pair means of cv (saves h*w*w/2 fp16,
        # 1/3 of the cost-volume memory; the pair mean is taken in fp32 instead of upstream's fp16 avg_pool)
        self.W2 = w2 // 2
        dx = torch.arange(-radius, radius + 1, device=cv.device, dtype=torch.float32)[None]
        base = torch.arange(w, device=cv.device, dtype=torch.float32).repeat(h)[:, None]
        W1, W2 = w2, w2 // 2
        self.s1, self.s2 = W1 / (W1 - 1), W2 / (W2 - 1)
        # level 1: (base - d + dx) * s1 - 0.5; level 2: (base / 2 - d / 2 + dx) * s2 - 0.5
        self.b1 = base * self.s1 - 0.5
        self.dx1 = dx * self.s1
        self.b2 = base * (0.5 * self.s2) - 0.5
        self.dx2 = dx * self.s2

    @staticmethod
    def _lerp(cv: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        W = cv.shape[1]
        x0 = x.floor()
        t = x - x0
        i0 = x0.long()
        v0 = torch.gather(cv, 1, i0.clamp(0, W - 1)).float().masked_fill_((i0 < 0) | (i0 > W - 1), 0)
        i1 = i0 + 1
        v1 = torch.gather(cv, 1, i1.clamp(0, W - 1)).float().masked_fill_((i1 < 0) | (i1 > W - 1), 0)
        return v1.sub_(v0).mul_(t).add_(v0)

    @staticmethod
    def _lerp_pooled(cv: torch.Tensor, x: torch.Tensor, W2: int) -> torch.Tensor:
        """_lerp on avg_pool1d(cv, 2) (width W2) without materializing it: level-2 sample i = mean(cv[2i], cv[2i+1])."""
        x0 = x.floor()
        t = x - x0
        i0 = x0.long()

        def g(i: int) -> torch.Tensor:
            ok = (i >= 0) & (i <= W2 - 1)
            j = 2 * i.clamp(0, W2 - 1)
            return (
                (torch.gather(cv, 1, j).float() + torch.gather(cv, 1, j + 1).float())
                .mul_(0.5)
                .masked_fill_(ok.logical_not(), 0)
            )

        v0 = g(i0)
        return g(i0 + 1).sub_(v0).mul_(t).add_(v0)

    def __call__(self, disp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = self.h, self.w
        d = disp.reshape(h * w, 1)
        c1 = self._lerp(self.cv, (self.b1 - d * self.s1) + self.dx1)
        c2 = self._lerp_pooled(self.cv, (self.b2 - d * (0.5 * self.s2)) + self.dx2, self.W2)
        k = c1.shape[1]

        def f(c: torch.Tensor) -> torch.Tensor:
            return c.half().view(1, h, w, k).permute(0, 3, 1, 2)

        return f(c1), f(c2)


# ------------------------------------------------------------------------------------------------ refiners
def _gru_forward(self: nn.Module, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """ConvGRU on `gru_conv`: the z|r conv writes z and r*h (into the [r*h | x] buffer B), the q conv writes
    h + z (tanh(q) - h) back into the [h | x] buffer A (and, after the second stage, into a dense hidden buffer for the
    update heads). No cat, no gate passes. The buffers persist across the refinement iterations (self._bufs, dropped by
    forward_fast): h stays in A, only x is copied per call."""
    m, C = cast("Any", self), h.shape[1]
    bufs = getattr(self, "_bufs", None)
    if bufs is None or bufs[1].shape != h.shape:
        A = torch.empty((h.shape[0], 2 * C, *h.shape[2:]), device=h.device, dtype=h.dtype, memory_format=CL)
        bufs = m._bufs = (A, torch.empty_like(h, memory_format=CL))
    A, Hd = bufs  # persistent; B and Z are per call (not held during the next refine_unet)
    B, Z = torch.empty_like(A), torch.empty_like(Hd)
    state = A[:, :C]
    if h.data_ptr() != Hd.data_ptr():  # not our own output of the previous iteration (whose h is already in A)
        state.copy_(h)
    A[:, C:] = x
    B[:, C:] = x
    lib = _GRU[0]
    for zr, q, outs in ((m.convzr1, m.convq1, (state,)), (m.convzr2, m.convq2, (state, Hd))):
        lib.gates(A, zr.weight, state, Z, B[:, :C], bias=zr._b32, padding=zr.padding)
        lib.state(B, q.weight, state, Z, outs, bias=q._b32, padding=q.padding)
    return Hd


def _gru_strips(gru: nn.Module, h: int, x: torch.Tensor) -> torch.Tensor:
    """ConvGRU in row strips (halo 4: vertical 5x1 z|r conv, then q conv on r*h) -> new hidden; only one strip of the
    GRU buffers alive (low-memory mode). Exact: zero padding at a strip edge only reaches the dropped halo rows."""
    _, C, _, W = h.shape
    rows = max(32, GRU_STRIP_BYTES // (2 * C * W * h.element_size()))
    out = row_strips(lambda *t: gru(*map(_cl, t)), [h, x], rows, 4)
    gru._bufs = None
    return out


def _global_refiner_forward(
    self: nn.Module, ctx: Sequence[Any], disp: torch.Tensor, conf: torch.Tensor
) -> torch.Tensor:
    mask = (conf > 0.2).float()
    conf_logit = (mask * conf).logit(eps=1e-1)
    inp = torch.cat([(disp / 1e2 * mask).half(), conf_logit.half(), ctx], dim=1)
    feat = run_seq(self.init_feat, _cl(inp))
    refine = self.refine_unet(feat)[0]
    upd = self.out_feat(refine).float() * 1e2
    return mask * disp + (1 - mask) * upd


def _local_refiner_forward(
    self: nn.Module,
    hidden: torch.Tensor,
    ctx: Sequence[Any],
    disp: torch.Tensor,
    conf: torch.Tensor,
    occ: torch.Tensor,
    cv_fn: Callable[..., torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    conf_logit = conf.logit(eps=1e-2)
    occ_logit = occ.logit(eps=1e-2)
    c1, c2 = cv_fn(disp)
    cf1 = run_seq(self.corr_feat1, c1 / 16)
    cf2 = run_seq(self.corr_feat2, c2 / 16)
    df = run_seq(self.disp_feat, _cl((disp / 1e2).half()))
    co = run_seq(self.conf_occ_feat, _cl(torch.cat([conf_logit, occ_logit], dim=1).half()))
    if self._lowmem:  # cat + conv in row strips: no full-size concat buffer
        k = max(m.kernel_size[0] for m in self.disp_corr_ctx_cat if isinstance(m, nn.Conv2d))
        x = strips(
            lambda *t: run_seq(self.disp_corr_ctx_cat, torch.cat([_cl(u) for u in t], dim=1)),
            [df, cf1, cf2, ctx, co],
            k // 2,
        )
    else:
        x = run_seq(self.disp_corr_ctx_cat, torch.cat([df, cf1, cf2, ctx, co], dim=1))
    del df, cf1, cf2, co
    refine = self.refine_unet(x)[0]
    del x
    if self._lowmem:
        hidden = _gru_strips(self.gru, hidden, refine)
    else:
        hidden = self.gru(hidden, refine)
    du = run_seq(self.disp_update, hidden).float()
    cu = run_seq(self.conf_occ_update, hidden).float()
    conf = torch.sigmoid(cu[:, 0:1] + conf_logit)
    occ = torch.sigmoid(cu[:, 1:2] + occ_logit)
    return hidden, disp + du, conf, occ


# ------------------------------------------------------------------------------------------------ upsampling
def _convex_kernel(X: torch.Tensor, mask: torch.Tensor, f: torch.Tensor) -> torch.Tensor | None:
    b, c, h, w = X.shape
    if not (
        b == 1
        and X.dtype == torch.float32
        and X.is_contiguous()
        and mask.dtype == torch.half
        and mask.shape[1] == 9
        and mask.is_contiguous(memory_format=CL)
        and tuple(mask.shape[2:]) == (f * h, f * w)
    ):
        return None
    out = torch.empty((1, c, f * h, f * w), device=X.device)
    k = kern()
    k.launch("convex_up", *linear(f * h * f * w), X, mask, out, c, h, w, f)
    return out


def _upsample4x_multi(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """convex 4x upsampling of X [1,c,h,w] fp32 with 9-neighbour weights mask [1,9,4h,4w] (softmax), no 9x unfold."""
    y = _convex_kernel(X, mask, 4)
    if y is not None:
        return y
    b, c, h, w = X.shape
    wts = mask.float().softmax(dim=1)
    Xp = F.pad(X, (1, 1, 1, 1), mode="replicate")
    out = torch.zeros((b, c, h, 4, w, 4), device=X.device)
    for k in range(9):
        i, j = divmod(k, 3)
        out.addcmul_(
            Xp[:, :, i : i + h, j : j + w][:, :, :, None, :, None],
            wts[:, k : k + 1].reshape(b, 1, h, 4, w, 4),
        )
    return out.view(b, c, 4 * h, 4 * w)


def _filter1x_multi(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    y = _convex_kernel(X, mask, 1)
    if y is not None:
        return y
    b, c, H, W = X.shape
    wts = mask.float().softmax(dim=1)
    Xp = F.pad(X, (1, 1, 1, 1), mode="replicate")
    out = torch.zeros_like(X)
    for k in range(9):
        i, j = divmod(k, 3)
        out.addcmul_(Xp[:, :, i : i + H, j : j + W], wts[:, k : k + 1])
    return out


def _filter2x_multi(X: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """upstream upsample1x with output_upsample: 3x3 (replicate) neighbours of X [1,c,H,W] taken nearest-x2, weights =
    softmax over the 9 channels of bilinear-x2 (align_corners=False) mask [1,9,H,W] -> [1,c,2H,2W] fp32."""
    b, c, H, W = X.shape
    wts = F.interpolate(mask.float(), scale_factor=2, mode="bilinear", align_corners=False).softmax(dim=1)
    Xp = F.pad(X, (1, 1, 1, 1), mode="replicate")
    out = torch.zeros((b, c, H, 2, W, 2), device=X.device)
    for k in range(9):
        i, j = divmod(k, 3)
        out.addcmul_(
            Xp[:, :, i : i + H, j : j + W][:, :, :, None, :, None],
            wts[:, k : k + 1].reshape(b, 1, H, 2, W, 2),
        )
    return out.view(b, c, 2 * H, 2 * W)


def _upmask4_forward(self: nn.Module, fx: torch.Tensor, fy: torch.Tensor, fy_done: bool = False) -> torch.Tensor:
    """fy_done: fy is conv_y(feature) already (computed early so the 1/2-res feature need not be kept)."""
    return run_seq(self.conv_concat, torch.cat([self.conv_x(fx), fy if fy_done else self.conv_y(fy)], dim=1))


def _upmask1_forward(
    self: nn.Module, disp: torch.Tensor, rgb: torch.Tensor, ctx: Sequence[Any], ctx_done: bool = False
) -> torch.Tensor:
    cat = torch.cat(
        [
            run_seq(self.conv_disp, disp),
            run_seq(self.conv_rgb, rgb),
            ctx if ctx_done else self.conv_ctx(ctx),
        ],
        dim=1,
    )
    return run_seq(self.conv_concat, cat)


# ------------------------------------------------------------------------------------------------ model
def forward_fast(
    self: nn.Module, img0: torch.Tensor, img1: torch.Tensor, full_outputs: bool = True
) -> tuple[torch.Tensor, ...]:
    """Padded [1,3,H,W] RGB inputs, values 0..255; return fp32 (disp, occ, conf).
    With full_outputs=False, only disparity is computed and the other outputs are None.
    """
    if (
        img0.shape[0] != 1
        or img1.shape != img0.shape
        or img0.shape[1] != 3
        or img0.shape[-2] % 32
        or img0.shape[-1] % 32
    ):
        raise ValueError(
            f"forward_fast: expects two [1, 3, H, W] images with H, W divisible by 32 (image_pad(x, 32)); "
            f"got {tuple(img0.shape)} / {tuple(img1.shape)} (batch > 1: call once per pair)"
        )
    C = self.feature_channels
    lowmem = C * (img0.shape[-2] // 4) * (img0.shape[-1] // 4) * 2 > LOWMEM_BYTES
    self.refiner._lowmem = lowmem  # per model, not a module global: two S2M2 models may run in one process
    n0 = _cl(((img0 / 255.0 - 0.5) * 2).half())
    n1 = _cl(((img1 / 255.0 - 0.5) * 2).half())
    f4_0, f2_0 = self.cnn_backbone(n0)
    # the 1/2-res left feature is only used by two convs of the upsampling heads (conv_y 3x3 -> 64 ch, conv_ctx 2x2/2 ->
    # 16 ch at full res): for C > 128 apply them now and drop the C-channel map (XL 12 MP: 2.4 GB held -> 0.8 GB). Exact.
    early = f2_0.shape[1] > 128
    if early:
        f2_0 = (
            _cl(self.upsample_mask_4x_refine.conv_y(f2_0)),
            _cl(self.upsample_mask_1x.conv_ctx(f2_0)),
        )
    if early and lowmem:  # low-memory: park the two upsampling-head maps in pinned host memory until the end
        f2_0 = tuple(
            torch.empty(t.permute(0, 2, 3, 1).shape, dtype=t.dtype, pin_memory=True).copy_(
                t.permute(0, 2, 3, 1), non_blocking=True
            )
            for t in f2_0
        )
    f4_1, _ = self.cnn_backbone(n1)
    del n1, _
    feature_4x = torch.cat([f4_0, f4_1], dim=0)
    del f4_0, f4_1
    py4, py8, py16, py32 = self.feat_pyramid(feature_4x)
    del feature_4x
    py0 = py4[0:1].clone(memory_format=CL)  # the transformer overwrites its inputs: keep image 0 for the feature fusion
    pl = [py4, py8, py16, py32]
    del py4, py8, py16, py32
    tr4 = self.transformer(pl)
    disp, conf, occ, cv = self.disp_init(tr4)
    tr0 = tr4[0:1]
    disp = self.global_refiner(tr0, disp, conf)
    if self.use_positivity:
        disp = disp.clamp(min=0)
    fus = self.feat_fusion_layer(tr0, py0)
    del tr4, tr0, py0
    ctx0 = run_seq(self.ctx_feat, fus)
    del fus
    hidden = torch.tanh(ctx0)
    w = ctx0.shape[-1]
    coords = torch.arange(w, device=disp.device, dtype=torch.float32).view(1, 1, 1, w)
    if isinstance(cv, OtfCostVolume):
        cv_fn = cv
    else:
        cv_fn = FastCostVolume(cv, radius=4)
    del cv
    for _ in range(self.refine_iter):
        hidden, disp, conf, occ = self.refiner(hidden, ctx0, disp, conf, occ, cv_fn)
        if self.use_positivity:
            disp = disp.clamp(min=0)
        occ = occ * (coords - disp >= 0)
    del cv_fn
    self.refiner.gru._bufs = None
    if early and f2_0[0].device.type == "cpu":
        f2_0 = tuple(t.to(n0.device, non_blocking=True).permute(0, 3, 1, 2) for t in f2_0)
    mask4 = self.upsample_mask_4x_refine(hidden, f2_0[0], True) if early else self.upsample_mask_4x_refine(hidden, f2_0)
    X = torch.cat([disp * 4, occ, conf], 1) if full_outputs else disp * 4
    up = _upsample4x_multi(X, mask4)
    del mask4
    fw = (
        self.upsample_mask_1x(_cl(up[:, 0:1].half()), n0, f2_0[1], True)
        if early
        else self.upsample_mask_1x(_cl(up[:, 0:1].half()), n0, f2_0)
    )
    del f2_0
    if self.output_upsample:  # upstream upsample1x(output_upsample=True): 2x output, disparity in output pixels
        up = _filter2x_multi(up, fw)
        up[:, 0:1] *= 2
    else:
        up = _filter1x_multi(up, fw)
    if full_outputs:
        return up[:, 0:1], up[:, 1:2], up[:, 2:3]
    return up, None, None


def _tconv_as_conv(t: torch.Tensor) -> torch.Tensor:
    """stride-1 ConvTranspose2d == Conv2d with the flipped, transposed kernel and padding k - 1 - p (exact)."""
    ci, co, kh, kw = t.weight.shape
    c = nn.Conv2d(
        ci,
        co,
        (kh, kw),
        padding=(kh - 1 - t.padding[0], kw - 1 - t.padding[1]),
        bias=t.bias is not None,
    ).to(t.weight)
    c.weight.data = t.weight.data.flip(2, 3).transpose(0, 1).contiguous()
    if t.bias is not None:
        c.bias.data = t.bias.data.clone()  # bias=True above
    return c


def _replace_tconvs(model: nn.Module) -> None:
    for parent in list(model.modules()):
        for name, t in list(parent.named_children()):
            if not is_base(t, nn.ConvTranspose2d) or t.groups != 1 or any(d != 1 for d in t.dilation):
                continue
            if max(t.stride) > 1 and cudnn_hacc.fuse_deconv(t):
                override(t, cudnn_hacc.module_deconv)
            elif all(s == 1 for s in t.stride) and all(
                p <= k - 1 for p, k in zip(cast("tuple[int, ...]", t.padding), t.kernel_size, strict=True)
            ):
                setattr(parent, name, _tconv_as_conv(t))


def _pool2x_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    N, C, H, W = x.shape
    if not (x.dtype == torch.half and C % 8 == 0 and x.is_contiguous(memory_format=CL) and H >= 2 and W >= 2):
        return _cl(F.avg_pool2d(x, 2))
    y = torch.empty((N, C, H // 2, W // 2), device=x.device, dtype=x.dtype, memory_format=CL)
    k = kern()
    k.launch("pool2x_nhwc8", *linear(N * (H // 2) * (W // 2) * (C // 8)), x, y, N, H, W, C)
    return y


def _bind(m: nn.Module, fn: Callable[..., torch.Tensor]) -> None:
    override(m, fn)


def prepare_kernels(model: nn.Module, *, share_qkv_weights: bool = False) -> None:
    """In place: fp16 + channels_last weights, fused projections, fast forwards."""
    model.half().to(memory_format=CL)
    for m in model.modules():
        if isinstance(m, nn.Linear):
            cast("Any", m)._b32 = None if m.bias is None else m.bias.float().contiguous()
        if isinstance(m, (SelfAttn, CrossAttn)):
            with torch.no_grad() if share_qkv_weights else nullcontext():
                m._wqkv = torch.cat([m.q.weight, m.k.weight, m.v.weight], 0).contiguous()
                # attn @ (v + b_v) = attn @ v + b_v -> proj(o + b_v) = proj(o) + W_proj b_v
                m._pbias = (m.proj.weight.float() @ m.v.bias.float()).contiguous()
            if share_qkv_weights:
                # The original projections and packed kernel weights can share the same storage.
                for projection, weight in zip((m.q, m.k, m.v), m._wqkv.chunk(3, dim=0), strict=True):
                    projection.weight.data = weight
        elif isinstance(m, ConvGRU):
            for s in ("1", "2"):
                cz, cr = getattr(m, "convz" + s), getattr(m, "convr" + s)
                c = nn.Conv2d(cz.in_channels, 2 * cz.out_channels, cz.kernel_size, padding=cz.padding).to(cz.weight)
                c.weight.data = _cl(torch.cat([cz.weight.data, cr.weight.data], 0))
                c.bias.data = torch.cat([cz.bias.data, cr.bias.data], 0)  # bias=True conv, never None
                setattr(m, "convzr" + s, c)
            _bind(m, _gru_forward)
        elif isinstance(m, FeatureFusion):
            _bind(m, _ff_forward)
        elif isinstance(m, ConvBlock2D):
            _bind(m, _convblock_forward)
        elif isinstance(m, BasicAttnBlock):
            _bind(m, _basic_attn_forward)
        elif isinstance(m, GlobalAttnBlock):
            _bind(m, _global_attn_forward)
        elif isinstance(m, Unet):
            _bind(m, _unet_forward)
        elif isinstance(m, MRT):
            _bind(m, _mrt_forward)
        elif isinstance(m, StackedMRT):
            _bind(m, _stacked_forward)
        elif isinstance(m, CNNEncoder):
            _bind(m, _encoder_forward)
        elif isinstance(m, DispInit):
            _bind(m, _dispinit_forward)
        elif isinstance(m, GlobalRefiner):
            _bind(m, _global_refiner_forward)
        elif isinstance(m, LocalRefiner):
            _bind(m, _local_refiner_forward)
        elif isinstance(m, UpsampleMask4x):
            _bind(m, _upmask4_forward)
        elif isinstance(m, UpsampleMask1x):
            _bind(m, _upmask1_forward)
        elif (
            is_base(m, nn.AvgPool2d)
            and m.kernel_size in (2, (2, 2))
            and m.stride in (2, (2, 2), None)
            and m.padding in (0, (0, 0))
            and not m.ceil_mode
        ):
            _bind(m, _pool2x_forward)
    for m in list(model.modules()):
        if isinstance(m, ConvGRU):
            for s in ("1", "2"):
                delattr(m, "convz" + s)
                delattr(m, "convr" + s)
    override(model, forward_fast, "forward_fast")
    _replace_tconvs(model)
    for m in model.modules():
        if is_base(m, nn.Conv2d):
            m.weight.data = _cl(m.weight.data)
            cast("Any", m)._b32 = None if m.bias is None else m.bias.float().contiguous()  # the GRU's
            override(m, _conv_forward)
    device = next(model.parameters()).device
    cudnn_hacc.load(device)
    _K[0], _GRU[0] = s2m2_kernels.load(device), gru_conv.load(device)
