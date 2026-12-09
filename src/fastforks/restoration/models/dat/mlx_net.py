"""DAT on Apple MLX, hand-written (`fastforks.shared.swin_sr.mlx_net`'s shell and attention): NHWC maps, the run dtype.

The network of `model.Portable`. Blocks alternate between

- spatial (`Adaptive_Spatial_Attention`): q / k / v zero-padded after the projection to a multiple of the long window
  side, two branches on the channel halves with transposed rectangle windows (8 x 32 and 32 x 8), shifted in every
  fourth block as upstream's `rg_idx` / `b_idx` rule says, the dynamic position biases made at load (the MLP's input
  is a constant), the masks once per size; the projection's rows are reordered at load so each branch's q, k and v
  are one contiguous slice;
- channel (`Adaptive_Channel_Attention`): the per-head `d x d` attention over all tokens as one `C x C` product with
  the off-head entries masked out of the softmax (a block-diagonal attention matrix, applied as one product), q and k
  L2-normalised over the tokens in float32 first;

each with its depthwise-conv branch and the adaptive interaction (the eval BatchNorms folded into the convs before
them), then the spatial-gate feed-forward (`fc1` as two products, one per gate half). float16 divides the last group's
final conv and its skip by `model._LAST_SCALE` as Portable does, the final norm's epsilon by its square.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import fixed_mean, mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_skeleton
from fastforks.shared.swin_sr import mlx_net as swin

if TYPE_CHECKING:
    from collections.abc import Callable

LAYOUT = "dat-v1"
SOURCES = (Path(__file__), Path(swin.__file__))

_LAST_SCALE = 64.0  # as `model._LAST_SCALE` (float16 only)


def _fold(conv: Any, bn: Any) -> tuple[Any, Any]:
    """The weight and bias of the conv with its eval BatchNorm folded in (a thawed skeleton: their shapes)."""
    if isinstance(conv, mlx_skeleton.Node):
        fused = mlx_skeleton.fuse_conv_bn(conv, bn)
        return fused.weight, fused.bias
    k = bn.weight / (bn.running_var + bn.eps).sqrt()
    return conv.weight * k.reshape(-1, 1, 1, 1), (conv.bias - bn.running_mean) * k + bn.bias


def _dw(w: Any, b: Any, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """A depthwise 3 x 3 conv `[C, 1, 3, 3]` as `[3, 3, C]` taps (`ops.depthwise`) and bias."""
    return swin.arr(w[:, 0].permute(1, 2, 0), dtype), swin.arr(b, dtype)


def _fc(w: Any, b: Any, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """A 1 x 1 conv `[out, in, 1, 1]` as `[in, out]` weights and bias."""
    return swin.arr(w[:, :, 0, 0].t(), dtype), swin.arr(b, dtype)


def _interaction(m: Any, dtype: mx.Dtype) -> dict[str, mx.array]:
    """The arrays of an attention's conv branch and its channel / spatial interactions (BatchNorms folded)."""
    dw, ci, si = m.dwconv, m.channel_interaction, m.spatial_interaction
    p = {}
    p["dw_w"], p["dw_b"] = _dw(*_fold(dw[0], dw[1]), dtype)
    p["c1_w"], p["c1_b"] = _fc(*_fold(ci[1], ci[2]), dtype)
    p["c2_w"], p["c2_b"] = _fc(ci[4].weight, ci[4].bias, dtype)
    p["s1_w"], p["s1_b"] = _fc(*_fold(si[0], si[1]), dtype)
    p["s2_w"], p["s2_b"] = _fc(si[3].weight, si[3].bias, dtype)
    p["proj_w"], p["proj_b"] = swin.linear(m.proj, dtype)
    return p


def _depthwise(x: mx.array, w: mx.array, b: mx.array) -> mx.array:
    """A depthwise 3 x 3 conv, padding 1, on the graph arm's Metal kernel (`mx.conv2d(groups=C)`: far slower at 180)."""
    return ops.depthwise(x, w, b, swin.ONE, swin.ONE, swin.ONE)


def _channel_map(x: mx.array, p: dict[str, mx.array]) -> mx.array:
    """`channel_interaction`: `[B, H, W, C]` -> `[B, 1, 1, C]` (before the sigmoid)."""
    a = fixed_mean(x.astype(mx.float32), (1, 2)).astype(x.dtype)
    return swin.dense(swin.gelu(swin.dense(a, p["c1_w"], p["c1_b"])), p["c2_w"], p["c2_b"])


def _spatial_map(x: mx.array, p: dict[str, mx.array]) -> mx.array:
    """`spatial_interaction`: `[B, H, W, C]` -> `[B, H, W, 1]` (before the sigmoid)."""
    return swin.dense(swin.gelu(swin.dense(x, p["s1_w"], p["s1_b"])), p["s2_w"], p["s2_b"])


def _spatial_windows(
    qkv: mx.array, *, i: int, scale: float, split: tuple[int, int], shift: tuple[int, int] | None
) -> tuple[mx.array, mx.array, mx.array]:
    """Branch `i`'s q (scaled), k and v of the projection `qkv`, in the windows of its shape (padded, shifted)."""
    h, w, half = qkv.shape[1], qkv.shape[2], qkv.shape[3] // 6
    s = max(split)
    pad_b, pad_r = -h % s, -w % s
    if pad_b or pad_r:
        qkv = mx.pad(qkv, ((0, 0), (0, pad_b), (0, pad_r), (0, 0)))
    window = split if i == 0 else split[::-1]
    sh = (0, 0) if shift is None else (shift if i == 0 else shift[::-1])
    t = swin.windows(qkv[..., 3 * half * i : 3 * half * (i + 1)], window, sh)
    return t[..., :half] * scale, t[..., half : 2 * half], t[..., 2 * half :]


def _spatial_unwindows(
    o: mx.array, qkv: mx.array, *, i: int, split: tuple[int, int], shift: tuple[int, int] | None
) -> mx.array:
    """Branch `i`'s attention output `o` (windows) back on the map of `qkv` (cut to its size)."""
    b, h, w, _ = qkv.shape
    s = max(split)
    pad_b, pad_r = -h % s, -w % s
    window = split if i == 0 else split[::-1]
    sh = (0, 0) if shift is None else (shift if i == 0 else shift[::-1])
    o = swin.unwindows(o, (b, h + pad_b, w + pad_r), window, sh)
    return o[:, :h, :w] if pad_b or pad_r else o


def _spatial_mix(qkv: mx.array, att: mx.array, p: dict[str, Any]) -> mx.array:
    """The branches' output `att` `[B, H, W, C]` with the depthwise-conv branch of `qkv`'s values, projected."""
    half = qkv.shape[-1] // 6
    v = mx.concatenate([qkv[..., 2 * half : 3 * half], qkv[..., 5 * half :]], axis=-1)
    conv = swin.gelu(_depthwise(v, p["dw_w"], p["dw_b"]))
    y = att * mx.sigmoid(_channel_map(conv, p)) + mx.sigmoid(_spatial_map(att, p)) * conv
    return swin.dense(y, p["proj_w"], p["proj_b"])


def _normalized(x: mx.array) -> mx.array:
    """`F.normalize(x, dim=tokens)` of `[B, N, C]` (the norms in float32), in `x`'s dtype."""
    y = x.astype(mx.float32)
    n = mx.sqrt(mx.sum(y * y, axis=1, keepdims=True))
    return (y / mx.maximum(n, 1e-12)).astype(x.dtype)


def _channel_qk(qkv: mx.array, *, which: int) -> mx.array:
    """The token-normalised q (`which` 0) or k (1) of the projection `qkv` `[B, H, W, 3C]`: `[B, N, C]`."""
    b, h, w, c3 = qkv.shape
    c = c3 // 3
    return _normalized(qkv.reshape(b, h * w, c3)[..., which * c : (which + 1) * c])


def _channel_attn(q: mx.array, k: mx.array, p: dict[str, Any]) -> mx.array:
    """The channel attention's `[B, C, C]` matrix of the normalised `q` and `k` `[B, N, C]`.

    The per-head scores `q_h^T k_h` (`d x d`, summed over the tokens) are the diagonal blocks of the `C x C` product
    `q^T k`; `p["block"]` (0 within a head, -inf across) leaves only them in the softmax, so the attention is one
    block-diagonal `C x C` matrix and `attn @ v` one product on the tokens.
    """
    s = (q.swapaxes(1, 2) @ k).astype(mx.float32) * p["temperature"] + p["block"]
    return mx.softmax(s, axis=-1, precise=True).astype(q.dtype)


def _channel_branches(qkv: mx.array, a: mx.array, p: dict[str, Any]) -> tuple[mx.array, mx.array]:
    """The attention output `att` and the depthwise-conv branch `conv` of the projection `qkv`, its matrix `a`."""
    b, h, w, c3 = qkv.shape
    c = c3 // 3
    v = qkv.reshape(b, h * w, c3)[..., 2 * c :]
    att = (v @ a.swapaxes(1, 2)).reshape(b, h, w, c)
    return att, swin.gelu(_depthwise(v.reshape(b, h, w, c), p["dw_w"], p["dw_b"]))


def _channel_out(att: mx.array, conv: mx.array, p: dict[str, Any]) -> mx.array:
    """The adaptive interaction of the two branches, projected."""
    y = att * mx.sigmoid(_spatial_map(conv, p)) + conv * mx.sigmoid(_channel_map(att, p))
    return swin.dense(y, p["proj_w"], p["proj_b"])


def _ffn(x: mx.array, p: dict[str, mx.array], eps: float) -> mx.array:
    """`SGFN.forward`: `fc1` as two products (one per gate half), the gate's norm and depthwise conv, `fc2`."""
    x1 = swin.gelu(swin.dense(x, p["f1a_w"], p["f1a_b"]))
    x2 = swin.gelu(swin.dense(x, p["f1b_w"], p["f1b_b"]))
    x2 = _depthwise(swin.ln(x2, p["g_n_w"], p["g_n_b"], eps), p["g_w"], p["g_b"])
    return swin.dense(x1 * x2, p["f2_w"], p["f2_b"])


@functools.lru_cache(maxsize=32)
def _block(
    heads: int,
    scale: float,
    split: tuple[int, int] | None,
    shift: tuple[int, int] | None,
    eps: tuple[float, float, float],
) -> Callable[..., mx.array]:
    """One `DATB` as `(x [B, H, W, C], arrays, *masks) -> x` (`split` None: a channel block, one step).

    A spatial block is four steps: the projection, one per window shape (the windows' copies of the projection and the
    score chunks are alive in a branch's step only), and the rest (the depthwise-conv branch, the interaction, the
    projection, the feed-forward): as one step they were held at once (DAT-light float16 at 1024 x 1536 peak 4213 ->
    3856 MiB, the output unchanged).
    """

    def ffn(x: mx.array, p: dict[str, Any]) -> mx.array:
        return x + _ffn(swin.ln(x, p["n2_w"], p["n2_b"], eps[1]), p, eps[2])

    ffn_ = swin.stepped(ffn)
    if split is None:
        qkv_ = swin.stepped(lambda x, p: swin.dense(swin.ln(x, p["n1_w"], p["n1_b"], eps[0]), p["qkv_w"], p["qkv_b"]))
        attn_, branches_ = swin.stepped(_channel_attn), swin.stepped(_channel_branches)
        q_, k_ = (swin.stepped(functools.partial(_channel_qk, which=i)) for i in range(2))
        out_ = swin.stepped(lambda x, att, conv, p: x + _channel_out(att, conv, p))

        def channel(x: mx.array, p: dict[str, Any], *masks: mx.array) -> mx.array:  # noqa: ARG001 - the spatial blocks' masks
            qkv = qkv_(x, p)
            att, conv = branches_(qkv, attn_(q_(qkv), k_(qkv), p), p)
            return ffn_(out_(x, att, conv, p), p)

        return channel

    def project(x: mx.array, p: dict[str, Any]) -> mx.array:
        return swin.dense(swin.ln(x, p["n1_w"], p["n1_b"], eps[0]), p["qkv_w"], p["qkv_b"])

    def branch(i: int) -> Callable[..., mx.array]:
        windows_ = swin.stepped(functools.partial(_spatial_windows, i=i, scale=scale, split=split, shift=shift))
        unwindows_ = swin.stepped(functools.partial(_spatial_unwindows, i=i, split=split, shift=shift))
        window = split if i == 0 else split[::-1]

        def f(qkv: mx.array, p: dict[str, Any], *mask: mx.array) -> mx.array:
            q, k, v = windows_(qkv)
            wp = qkv.shape[2] + -qkv.shape[2] % max(split)
            o = swin.attend(q, k, v, p["bias"][i], (mask[0], mask[1]) if mask else None, heads=heads,
                            row=wp // window[1], step=True)  # fmt: skip
            return unwindows_(o, qkv)

        return f

    def rest(x: mx.array, qkv: mx.array, a0: mx.array, a1: mx.array, p: dict[str, Any]) -> mx.array:
        return x + _spatial_mix(qkv, mx.concatenate([a0, a1], axis=-1), p)

    project_, branches, rest_ = swin.stepped(project), (branch(0), branch(1)), swin.stepped(rest)

    def f(x: mx.array, p: dict[str, Any], *masks: mx.array) -> mx.array:
        qkv = project_(x, p)
        outs = [br(qkv, p, *(masks[i] if masks else ())) for i, br in enumerate(branches)]
        return ffn_(rest_(x, qkv, *outs, p), p)

    return f


def _shifted(rg: int, b: int) -> bool:
    """Upstream's rule for a shifted spatial block (block `b` of group `rg`)."""
    return (rg % 2 == 0 and b > 0 and (b - 2) % 4 == 0) or (rg % 2 != 0 and b % 4 == 0)


def _reordered_qkv(qkv: Any, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """The spatial attention's `qkv` rows as `[q0 k0 v0 q1 k1 v1]` (the halves of each), as `[in, out]` + bias."""
    c = qkv.in_features
    half = c // 2
    order = [j * c + i * half + r for i in range(2) for j in range(3) for r in range(half)]
    idx = np.array(order)
    return swin.arr(qkv.weight[idx].t(), dtype), swin.arr(qkv.bias[idx], dtype)


class Block:
    """A `DATB`: `[B, H, W, C]` -> the same (one step)."""

    def __init__(self, m: Any, dtype: mx.Dtype, *, rg: int, index: int) -> None:
        """The arrays of the block `m` in `dtype`; `rg` / `index`: its group and place (its window split and shift)."""
        a, f = m.attn, m.ffn
        half = f.fc2.in_features
        fc1 = f.fc1
        p: dict[str, Any] = {
            "n1_w": swin.arr(m.norm1.weight, dtype),
            "n1_b": swin.arr(m.norm1.bias, dtype),
            "n2_w": swin.arr(m.norm2.weight, dtype),
            "n2_b": swin.arr(m.norm2.bias, dtype),
            "f1a_w": swin.arr(fc1.weight[:half].t(), dtype),
            "f1a_b": swin.arr(fc1.bias[:half], dtype),
            "f1b_w": swin.arr(fc1.weight[half:].t(), dtype),
            "f1b_b": swin.arr(fc1.bias[half:], dtype),
            "g_n_w": swin.arr(f.sg.norm.weight, dtype),
            "g_n_b": swin.arr(f.sg.norm.bias, dtype),
            "f2_w": swin.linear(f.fc2, dtype)[0],
            "f2_b": swin.linear(f.fc2, dtype)[1],
            **_interaction(a, dtype),
        }
        p["g_w"], p["g_b"] = _dw(f.sg.conv.weight, f.sg.conv.bias, dtype)
        eps = (float(m.norm1.eps), float(m.norm2.eps), float(f.sg.norm.eps))
        self.dtype = dtype
        self.split: tuple[int, int] | None = None
        self.shift: tuple[int, int] | None = None
        if index % 2 == 0:  # DSTB
            p["qkv_w"], p["qkv_b"] = _reordered_qkv(a.qkv, dtype)
            p["bias"] = [_position_bias(s, dtype) for s in a.attns]
            self.split = (int(a.split_size[0]), int(a.split_size[1]))
            if _shifted(rg, index):
                self.shift = (int(a.shift_size[0]), int(a.shift_size[1]))
            s0 = a.attns[0]
            self.f = _block(int(s0.num_heads), float(s0.scale), self.split, self.shift, eps)
        else:  # DCTB
            c = a.qkv.in_features
            heads = int(a.num_heads)
            d = c // heads
            p["qkv_w"], p["qkv_b"] = swin.linear(a.qkv, dtype)
            p["temperature"] = swin.derived(
                (heads * d, 1),
                mx.float32,
                lambda: a.temperature.reshape(heads, 1).repeat_interleave(d, 0).detach().double().numpy(),
            )
            head = np.arange(c) // d
            p["block"] = mx.array(np.where(head[:, None] == head[None], 0.0, -np.inf).astype(np.float32))
            self.f = _block(heads, 1.0, None, None, eps)
        self.p = p

    def __call__(self, x: mx.array) -> mx.array:
        """The block's output."""
        if self.shift is None:
            return self.f(x, self.p)
        assert self.split is not None  # noqa: S101 - a shifted block is spatial
        s = max(self.split)
        hp, wp = x.shape[1] + -x.shape[1] % s, x.shape[2] + -x.shape[2] % s
        masks = (
            swin.border_mask((x.shape[0], hp, wp), self.split, self.shift, self.dtype),
            swin.border_mask((x.shape[0], hp, wp), self.split[::-1], self.shift[::-1], self.dtype),
        )
        return self.f(x, self.p, *masks)


def _position_bias(m: Any, dtype: mx.Dtype) -> mx.array:
    """`Spatial_Attention`'s dynamic relative position bias `[heads, N, N]` (computed once, `derived`)."""
    n = m.H_sp * m.W_sp

    def make() -> Any:
        import torch  # noqa: PLC0415 - only on a miss

        with torch.no_grad():
            bias = m.pos(m.rpe_biases)[m.relative_position_index.view(-1)]
        return bias.view(n, n, -1).permute(2, 0, 1).double().numpy()

    return swin.derived((int(m.num_heads), n, n), dtype, make)


def network(net: Any, dtype: str) -> swin.Network:
    """The MLX network of a DAT (float32 or meta skeleton) in `dtype`."""
    dt = getattr(mx, dtype)
    half = dt == mx.float16
    groups = []
    for i, layer in enumerate(net.layers):
        blocks = [Block(m, dt, rg=i, index=j) for j, m in enumerate(layer.blocks)]
        last = half and i == len(net.layers) - 1
        groups.append(swin.Group(blocks, [layer.conv], dt, scale=1 / _LAST_SCALE if last else 1.0))
    return swin.Network(net, groups, dt, norm_eps_scale=1 / _LAST_SCALE**2 if half else 1.0)
