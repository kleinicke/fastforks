"""CodeFormer on Apple MLX, hand-written (`fastforks.shared.mlx_conv`'s convs): NHWC, the run dtype.

The network of `model._forward` (`CodeFormer.forward(x, w=w, adain=True)[0]`): the VQGAN encoder (GroupNorm + swish
residual blocks, a single-head attention at 16 x 16), the 9-layer transformer over its 256 tokens, the code index as
the argmax of the logits (float32: layer norm, projection and argmax) read from the codebook, AdaIN of the codebook
face to the encoder output (float32 statistics), and the generator with the controllable feature fusion (`w > 0`:
a residual block on `cat(encoder tap, decoder)` and SFT scale and shift convs) after its 32 .. 256 px blocks.

GroupNorm of an NHWC map: per-channel mean and variance in one float32 pass (`graph_mlx.ops.channel_stats`), the
group statistics from them (the variance of a union: the mean of the channel variances plus the spread of the channel
means), then one fused `x * scale + shift` (and swish) in float32 per element.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_conv, mlx_skeleton
from fastforks.shared.swin_sr import mlx_net as swin

if TYPE_CHECKING:
    from .net import CodeFormer

LAYOUT = "codeformer-v2"
SOURCES = (Path(__file__), Path(mlx_conv.__file__), Path(swin.__file__))

_F32 = mx.float32


def lrelu(x: mx.array) -> mx.array:
    """`LeakyReLU(0.2)`."""
    return mx.maximum(x, x * 0.2)


class GroupNorm:
    """`nn.GroupNorm` of an NHWC map (float32 statistics and affine), the swish optionally fused."""

    def __init__(self, gn: Any, half: tuple[int, int] | None = None) -> None:
        """The arrays of `gn` (float32, or the meta skeleton on a cache hit).

        `half`: `(index, count)`, only that part of the channels (whole groups: one piece of a concatenation).
        """
        self.w, self.b = swin.arr(gn.weight, _F32), swin.arr(gn.bias, _F32)
        self.groups, self.eps = int(gn.num_groups), float(gn.eps)
        if half is not None:
            i, k = half
            c = self.w.shape[0] // k
            self.w, self.b, self.groups = self.w[i * c : (i + 1) * c], self.b[i * c : (i + 1) * c], self.groups // k

    def __call__(self, x: mx.array, *, swish: bool = False) -> mx.array:
        """The normalised map in `x`'s dtype."""
        from fastforks.kernels.graph_mlx import ops  # noqa: PLC0415 - Metal only

        n, h, w, c = x.shape
        g = self.groups
        stats = [ops.channel_stats(x[i].reshape(h * w, c)) for i in range(n)]
        mean_c = mx.stack([s[0] for s in stats]).reshape(n, g, c // g)
        var_c = mx.stack([s[1] for s in stats]).reshape(n, g, c // g)
        # the means as MLX computes them (sum times 1 / count), the factor an array: a scalar is written into the fused
        # kernel's source (one Metal library per channel width, each about 0.25 s of a first-ever call)
        inv = mx.full((n, g, 1), 1.0 / (c // g), _F32)
        mean = mean_c.sum(axis=-1, keepdims=True) * inv
        var = (var_c + mx.square(mean_c - mean)).sum(axis=-1, keepdims=True) * inv
        scale = (mx.rsqrt(var + self.eps) * self.w.reshape(1, g, c // g)).reshape(n, 1, 1, c)
        shift = (self.b.reshape(1, g, c // g) - mean * scale.reshape(n, g, c // g)).reshape(n, 1, 1, c)
        y = x.astype(_F32) * scale + shift
        if swish:
            y = y * mx.sigmoid(y)
        return y.astype(x.dtype)


class ResBlock:
    """`ResBlock`: norm, swish, 3 x 3 conv twice, plus the (1 x 1 convolved) input."""

    def __init__(self, b: Any, dtype: mx.Dtype) -> None:
        """The arrays of `b`."""
        self.n1, self.n2 = GroupNorm(b.norm1), GroupNorm(b.norm2)
        self.c1, self.c2 = mlx_conv.Conv(b.conv1, dtype), mlx_conv.Conv(b.conv2, dtype)
        self.out = mlx_conv.Conv(b.conv_out, dtype) if b.in_channels != b.out_channels else None

    def __call__(self, x: mx.array) -> mx.array:
        """The block on an NHWC map."""
        h = self.c1(self.n1(x, swish=True))
        h = self.c2(self.n2(h, swish=True))
        return h + (x if self.out is None else self.out(x))


class AttnBlock:
    """`AttnBlock`: single-head attention over the pixels (q, k, v one fused 1 x 1 projection)."""

    def __init__(self, b: Any, dtype: mx.Dtype) -> None:
        """The arrays of `b`."""
        c = int(b.in_channels)
        self.norm = GroupNorm(b.norm)
        convs = (b.q, b.k, b.v)
        self.qkv_w = swin.derived(
            (c, 3 * c), dtype, lambda: np.concatenate([m.weight.detach().double().numpy()[:, :, 0, 0] for m in convs]).T
        )
        self.qkv_b = swin.derived(
            (3 * c,), dtype, lambda: np.concatenate([m.bias.detach().double().numpy() for m in convs])
        )
        self.proj = mlx_conv.Conv(b.proj_out, dtype)
        self.c = c

    def __call__(self, x: mx.array) -> mx.array:
        """The block on an NHWC map."""
        n, h, w, c = x.shape
        qkv = swin.dense(self.norm(x).reshape(n, h * w, c), self.qkv_w, self.qkv_b)
        q, k, v = (qkv[..., i * c : (i + 1) * c][:, None] for i in range(3))
        out = attention(q, k, v, scale=c**-0.5)[:, 0].reshape(n, h, w, c)
        return x + self.proj(out)


class Down:
    """`Downsample`: zero-pad right and bottom by one, 3 x 3 conv with stride 2."""

    def __init__(self, b: Any, dtype: mx.Dtype) -> None:
        """The arrays of `b`."""
        self.conv = mlx_conv.Conv(b.conv, dtype)

    def __call__(self, x: mx.array) -> mx.array:
        """The map at half the size."""
        return self.conv(mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)]))


class Up:
    """`Upsample`: nearest 2x, 3 x 3 conv."""

    def __init__(self, b: Any, dtype: mx.Dtype) -> None:
        """The arrays of `b`."""
        self.conv = mlx_conv.Conv(b.conv, dtype)

    def __call__(self, x: mx.array) -> mx.array:
        """The map at twice the size."""
        n, h, w, c = x.shape
        x = mx.broadcast_to(x[:, :, None, :, None, :], (n, h, 2, w, 2, c)).reshape(n, 2 * h, 2 * w, c)
        return self.conv(x)


class Norm:
    """The trailing GroupNorm (no swish) of the encoder and the generator."""

    def __init__(self, b: Any, _dtype: mx.Dtype) -> None:
        """The arrays of `b`."""
        self.norm = GroupNorm(b)

    def __call__(self, x: mx.array) -> mx.array:
        """The normalised map."""
        return self.norm(x)


def _blocks(seq: Any, dtype: mx.Dtype) -> list[Any]:
    """The MLX layers of an encoder's / generator's `blocks`."""
    kinds = {
        "Conv2d": mlx_conv.Conv,
        "ResBlock": ResBlock,
        "AttnBlock": AttnBlock,
        "Downsample": Down,
        "Upsample": Up,
        "GroupNorm": Norm,
    }
    return [kinds[mlx_skeleton.class_name(b)](b, dtype) for b in seq]


class Fuse:
    """`Fuse_sft_block`: `dec + w * (dec * scale + shift)` of the residual block on `cat(enc, dec)`.

    The residual block runs on the two halves without building the concatenation: GroupNorm per half (the groups do not
    straddle the halves), the 3 x 3 and the 1 x 1 convolutions of the first layer as two convolutions each, the second
    one's output added into the epilogue (`add`).
    """

    def __init__(self, b: Any, dtype: mx.Dtype) -> None:
        """The arrays of `b`."""
        r = b.encode_enc
        half = int(r.in_channels) // 2
        lo, hi = slice(0, half), slice(half, 2 * half)
        self.n1 = (GroupNorm(r.norm1, (0, 2)), GroupNorm(r.norm1, (1, 2)))
        self.c1 = (mlx_conv.Conv(r.conv1, dtype, inp=lo), mlx_conv.Conv(r.conv1, dtype, inp=hi, bias=False))
        self.out = (mlx_conv.Conv(r.conv_out, dtype, inp=lo), mlx_conv.Conv(r.conv_out, dtype, inp=hi, bias=False))
        self.n2, self.c2 = GroupNorm(r.norm2), mlx_conv.Conv(r.conv2, dtype)
        self.scale = (mlx_conv.Conv(b.scale[0], dtype), mlx_conv.Conv(b.scale[2], dtype))
        self.shift = (mlx_conv.Conv(b.shift[0], dtype), mlx_conv.Conv(b.shift[2], dtype))

    def __call__(self, enc: mx.array, dec: mx.array, w: float) -> mx.array:
        """The fused decoder map."""
        h = self.c1[1](self.n1[1](dec, swish=True), add=self.c1[0](self.n1[0](enc, swish=True)))
        skip = self.out[1](dec, add=self.out[0](enc))
        e = self.c2(self.n2(h, swish=True), add=skip)
        scale = self.scale[1](lrelu(self.scale[0](e)))
        shift = self.shift[1](lrelu(self.shift[0](e)))
        return dec + w * (dec * scale + shift)


class Layer:
    """`TransformerSALayer`: pre-norm self-attention with the position embedding on q and k, and a GELU MLP."""

    def __init__(self, m: Any, dtype: mx.Dtype) -> None:
        """The arrays of `m`."""
        a = m.self_attn
        d = int(a.embed_dim)
        self.heads = int(a.num_heads)
        self.n1, self.n2 = swin.layer_norm(m.norm1, dtype), swin.layer_norm(m.norm2, dtype)
        self.qk_w = swin.derived((d, 2 * d), dtype, lambda: a.in_proj_weight.detach().double().numpy()[: 2 * d].T)
        self.qk_b = swin.derived((2 * d,), dtype, lambda: a.in_proj_bias.detach().double().numpy()[: 2 * d])
        self.v_w = swin.derived((d, d), dtype, lambda: a.in_proj_weight.detach().double().numpy()[2 * d :].T)
        self.v_b = swin.derived((d,), dtype, lambda: a.in_proj_bias.detach().double().numpy()[2 * d :])
        self.o_w, self.o_b = swin.linear(a.out_proj, dtype)
        self.f1_w, self.f1_b = swin.linear(m.linear1, dtype)
        self.f2_w, self.f2_b = swin.linear(m.linear2, dtype)

    def __call__(self, x: mx.array, pos: mx.array) -> mx.array:
        """The layer on `[B, L, D]` tokens."""
        b, n, d = x.shape
        t = self.n1(x)
        qk = swin.dense(t + pos, self.qk_w, self.qk_b)
        v = swin.dense(t, self.v_w, self.v_b)

        def heads(a: mx.array) -> mx.array:
            return a.reshape(b, n, self.heads, d // self.heads).transpose(0, 2, 1, 3)

        out = attention(heads(qk[..., :d]), heads(qk[..., d:]), heads(v), scale=(d // self.heads) ** -0.5)
        x = x + swin.dense(out.transpose(0, 2, 1, 3).reshape(b, n, d), self.o_w, self.o_b)
        return x + swin.dense(swin.gelu(swin.dense(self.n2(x), self.f1_w, self.f1_b)), self.f2_w, self.f2_b)


_LOOKAHEAD = 2  # blocks queued before waiting on the oldest


def _step(x: mx.array, queue: list[mx.array]) -> None:
    """Queue `x` for evaluation and wait for the block before the previous one (one block of look-ahead)."""
    mx.async_eval(x)
    queue.append(x)
    if len(queue) > _LOOKAHEAD:
        mx.eval(queue.pop(0))


class Network:
    """`CodeFormer.forward(x, w, adain=True)[0]`: `[B, 3, 512, 512]` float32 in `[0, 1]` -> the same."""

    def __init__(self, net: CodeFormer, dtype: str, w: float, *, kernels: bool) -> None:
        """The arrays of `net` (float32, or the meta skeleton on a cache hit) in `dtype`; `w`: the fidelity weight."""
        dt = getattr(mx, dtype)
        self.dtype, self.w, self.kernels = dt, float(w), kernels
        self.encoder = _blocks(net.encoder.blocks, dt)
        self.generator = _blocks(net.generator.blocks, dt)
        self.taps = {net.fuse_encoder_block[s] for s in net.connect_list}
        self.fuse_at = {net.fuse_generator_block[s] for s in net.connect_list}
        self.fuse = {int(s): Fuse(m, dt) for s, m in net.fuse_convs_dict.named_children()}
        self.pos = swin.arr(net.position_emb, dt)
        self.emb_w, self.emb_b = swin.linear(net.feat_emb, dt)
        self.layers = [Layer(m, dt) for m in net.ft_layers]
        pred: Any = net.idx_pred_layer
        quantize: Any = net.quantize
        norm, fc = pred  # the logits head stays float32: the code indices must not flip on near ties
        self.head_w, self.head_b, self.head_eps = (
            swin.arr(norm.weight, _F32),
            swin.arr(norm.bias, _F32),
            float(norm.eps),
        )
        self.head_fc = swin.arr(fc.weight.t(), _F32)
        self.codebook = swin.arr(quantize.embedding.weight, dt)
        self._enc = [self._block(b) for b in self.encoder]
        self._gen = [self._block(b) for b in self.generator]
        self._quant = mx.compile(self._quantize)
        self._fuse = {k: self._fuser(v) for k, v in self.fuse.items()}

    def _adain(self, content: mx.array, style: mx.array) -> mx.array:
        """`adaptive_instance_normalization(content, style)` (float32 statistics, unbiased variance, eps on it)."""

        def stats(f: mx.array) -> tuple[mx.array, mx.array]:
            f = f.astype(_F32)
            n = f.shape[1] * f.shape[2]
            mean = f.mean(axis=(1, 2), keepdims=True)
            var = mx.square(f - mean).sum(axis=(1, 2), keepdims=True) / (n - 1) + 1e-5
            return mean, mx.sqrt(var)

        cm, cs = stats(content)
        sm, ss = stats(style)
        return ((content.astype(_F32) - cm) / cs * ss + sm).astype(content.dtype)

    def _fuser(self, fuse: Fuse) -> Any:
        """A fusion block as a compiled function of `(enc, dec)`."""

        def run(enc: mx.array, dec: mx.array) -> mx.array:
            with mlx_conv.mode(kernels=self.kernels):
                return fuse(enc, dec, self.w)

        return mx.compile(run)

    def _block(self, block: Any) -> Any:
        """One block as a compiled function (run under the network's conv mode)."""

        def run(*a: mx.array) -> mx.array:
            with mlx_conv.mode(kernels=self.kernels):
                return block(*a)

        return mx.compile(run)

    def _quantize(self, lq: mx.array) -> mx.array:
        """The transformer's code indices, the codebook lookup and the AdaIN of the encoder's map."""
        with mlx_conv.mode(kernels=self.kernels):
            b, h, w, c = lq.shape
            t = swin.dense(lq.reshape(b, h * w, c), self.emb_w, self.emb_b)
            for layer in self.layers:
                t = layer(t, self.pos)
            y = auto_layer_norm(t.astype(_F32), self.head_w, self.head_b, self.head_eps)
            idx = mx.argmax(y @ self.head_fc, axis=-1)  # [B, L]
            quant = mx.take(self.codebook, idx, axis=0).reshape(b, h, w, -1)
            return self._adain(quant, lq)

    def __call__(self, x: mx.array) -> mx.array:
        """The restored faces for `[B, 3, H, W]` float32 in `[0, 1]`: the same shape.

        Evaluated block by block (the call peak: no whole-network fusion of the 512 x 512 maps).
        """
        x = x.transpose(0, 2, 3, 1).astype(self.dtype) * 2 - 1
        enc = {}
        pending: list[mx.array] = []
        for i, run in enumerate(self._enc):
            x = run(x)
            _step(x, pending)
            if i in self.taps:
                enc[x.shape[2]] = x
        lq = x
        x = self._quant(lq)
        mx.eval(x)
        pending.clear()
        for i, run in enumerate(self._gen):
            x = run(x)
            if i in self.fuse_at and self.w > 0:
                x = self._fuse[x.shape[2]](enc[x.shape[2]], x)
            _step(x, pending)
        out = ((x.astype(_F32) + 1) * 0.5).transpose(0, 3, 1, 2)
        mx.eval(out)
        return out


def network(net: CodeFormer, dtype: str, w: float, *, kernels: bool = False) -> Network:
    """The MLX network of a CodeFormer (float32, or the meta skeleton) in `dtype`, fidelity weight `w`."""
    return Network(net, dtype, w, kernels=kernels)


__all__ = ["LAYOUT", "SOURCES", "Network", "network"]
