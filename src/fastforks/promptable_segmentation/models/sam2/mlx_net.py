"""SAM 2's image encoder (Hiera trunk + the folded FPN neck of `fast.py`) written in MLX, channels last.

No PyTorch from a warm conversion cache: what depends on weight values (the folded neck maps, the position map, padded
attention weights) is computed by a `Later` when the weights are converted and read from the cache afterwards.

Written out instead of replayed from an exported graph: the export, translation and segment tuning were most of the
first call (1.6 to 3.8 s on an M1 Pro; 0.15 to 0.6 s like this).

- A block is `fast._block_f32_stream`: in float16 the residual stream stays float32 (the norms read it, attention and
  the MLP run in float16, the adds are float32), and a stage transition's projection, whose pooled output *is* the
  stream there, runs in float32 with float32 weights.
- Attention is MLX's fused `scaled_dot_product_attention` (float32 softmax inside), which has a fused kernel at head
  dims 64, 80 and 128 only. Hiera's head dim is 96 (Tiny, Small), 56 (Base Plus) or 72 (Large). 56 is padded to 64 in
  the weights (`PAD_TO`), as zero output columns of the q / k / v projection and zero input rows of the output
  projection: the scores and the result are the same sums plus zeros, and Base Plus is 10 % faster for it. Padding
  96 to 128 or 72 to 80 was measured slower than the unfused path (the wider GEMMs cost more than the kernel saves),
  so those stay as they are.
- The layer norms are Metal kernels of our own (`_NORM`), one SIMD group per token: `mx.fast.layer_norm` costs 3.6 ms on
  the 256 x 256 x 96 map of stage 1 (a quarter of that block) and ours 0.4 ms. Each kernel also does the work around
  the norm in the same pass: `_LN_PART` adds the MLP output of the block before to the stream, normalises, casts and
  writes the tokens in window order (zero rows where the windows overhang the map, which are keys as upstream's);
  `_ADD_LN` reads the attention output in window order, adds it to the stream and normalises for the MLP. A block is
  then two of these, four GEMMs, the attention and the GELU (Tiny's stage-1 block 14.8 -> 6.8 ms, Large's stage-3
  block 10.0 -> 8.8 ms, of which the GEMMs are 7.1).
- So a block hands on its stream and its MLP output apart (`(x, m)`), and the block after it adds them.
- The query pooling of a stage's first block is a 2 x 2 max over each window.
- The blocks are evaluated one by one, since one lazy graph of the trunk keeps every block's temporaries alive at
  once. From stage 2 on a block is started (`mx.async_eval`) before the one before it is waited for, so the GPU never
  idles while Python builds the next graph. The stage-1 blocks (256 x 256 tokens, 0.3 to 0.5 GB of temporaries each)
  are evaluated alone: two of them in flight were 3 to 5 % faster and 0.3 to 0.5 GB more peak memory.
- On the maps of stages 1 and 2 the attention and the MLP of a block run in bands of windows / tokens (`_banded`): the
  whole map's q / k / v and hidden layer at once were the call's peak.
"""

# ruff: noqa: ANN401 - the upstream trunk's torch modules

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from fastforks._core.mlx import metal_kernel, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_port
from fastforks.shared.mlx_vit import gelu

if TYPE_CHECKING:
    import torch

__all__ = ["Later", "MlxEncoder", "Neck", "neck_of", "pos_of"]

SYNC_TOKENS = 1 << 16  # blocks on maps this large are evaluated alone (see the module docstring)
BAND_TOKENS = 1 << 13  # a larger map's attention and MLP run in bands of this many tokens (`_banded`)
PAD_TO = {56: 64}  # head dims padded to one MLX's attention runs fused, where that was measured faster


LANES = 32  # fixed: threads of a SIMD group on Apple GPUs (the kernels' thread group; `_kernels` checks it)

# One SIMD group per token: lane `l` reads the channels l, l + 32, ...; `simd_sum` adds the lanes' partial sums.
# `SRC(c)` is the token's channel c (the stream, or the stream plus a branch), `OUT(c)` stores it where it is a sum.
_NORM = """
    float acc = 0;
    for (uint c = lane; c < C; c += 32) acc += SRC(c);
    float mean = simd_sum(acc) / float(C);
    acc = 0;
    for (uint c = lane; c < C; c += 32) { float d = SRC(c) - mean; acc += d * d; }
    float inv = rsqrt(simd_sum(acc) / float(C) + eps[0]);
    for (uint c = lane; c < C; c += 32) { OUT(c) h[o + c] = (SRC(c) - mean) * inv * g[c] + b[c]; }
#undef SRC
#undef OUT
"""
# dims: channels, map height and width, window height and width, windows down and across (of the padded map)
_DIMS = """
    uint C = dims[0], H = dims[1], W = dims[2], wh = dims[3], ww = dims[4], nh = dims[5], nw = dims[6];
    uint lane = thread_position_in_grid.x, r = thread_position_in_grid.y;
"""
# A thread group per row of the window-ordered output `h` `[B nh nw, wh, ww, C]`; `s` is its token in the map.
_LN_PART = (
    _DIMS
    + """
    uint t = r % (wh * ww), wi = r / (wh * ww);
    uint yy = ((wi / nw) % nh) * wh + t / ww, xx = (wi % nw) * ww + t % ww;
    uint o = r * C;
    if (yy >= H || xx >= W) { for (uint c = lane; c < C; c += 32) h[o + c] = 0; return; }
    uint s = (((wi / (nw * nh)) * H + yy) * W + xx) * C;
"""
)
# A thread group per token of the map `[B, H, W, C]`; `s` is its row in the window-ordered `y`.
_ADD_LN = (
    _DIMS
    + """
    uint xx = r % W, yy = (r / W) % H;
    uint s = ((((r / (W * H) * nh + yy / wh) * nw + xx / ww) * wh + yy % wh) * ww + xx % ww) * C;
    uint o = r * C;
#define SRC(c) (x[o + (c)] + float(y[s + (c)]))
#define OUT(c) xo[o + (c)] = SRC(c);
"""
    + _NORM
)


@cache
def _kernels() -> tuple[Callable[..., list[mx.array]], Callable[..., list[mx.array]], Callable[..., list[mx.array]]]:
    """The norm kernels: `ln(x) -> h`, `ln_add(x, m) -> xo, h` (both window-ordered `h`), `add_ln(x, y) -> xo, h`.

    Raises if a thread group of `LANES` threads is not one SIMD group here (`simd_sum` would add fewer lanes).
    """
    tail = ["g", "b", "eps", "dims"]
    plain = "#define SRC(c) x[s + (c)]\n#define OUT(c)\n"
    added = "#define SRC(c) (x[s + (c)] + float(m[s + (c)]))\n#define OUT(c) xo[s + (c)] = SRC(c);\n"
    ln = metal_kernel(name="sam2_ln", input_names=["x", *tail], output_names=["h"], source=_LN_PART + plain + _NORM)
    ln_add = metal_kernel(
        name="sam2_ln_add", input_names=["x", "m", *tail], output_names=["xo", "h"], source=_LN_PART + added + _NORM
    )
    add_ln = metal_kernel(name="sam2_add_ln", input_names=["x", "y", *tail], output_names=["xo", "h"], source=_ADD_LN)
    x = mx.arange(3 * 70, dtype=mx.float32).reshape(1, 1, 3, 70) % 7
    one, zero = mx.ones(70), mx.zeros(70)
    (got,) = ln(
        inputs=[x, one, zero, mx.array([1e-6]), mx.array([70, 1, 3, 1, 3, 1, 1], dtype=mx.uint32)],
        grid=(LANES, 3, 1),
        threadgroup=(LANES, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float32],
    )
    if mx.abs(got - auto_layer_norm(x, one, zero, 1e-6)).max().item() > 1e-4:  # noqa: PLR2004 - float32 rounding
        msg = f"SAM 2 on MLX: this GPU's SIMD groups are not {LANES} threads wide (the layer-norm kernels need that)"
        raise RuntimeError(msg)
    return ln, ln_add, add_ln


def _dims(c: int, size: tuple[int, int], window: int) -> tuple[mx.array, tuple[int, int, int]]:
    """A kernel's `dims` for a map of `size` in windows of `window` (0: the whole map) and `(windows, wh, ww)`."""
    h, w = size
    wh, ww = (window, window) if window else (h, w)
    nh, nw = -(-h // wh), -(-w // ww)
    return mx.array([c, h, w, wh, ww, nh, nw], dtype=mx.uint32), (nh * nw, wh, ww)


class Later:
    """An array of `shape` computed from weights' values by `make()` (numpy), cached like a weight.

    A replay reads the cached array and never calls `make` (the skeleton's weights have no values): everything that
    depends on a weight's values (a fold, a padding, the position map) goes through here.
    """

    def __init__(self, shape: tuple[int, ...], make: Callable[[], np.ndarray]) -> None:
        """`make()` gives the array of `shape`."""
        self.shape, self.make = shape, make

    @property
    def T(self) -> Later:  # noqa: N802 - as a tensor's
        """The transpose."""
        return Later(self.shape[::-1], lambda: self.make().T)


def _values(t: Any) -> np.ndarray:
    """A weight's values (float64: exact for every stored dtype)."""
    return t if isinstance(t, np.ndarray) else t.detach().double().cpu().numpy()


def arr(t: torch.Tensor | np.ndarray | Later, dtype: mx.Dtype) -> mx.array:
    """A weight as an evaluated MLX array of `dtype` (`mlx_port.tensor`: the cached one when a load replays)."""

    def convert() -> mx.array:
        v = t.make() if isinstance(t, Later) else _values(t)
        a = mx.array(np.ascontiguousarray(v, dtype=np.float32)).astype(dtype)
        mx.eval(a)
        return a

    return mlx_port.tensor(t, dtype, convert)


def linear(layer: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`torch.nn.Linear` as one `addmm` in `dtype`."""
    w, b = arr(layer.weight.T, dtype), arr(layer.bias, dtype)
    return lambda x: mx.addmm(b, x, w)


def layer_norm(norm: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`torch.nn.LayerNorm` (or upstream's `LayerNorm2d`, channels last here) over the last axis, output in `dtype`."""
    ln, _, _ = _kernels()
    g, b, eps = arr(norm.weight, mx.float32), arr(norm.bias, mx.float32), mx.array([float(norm.eps)])
    c = g.shape[0]

    def run(x: mx.array) -> mx.array:
        rows = x.size // c
        dims = mx.array([c, rows, 1, rows, 1, 1, 1], dtype=mx.uint32)
        (h,) = ln(
            inputs=[x, g, b, eps, dims],
            grid=(LANES, rows, 1),
            threadgroup=(LANES, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )
        return h

    return run


def _pool(x: mx.array) -> mx.array:
    """2 x 2 / stride-2 max pooling of `[B, H, W, C]` (even sides)."""
    b, h, w, c = x.shape
    return x.reshape(b, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def _attention(attn: Any, dtype: mx.Dtype, pad_to: dict[int, int]) -> Callable[[mx.array], mx.array]:
    """`MultiScaleAttention.forward` on windows `[B, H, W, C]` -> `[B, H', W', C_out]` (the queries pooled or not)."""
    heads = attn.num_heads
    d = attn.dim_out // heads
    dp = pad_to.get(d, d)
    w = attn.qkv.weight.detach().reshape(3, heads, d, attn.dim)
    b = attn.qkv.bias.detach().reshape(3, heads, d)
    o = attn.proj.weight.detach().T.reshape(heads, d, attn.dim_out)
    if dp == d:
        w, b, o = w.reshape(3 * heads * dp, attn.dim).T, b.reshape(-1), o.reshape(heads * dp, attn.dim_out)
    else:  # zero columns / rows up to `dp` per head

        def padded(t: Any, axis: int, shape: tuple[int, ...]) -> Later:
            def make() -> np.ndarray:
                width = [(0, 0)] * t.ndim
                width[axis] = (0, dp - d)
                return np.pad(_values(t), width).reshape(shape)

            return Later(shape, make)

        w = padded(w, 2, (3 * heads * dp, attn.dim)).T
        b, o = padded(b, 2, (3 * heads * dp,)), padded(o, 1, (heads * dp, attn.dim_out))
    qkv_w, qkv_b = arr(w, dtype), arr(b, dtype)
    out_w, out_b = arr(o, dtype), arr(attn.proj.bias, dtype)
    pooled, scale = attn.q_pool is not None, d**-0.5

    def run(x: mx.array) -> mx.array:
        n, h, wd, _ = x.shape
        qkv = mx.addmm(qkv_b, x.reshape(n, h * wd, -1), qkv_w).reshape(n, h * wd, 3, heads, dp)
        q = qkv[:, :, 0]
        if pooled:
            q = _pool(q.reshape(n, h, wd, heads * dp))
            h, wd = h // 2, wd // 2
            q = q.reshape(n, h * wd, heads, dp)
        k, v = qkv[:, :, 1].transpose(0, 2, 1, 3), qkv[:, :, 2].transpose(0, 2, 1, 3)
        y = mx.fast.scaled_dot_product_attention(q.transpose(0, 2, 1, 3), k, v, scale=scale)
        return mx.addmm(out_b, y.transpose(0, 2, 1, 3).reshape(n, h, wd, heads * dp), out_w)

    return run


def _banded(f: Callable[[mx.array], mx.array], x: mx.array, tokens: int) -> mx.array:
    """`f(x)` for an `f` that maps the rows of `x` (axis 0) on their own, in bands of `BAND_TOKENS`.

    One lazy graph holds the temporaries of the whole map at once (the q / k / v of every window, the MLP's hidden
    layer: most of a call's peak on the 256 x 256 and 128 x 128 maps). A band is started before the one before it is
    waited for, so two bands' temporaries are alive at most and the GPU does not idle between them. Tiny, encoder
    peak / ms: float16 455 MB / 103.4 -> 348 MB / 108.3, float32 680 MB / 137.8 -> 504 MB / 138.6; bands of 4096
    tokens save 18 to 41 MB more for 3 ms.
    """
    bands = tokens // BAND_TOKENS
    if bands <= 1 or x.shape[0] % bands:
        return f(x)
    mx.eval(x)
    parts: list[mx.array] = []
    for part in mx.split(x, bands):
        parts.append(f(part))
        mx.async_eval(parts[-1])
        if len(parts) > 1:
            mx.eval(parts[-2])
    return mx.concatenate(parts)


Block = Callable[[mx.array, mx.array | None], tuple[mx.array, mx.array, mx.array]]


def _block(blk: Any, dtype: mx.Dtype, stream: mx.Dtype, pad_to: dict[int, int]) -> Block:
    """`MultiScaleBlock.forward` on a `stream`-dtype map, attention and MLP in `dtype`.

    `run(x, m)` takes the stream and the MLP output of the block before (`None`: nothing to add) and returns its input
    `x + m`, its stream after the attention and its MLP output: the block's result is the sum of the last two.
    """
    ln, ln_add, add_ln = _kernels()
    g1, b1, g2, b2 = (arr(t, stream) for t in (blk.norm1.weight, blk.norm1.bias, blk.norm2.weight, blk.norm2.bias))
    eps1, eps2 = mx.array([float(blk.norm1.eps)]), mx.array([float(blk.norm2.eps)])
    proj = linear(blk.proj, stream) if blk.dim != blk.dim_out else None
    attn = _attention(blk.attn, dtype, pad_to)
    fc1, fc2 = (linear(layer, dtype) for layer in blk.mlp.layers)
    window, pooled, cin, cout = blk.window_size, blk.q_stride is not None, blk.dim, blk.dim_out

    def run(x: mx.array, m: mx.array | None) -> tuple[mx.array, mx.array, mx.array]:
        bsz, size = x.shape[0], (x.shape[1], x.shape[2])
        # a projected block reads the norm twice (shortcut in the stream's dtype, attention in windows): whole map
        dims, (n, wh, ww) = _dims(cin, size, 0 if proj is not None else window)
        rows, shape = bsz * n * wh * ww, (bsz * n, wh, ww, cin)
        kind = stream if proj is not None else dtype
        grid = {"grid": (LANES, rows, 1), "threadgroup": (LANES, 1, 1)}
        if m is None:
            (h,) = ln(inputs=[x, g1, b1, eps1, dims], output_shapes=[shape], output_dtypes=[kind], **grid)
        else:
            x, h = ln_add(
                inputs=[x, m, g1, b1, eps1, dims], output_shapes=[x.shape, shape], output_dtypes=[stream, kind], **grid
            )
        entry, shortcut = x, x
        if proj is not None:
            shortcut = proj(h)
            shortcut = _pool(shortcut) if pooled else shortcut
            h = h.astype(dtype)
            if window:
                ph, pw = -size[0] % window, -size[1] % window
                if ph or pw:
                    h = mx.pad(h, ((0, 0), (0, ph), (0, pw), (0, 0)))
                hp, wp = size[0] + ph, size[1] + pw
                h = h.reshape(bsz, hp // window, window, wp // window, window, cin).transpose(0, 1, 3, 2, 4, 5)
                h = h.reshape(-1, window, window, cin)
        y = _banded(attn, h, h.shape[0] * h.shape[1] * h.shape[2])
        size = (shortcut.shape[1], shortcut.shape[2])
        dims, _ = _dims(cout, size, window // 2 if pooled else window)
        x, h = add_ln(
            inputs=[shortcut, y, g2, b2, eps2, dims],
            grid=(LANES, bsz * size[0] * size[1], 1),
            threadgroup=(LANES, 1, 1),
            output_shapes=[shortcut.shape, shortcut.shape],
            output_dtypes=[stream, dtype],
        )
        m = _banded(lambda t: fc2(gelu(fc1(t))), h.reshape(-1, cout), h.size // cout)
        return entry, x, m.reshape(h.shape)

    return run


Lin = tuple[Any, Any]  # (weight, bias): tensors, the skeleton's shapes or `Later`


class Neck(NamedTuple):
    """`fast.Neck` for the MLX builder: the maps the mask decoder reads (folded values computed by `Later`)."""

    top: Lin  # level 3 lateral (C * 8 -> 256)
    mid: Lin  # level 2 lateral (C * 4 -> 256)
    s1: Lin  # conv_s1 . level 1 lateral (C * 2 -> 64)
    s0: Lin  # conv_s0 . level 0 lateral (C -> 32)
    no_mem: Any  # [256]


def _lin(conv: Any) -> Lin:
    if conv.bias is None:  # ValueError, as `fast.Neck`
        msg = "SAM 2 neck: expected 1 x 1 convs with a bias"
        raise ValueError(msg)
    return conv.weight.detach().flatten(1), conv.bias.detach()


def _folded(lateral: Any, proj: Any) -> Lin:
    """Two 1 x 1 convs `proj(lateral(x))` as one linear map (`fast.fold`, run only when the weights have values)."""
    _lin(lateral), _lin(proj)  # both with a bias

    @cache
    def fold() -> tuple[np.ndarray, np.ndarray]:
        from .fast import fold as torch_fold  # noqa: PLC0415 - imports torch: a first load

        w, b = torch_fold(lateral, proj)
        return _values(w), _values(b)

    out = int(proj.out_channels)
    return Later((out, int(lateral.in_channels)), lambda: fold()[0]), Later((out,), lambda: fold()[1])


def neck_of(net: Any) -> Neck:
    """The neck of a SAM 2 style network (`image_encoder`, `sam_mask_decoder`, `no_mem_embed`), as `fast.Neck.build`."""
    encoder, decoder = net.image_encoder, net.sam_mask_decoder
    n = encoder.neck
    if list(n.fpn_top_down_levels) != [2, 3] or n.fpn_interp_model != "nearest" or encoder.scalp != 1:
        msg = "SAM 2 neck: expected top-down levels [2, 3], nearest interpolation and scalp 1"
        raise ValueError(msg)
    c = n.convs
    return Neck(
        _lin(c[0].conv),
        _lin(c[1].conv),
        _folded(c[2].conv, decoder.conv_s1),
        _folded(c[3].conv, decoder.conv_s0),
        net.no_mem_embed.detach().flatten(),
    )


def pos_of(trunk: Any, tokens: int) -> Later:
    """Upstream `Hiera._get_pos_embed` for a `tokens x tokens` patch grid (`fast.pos_embed`)."""

    def make() -> np.ndarray:
        from .fast import pos_embed  # noqa: PLC0415 - imports torch: a first load

        return _values(pos_embed(trunk, tokens))

    return Later((1, tokens, tokens, int(trunk.pos_embed.shape[1])), make)


class MlxEncoder:
    """Hiera trunk and neck of one loaded SAM 2 on MLX: `fast.trunk` + `fast.neck`."""

    def __init__(
        self, trunk: Any, neck: Any, pos: torch.Tensor | Later, dtype_name: str, *, pad_to: dict[int, int] | None = None
    ) -> None:
        """Copy the weights of upstream `Hiera` (`trunk`), the folded `neck` and the position map `[1, T, T, C]`.

        `neck` is `neck_of`'s or `fast.Neck`; `pad_to` replaces `PAD_TO` (the tests pad their small trunk's head dims).
        """
        dtype = getattr(mx, dtype_name)
        stream = mx.float32
        self.dtype, self.stream = dtype, stream
        conv = trunk.patch_embed.proj
        self.stride, self.padding = conv.stride[0], conv.padding[0]
        self.patch_w = arr(conv.weight.permute(0, 2, 3, 1), dtype)
        self.patch_b = arr(conv.bias, dtype)
        self.pos = arr(pos, dtype)
        self.blocks = [_block(blk, dtype, stream, PAD_TO if pad_to is None else pad_to) for blk in trunk.blocks]
        self.stage_ends = set(trunk.stage_ends)

        def lin(t: Lin) -> Callable[[mx.array], mx.array]:
            w, b = arr(t[0].T, dtype), arr(t[1], dtype)
            return lambda x: mx.addmm(b, x.astype(dtype), w).astype(mx.float32)

        self.top, self.mid, self.s1, self.s0 = lin(neck.top), lin(neck.mid), lin(neck.s1), lin(neck.s0)
        self.no_mem = arr(neck.no_mem, mx.float32)

    def features(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Normalised `[B, S, S, 3]` -> float32 channels-last `(image_embed, feat_s1, feat_s0)`."""
        x = mx.conv2d(x.astype(self.dtype), self.patch_w, stride=self.stride, padding=self.padding)
        x = (x + self.patch_b + self.pos).astype(self.stream)
        feats, prev, m = [], None, None
        for i, blk in enumerate(self.blocks):
            big = x.shape[1] * x.shape[2] >= SYNC_TOKENS
            entry, x, m = blk(x, m)
            if i - 1 in self.stage_ends:
                feats.append(entry)  # the stage's output: this block's kernel added the last MLP output to the stream
            if big:
                mx.eval(x, m)
                prev = None
            else:
                mx.async_eval(x, m)
                if prev is not None:
                    mx.eval(*prev)
                prev = (x, m)
        if m is not None:
            feats.append(x + m.astype(self.stream))
        f0, f1, f2, f3 = feats
        top = self.top(f3)
        b, h, w, c = top.shape
        up = mx.broadcast_to(top[:, :, None, :, None], (b, h, 2, w, 2, c)).reshape(b, 2 * h, 2 * w, c)
        return self.mid(f2) + up + self.no_mem, self.s1(f1), self.s0(f0)
