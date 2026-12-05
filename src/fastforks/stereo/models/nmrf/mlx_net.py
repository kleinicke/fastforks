"""NMRF on Apple MLX, written in `mlx.core` operations.

`MlxNmrf(net, dtype, max_disp)`: the vendored network's test-mode forward, channels last:

- the 1/4 and 1/8 features (instance-norm ResNet) of both images in one call;
- the group-wise cost volume at 1/8 (`graph_mlx.ops.gwc_volume`, float32), the 1-D filter along the disparities and the
  four label seeds per pixel (local maxima, ties to the lower index);
- the label-seed propagation: five cross-shaped (stripe) attention layers with the visual context;
- the inference at 1/8 (five window-attention layers with relative-position embeddings over the four proposals of every
  pixel, the pixel's own proposals masked) and the refinement at 1/4 (window attention over single labels).

Instance-norm statistics, softmax scores, the disparity arithmetic and the sampling weights are float32; the rest runs
in the run dtype.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np

from fastforks._core.mlx import attention, fixed_mean, mx, runtime_scalar
from fastforks.kernels.graph_mlx.ops import auto_layer_norm, gwc_volume
from fastforks.shared.igev_blocks import mlx_blocks as bl
from fastforks.shared.igev_blocks.mlx_blocks import Conv, Weights
from fastforks.shared.mlx_port import tap

__all__ = ["LAYOUT", "SOURCES", "MlxNmrf"]

LAYOUT = "nmrf-v1"
SOURCES = (Path(__file__), Path(bl.__file__))
LN_EPS = 1e-5
WINDOW_BLOCK_BYTES = 4 << 20  # float32 scores of the windows attended to at once
EPS = 1e-3  # the proposals' non-maximum value
FREQS = 15
GROUPS_GW = 32  # groups of the inference's correlation
NEG = float("-inf")

Lin = tuple[mx.array, mx.array | None]
Norm = tuple[mx.array, mx.array]


# weights ------------------------------------------------------------------------------------------------------------


class _Reader:
    """Copies the vendored modules' weights (`Weights`)."""

    def __init__(self, dtype: mx.Dtype) -> None:
        self.w = Weights(dtype)

    def lin(self, m: Any, cols: np.ndarray | None = None) -> Lin:  # noqa: ANN401 - nn.Linear
        """`nn.Linear` as `[out, in]` and its bias (`cols`: the input columns in a new order)."""
        o, i = (int(n) for n in m.weight.shape)

        def make() -> np.ndarray:
            a = m.weight.detach().float().numpy()
            return a if cols is None else a[:, cols]

        w = self.w.t((o, i), make)
        b = None if m.bias is None else self.w.t((o,), lambda: m.bias.detach().float().numpy())
        return w, b

    def lin_cat(self, ms: list[Any]) -> Lin:
        """Linear layers with one input, their outputs concatenated."""
        o = sum(int(m.weight.shape[0]) for m in ms)
        i = int(ms[0].weight.shape[1])
        w = self.w.t((o, i), lambda: np.concatenate([m.weight.detach().float().numpy() for m in ms]))
        b = self.w.t((o,), lambda: np.concatenate([m.bias.detach().float().numpy() for m in ms]))
        return w, b

    def ln(self, m: Any) -> Norm:  # noqa: ANN401 - nn.LayerNorm
        n = int(m.weight.shape[0])
        return (
            self.w.t((n,), lambda: m.weight.detach().float().numpy()),
            self.w.t((n,), lambda: m.bias.detach().float().numpy()),
        )

    def mlp(self, m: Any) -> list[Lin]:  # noqa: ANN401 - `MLP`
        return [self.lin(layer) for layer in m.layers]

    def conv1d(self, m: Any) -> tuple[mx.array, mx.array]:  # noqa: ANN401 - nn.Conv1d -> `[O, K, I]`
        o, i, k = (int(n) for n in m.weight.shape)
        return (
            self.w.t((o, k, i), lambda: m.weight.detach().float().numpy().transpose(0, 2, 1)),
            self.w.t((o,), lambda: m.bias.detach().float().numpy()),
        )

    def head(self, seq: Any) -> tuple[Conv, Conv]:  # noqa: ANN401 - conv, instance norm, relu, conv
        return self.w.conv(seq[0]), self.w.conv(seq[3])

    def stripe_taps(self, m: Any, *, vertical: bool) -> tuple[mx.array, mx.array]:  # noqa: ANN401 - CSWinAttention
        """The depthwise 3 x 3 `get_v` of a one-wide stripe: its three taps along the stripe, and its centre tap."""
        c = int(m.get_v.weight.shape[0])

        def taps() -> np.ndarray:
            a = m.get_v.weight.detach().float().numpy()[:, 0]  # [C, 3, 3]
            return a[:, :, 1] if vertical else a[:, 1, :]

        return (
            self.w.t((c, 3), taps),
            self.w.t((c,), lambda: m.get_v.weight.detach().float().numpy()[:, 0, 1, 1]),
        )

    def csw(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - CSWinNMP
        if m.attns[0].split_size != 1:
            msg = "nmrf mlx: the stripe attention supports a stripe width of 1 only"
            raise ValueError(msg)
        return {
            "qk": self.lin_cat([m.q, m.k]),
            "v": self.lin(m.v),
            "norm1": self.ln(m.norm1),
            "proj": self.lin(m.proj),
            "taps": [self.stripe_taps(m.attns[0], vertical=True), self.stripe_taps(m.attns[1], vertical=False)],
            "fc1": self.lin(m.mlp.fc1),
            "fc2": self.lin(m.mlp.fc2),
            "norm2": self.ln(m.norm2),
        }

    def basic(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - BasicAttention
        return {
            "qk": self.lin_cat([m.q, m.k]),
            "v": self.lin(m.v),
            "proj": self.lin(m.proj),
            "norm1": self.ln(m.norm1),
            "heads": m.num_heads,
        }

    def swin(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - SwinNMP
        """The window attention with its relative-position tables expanded to `[P, P, heads, head_dim]`."""
        a = m.attn
        ws = a.window_size
        heads, dim = m.num_heads, m.dim
        d = dim // heads
        p = ws[0] * ws[1]
        scale = float(a.scale)

        def table(which: int) -> np.ndarray:
            t = a.relative_position_enc_table.detach().float().numpy()
            ys, xs = np.meshgrid(np.arange(ws[0]), np.arange(ws[1]), indexing="ij")
            ys, xs = ys.reshape(-1), xs.reshape(-1)
            ry = ys[:, None] - ys[None, :] + ws[0] - 1
            rx = xs[:, None] - xs[None, :] + ws[1] - 1
            idx = ry * (2 * ws[1] - 1) + rx
            e = t[idx.reshape(-1)].reshape(p, p, heads, 3, d)[:, :, :, which]
            return (
                e * scale if which == 0 else e
            )  # only the query embedding carries the scale (the query is scaled itself)

        embed = [self.w.t((p, p, heads, d), lambda w=w: table(w)) for w in (1, 0, 2)]  # (key, query, value) embeddings
        return {
            "qkv": self.lin(m.qkv),
            "norm1": self.ln(m.norm1),
            "proj": self.lin(m.proj),
            "norm2": self.ln(m.norm2),
            "fc1": self.lin(m.mlp.fc1),
            "fc2": self.lin(m.mlp.fc2),
            "embed": embed,
            "ws": ws,
            "shift": m.shift_size,
            "heads": heads,
            "scale": scale,
        }

    def resblock(self, b: Any) -> tuple[Conv, Conv, Conv | None]:  # noqa: ANN401 - backbone ResidualBlock
        down = None if b.downsample is None else self.w.conv(b.downsample[0])
        return self.w.conv(b.conv1), self.w.conv(b.conv2), down


# blocks -------------------------------------------------------------------------------------------------------------


def _lin(x: mx.array, m: Lin) -> mx.array:
    w, b = m
    return x @ w.T if b is None else mx.addmm(b, x, w.T)


def _ln(x: mx.array, n: Norm) -> mx.array:
    return auto_layer_norm(x, n[0], n[1], LN_EPS)


def _inorm(x: mx.array) -> mx.array:
    """`InstanceNorm2d(affine=False)` of a channels-last map as a layer norm over the pixels of every channel."""
    if x.dtype == mx.float32:  # the transposed copies would lift the float32 peak
        return bl.inorm(x)
    n, h, w, c = x.shape
    y = auto_layer_norm(x.reshape(n, h * w, c).transpose(0, 2, 1), None, None, LN_EPS)
    return y.transpose(0, 2, 1).reshape(n, h, w, c)


def _gelu(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.erf(x * 0.7071067811865476))


def _mlp(x: mx.array, m: dict[str, Any]) -> mx.array:
    return _lin(_gelu(_lin(x, m["fc1"])), m["fc2"])


def _plain_mlp(x: mx.array, layers: list[Lin]) -> mx.array:
    for i, layer in enumerate(layers):
        x = _lin(x, layer)
        if i < len(layers) - 1:
            x = mx.maximum(x, 0)
    return x


def _conv(x: mx.array, c: Conv) -> mx.array:
    """A convolution; the 1 x 1 ones as matrix products."""
    w = c[0]
    if w.shape[1] == 1 and w.shape[2] == 1 and c[2] == 1 and c[3] == 0:
        return mx.addmm(c[1], x, w.reshape(w.shape[0], w.shape[-1]).T)
    return bl.conv(x, c)


def _times(x: mx.array, factor: float) -> mx.array:
    """`x * factor` with the factor an array.

    A Python number is written into the compiled Metal code: one library per factor instead of one for all.
    """
    return x * mx.full(x.shape, factor, x.dtype)


def _fourier(coord: mx.array, norm: float) -> mx.array:
    """`fourier_coord_embed(coord[..., None], 15, norm)`: `[..., 31]` (sin, cos, the scaled coordinate), float32."""
    c = _times(coord.astype(mx.float32)[..., None], norm)
    freq = 2.0 ** mx.arange(FREQS, dtype=mx.float32)
    f = c * freq
    return mx.concatenate([mx.sin(f), mx.cos(f), c], axis=-1)


@functools.lru_cache(maxsize=16)
def _self_mask(positions: int, n: int) -> np.ndarray:
    """`gen_window_attn_mask`: a token sees every other position's and its own token, not its pixel's other labels."""
    pos = np.repeat(np.arange(positions), n)
    m = np.where(pos[:, None] == pos[None, :], NEG, 0.0).astype(np.float32)
    np.fill_diagonal(m, 0.0)
    return m


def _region_mask(h: int, w: int, ws: tuple[int, int], shift: int, n: int) -> np.ndarray:
    """The shifted-window mask `[windows, P * n, P * n]` (the self-edge mask added when `n > 1`) from the regions."""
    img = np.zeros((h, w), np.float32)
    cnt = 0
    for hs in (slice(0, -ws[0]), slice(-ws[0], -shift), slice(-shift, None)):
        for wsl in (slice(0, -ws[1]), slice(-ws[1], -shift), slice(-shift, None)):
            img[hs, wsl] = cnt
            cnt += 1
    win = img.reshape(h // ws[0], ws[0], w // ws[1], ws[1]).transpose(0, 2, 1, 3).reshape(-1, ws[0] * ws[1])
    m = np.where(win[:, :, None] == win[:, None, :], 0.0, NEG).astype(np.float32)
    if n > 1:
        m = np.repeat(np.repeat(m, n, axis=1), n, axis=2) + _self_mask(ws[0] * ws[1], n)[None]
    return m


@functools.lru_cache(maxsize=8)
def _window_types(ws: tuple[int, int], shift: int, n: int, dtype: str) -> np.ndarray:
    """The four different windows of `_region_mask`: (in the last row or not) x (in the last column or not)."""
    return _region_mask(2 * ws[0], 2 * ws[1], ws, shift, n).astype(dtype)


def _shift_mask(h: int, w: int, ws: tuple[int, int], shift: int, n: int, dtype: str) -> np.ndarray:  # noqa: PLR0913, PLR0917 - the mask's shape
    """`_region_mask` of an `h` x `w` map in `dtype`, copied from its four window types (a new size: 4-16 ms less)."""
    ni, nj = h // ws[0], w // ws[1]
    kind = 2 * (np.arange(ni) == ni - 1)[:, None] + (np.arange(nj) == nj - 1)[None, :]
    return _window_types(ws, shift, n, dtype)[kind.reshape(-1)]


def _stripe_mask(length: int, n: int) -> np.ndarray:
    return _self_mask(length, n)


class MlxNmrf:
    """The NMRF network `net` (eval, float32 weights) in `dtype` (the name)."""

    def __init__(self, net: Any, dtype: str, max_disp: int) -> None:  # noqa: ANN401 - NMRF
        """Copy the weights of `net` to MLX."""
        self.dtype, self.dtype_name = getattr(mx, dtype), dtype
        self.depth = max_disp // 8
        rd = _Reader(self.dtype)
        w = rd.w
        bb = net.backbone
        self.conv1 = w.conv(bb.conv1)
        self.layers = [[rd.resblock(b) for b in getattr(bb, f"layer{i}")] for i in (1, 2, 3)]
        self.conv2 = w.conv(bb.conv2)
        self.concat = rd.head(net.concatconv)
        self.gw = rd.head(net.gw)
        # the two heads read the same map: one 3 x 3 convolution for both
        cw, gw_ = self.concat[0], self.gw[0]
        self.head_in = (mx.concatenate([cw[0], gw_[0]], axis=0), mx.concatenate([cw[1], gw_[1]], axis=0), cw[2], cw[3])
        self.head_split = int(cw[0].shape[0])
        dpn = net.dpn
        self.cost_mlp = [rd.conv1d(dpn.mlp[i]) for i in (0, 2, 4)]
        self.ctx = rd.head(dpn.proj)
        self.cost_group = int(dpn.cost_group)
        prop = dpn.propagation
        # the sampled costs come in (offset, group) order here (upstream: group, offset)
        g = self.cost_group
        cols = np.arange(g * 9).reshape(g, 9).T.reshape(-1)
        self.cost_enc = [rd.lin(prop.cost_encoder[0], cols), rd.lin(prop.cost_encoder[2])]
        self.prop_proj = rd.lin(prop.proj)
        self.prop_layers = [rd.csw(layer.nmp) for layer in prop.layers]
        self.prop_norm = rd.ln(prop.norm)
        self.prop_head = rd.mlp(dpn.prop_head)
        inf = net.inference
        self.ffn = [rd.lin(inf.ffn.fc1), rd.lin(inf.ffn.fc2)]
        self.infer = [(rd.basic(layer.self_nmp), rd.swin(layer.nmp)) for layer in inf.layers]
        self.infer_norm = rd.ln(inf.norm)
        self.infer_head = rd.mlp(net.infer_head)
        self.score_head = rd.lin(net.infer_score_head)
        ref = net.refinement
        self.rffn = [rd.lin(ref.ffn.fc1), rd.lin(ref.ffn.fc2)]
        self.refine = [rd.swin(layer.nmp) for layer in ref.layers]
        self.refine_norm = rd.ln(ref.norm)
        self.refine_head = rd.mlp(net.refine_head)
        self._whole = mx.compile(self._forward)
        mx.eval(bl.arrays(self.__dict__))

    # backbone -----------------------------------------------------------------------------------------------------

    def _res(self, x: mx.array, b: tuple[Conv, Conv, Conv | None]) -> mx.array:
        c1, c2, down = b
        y = mx.maximum(_inorm(bl.conv(x, c1)), 0)
        y = mx.maximum(_inorm(bl.conv(y, c2)), 0)
        if down is not None:
            x = _inorm(_conv(x, down))
        return mx.maximum(y + x, 0)

    def _backbone(self, im: mx.array, *, tapped: bool = False) -> tuple[mx.array, mx.array]:
        x = mx.maximum(_inorm(bl.conv(im, self.conv1)), 0)
        for layer in self.layers:
            for b in layer:
                x = self._res(x, b)
        if tapped:
            x = tap("backbone.layer3", x)
        x = _conv(x, self.conv2)
        n, h, w, c = x.shape
        quads = x.reshape(n, h // 2, 2, w // 2, 2, c).astype(mx.float32)
        pooled = fixed_mean(quads, (2, 4)).reshape(n, h // 2, w // 2, c).astype(x.dtype)
        return pooled, x

    def _features(self, im: mx.array) -> tuple[mx.array, mx.array]:
        """The 1/8 and 1/4 maps (256 channels) of a normalized batch of two images.

        One batch in float16, one image after the other in float32 (the activations of a pair would lift its peak).
        """
        if self.dtype != mx.float32:
            return self._backbone(im, tapped=True)
        p0, x0 = self._backbone(im[:1])
        p1, x1 = self._backbone(mx.depends(im[1:], [p0, x0]))
        return mx.concatenate([p0, p1], axis=0), mx.concatenate([x0, x1], axis=0)

    def _head(self, x: mx.array, m: tuple[Conv, Conv]) -> mx.array:
        return _conv(mx.maximum(_inorm(bl.conv(x, m[0])), 0), m[1])

    def _heads(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """The `concatconv` and `gw` heads of a map: `[N, H, W, 64]` and `[N, H, W, 256]`."""
        y = mx.maximum(_inorm(bl.conv(x, self.head_in)), 0)
        k = self.head_split
        return _conv(y[..., :k], self.concat[1]), _conv(y[..., k:], self.gw[1])

    # cost volume, proposals -----------------------------------------------------------------------------------------

    def _seeds(self, vol: mx.array) -> tuple[mx.array, mx.array]:
        """The filtered volume rows `[N, D, G]` (run dtype) and the four seeds per row `[N, 4]` (int32)."""
        b, d, h, w, g = vol.shape
        v = vol.astype(self.dtype).transpose(0, 2, 3, 1, 4).reshape(b * h * w, d, g)
        x = v
        for i, (cw, cb) in enumerate(self.cost_mlp):
            x = mx.conv1d(x, cw, padding=2) + cb
            if i < len(self.cost_mlp) - 1:
                x = mx.maximum(x, 0)
        prob = mx.softmax(x[..., 0].astype(mx.float32), axis=-1)
        pad = mx.pad(prob, [(0, 0), (1, 1)], constant_values=NEG)
        pooled = mx.maximum(mx.maximum(pad[:, :-2], pad[:, 1:-1]), pad[:, 2:])
        prob_ = mx.where((prob != pooled) & (prob > EPS), EPS, prob)
        ids = mx.arange(d)[None]
        picks = []
        for _ in range(4):  # top-4, ties to the lower index (`argmax` returns the first)
            i = mx.argmax(prob_, axis=-1, keepdims=True)
            picks.append(i)
            prob_ = mx.where(ids == i, NEG, prob_)
        return v, mx.concatenate(picks, axis=-1).astype(mx.int32)

    def _sample_cost(self, v: mx.array, seeds: mx.array) -> mx.array:
        """The costs of the labels' nine neighbouring disparities `[N, 4, 9 * G]`."""
        n, d, g = v.shape
        off = mx.arange(-4, 5, dtype=mx.int32)
        idx = mx.clip(seeds[..., None] + off, 0, d - 1).reshape(n, -1, 1)
        c = mx.take_along_axis(v, idx, axis=1)  # [N, 36, G]
        return c.reshape(n, seeds.shape[1], 9 * g)

    # attention ------------------------------------------------------------------------------------------------------

    def _stripe(
        self, q: mx.array, k: mx.array, v: mx.array, taps: tuple[mx.array, mx.array], *, vertical: bool
    ) -> mx.array:
        """One `CSWinAttention` (stripe width 1) of `[B, H, W, N, C]` maps with two heads; the stripes run along `H`."""
        b, h, w, n, c = q.shape
        heads = 2
        d = c // heads
        if vertical:
            tok = (0, 2, 4, 1, 3, 5)  # [B, W, heads, H, N, d]
            length, stripes = h, w
        else:
            tok = (0, 1, 4, 2, 3, 5)  # [B, H, heads, W, N, d]
            length, stripes = w, h

        def to_tokens(t: mx.array) -> mx.array:
            return t.reshape(b, h, w, n, heads, d).transpose(*tok).reshape(b * stripes, heads, length * n, d)

        mask = mx.array(_stripe_mask(length, n)).astype(q.dtype)
        o = attention(to_tokens(q), to_tokens(k), to_tokens(v), scale=d**-0.5, mask=mask)
        o = o.reshape(b, stripes, heads, length, n, d)
        inv = (0, 3, 1, 4, 2, 5) if vertical else (0, 1, 3, 4, 2, 5)
        o = o.transpose(*inv).reshape(b, h, w, n, c)
        # the depthwise 3 x 3 convolution of the stripes' `rpe` (zero padding, so only one tap column / row counts)
        t3, centre = taps
        vs = v.sum(axis=3)  # [B, H, W, C]
        axis = 1 if vertical else 2
        pad = [(0, 0)] * 4
        pad[axis] = (1, 1)
        vp = mx.pad(vs, pad)
        size = h if vertical else w
        sl = [slice(None)] * 4

        def tap_at(j: int) -> mx.array:
            sl[axis] = slice(j, j + size)
            return vp[tuple(sl)] * t3[:, j]

        conv = tap_at(0) + tap_at(1) + tap_at(2)
        rpe = conv[:, :, :, None, :] + centre * (v - vs[:, :, :, None, :])
        return o + rpe

    def _csw_layer(self, x: mx.array, ctx: mx.array, m: dict[str, Any]) -> mx.array:
        """`CSWinNMP` (norm first) of `[B, H, W, 4, 128]` tokens with the `[B, H, W, 4, 64]` context."""
        y = _ln(x, m["norm1"])
        qk = _lin(mx.concatenate([y, ctx], axis=-1), m["qk"])
        dim = x.shape[-1]
        q, k = qk[..., :dim], qk[..., dim:]
        v = _lin(y, m["v"])
        half = dim // 2
        t0, t1 = m["taps"]
        o0 = self._stripe(q[..., :half], k[..., :half], v[..., :half], t0, vertical=True)
        o1 = self._stripe(q[..., half:], k[..., half:], v[..., half:], t1, vertical=False)
        x = x + _lin(mx.concatenate([o0, o1], axis=-1), m["proj"])
        return x + _mlp(_ln(x, m["norm2"]), m)

    def _basic(self, x: mx.array, abs_enc: mx.array, m: dict[str, Any]) -> mx.array:
        """`BasicAttention` (norm first): the labels of one pixel attend to each other."""
        b, h, w, n, c = x.shape
        y = _ln(x, m["norm1"])
        qk = _lin(mx.concatenate([y, abs_enc], axis=-1), m["qk"])
        v = _lin(y, m["v"])
        heads = m["heads"]
        d = c // heads
        # a handful of labels per pixel: elementwise products beat tiny batched matrix products
        q = _times(qk[..., :c].reshape(b, h, w, n, heads, d), d**-0.5)
        k = qk[..., c:].reshape(b, h, w, n, heads, d)
        vh = v.reshape(b, h, w, n, heads, d)
        s = mx.stack([(q * k[..., j : j + 1, :, :]).sum(axis=-1) for j in range(n)], axis=-1)  # [b, h, w, n, heads, n']
        a = mx.softmax(s, axis=-1, precise=True)
        o = a[..., 0:1] * vh[..., 0:1, :, :]
        for j in range(1, n):
            o = o + a[..., j : j + 1] * vh[..., j : j + 1, :, :]
        o = o.reshape(b, h, w, n, c)
        return x + _lin(o, m["proj"])

    def _window(self, x: mx.array, abs_enc: mx.array, m: dict[str, Any], mask: mx.array | None) -> mx.array:
        """`SwinNMP` (norm first): window attention with relative-position embeddings of `[B, H, W, N, C]` tokens."""
        b, h, w, n, c = x.shape
        ws = m["ws"]
        heads = m["heads"]
        d = c // heads
        p = ws[0] * ws[1]
        y = _ln(x, m["norm1"])
        qkv = _lin(mx.concatenate([y, abs_enc], axis=-1), m["qkv"])
        shift = m["shift"]
        if shift:
            qkv = mx.roll(qkv, (-shift, -shift), axis=(1, 2))
        ni, nj = h // ws[0], w // ws[1]
        nw = ni * nj
        t = qkv.reshape(b, ni, ws[0], nj, ws[1], n, 3, heads, d).transpose(6, 0, 1, 3, 7, 2, 4, 5, 8)
        t = t.reshape(3, b * nw, heads, p, n, d)
        # a block of windows at a time: the float32-sized scores of all of them would dominate the peak
        per_window = heads * (p * n) ** 2 * 4
        step = max(1, min(nw, WINDOW_BLOCK_BYTES // per_window))
        outs: list[mx.array] = []
        for s0 in range(0, nw, step):
            s1 = min(nw, s0 + step)
            tb = t[:, s0:s1]
            if outs:
                tb = mx.depends(tb, [outs[-1]])
            mb = None if mask is None else (mask[s0:s1] if mask.shape[0] == nw else mask)
            outs.append(self._window_scores(tb, mb, m["embed"], m["scale"], (p, n)))
        o = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)
        o = o.reshape(b, ni, nj, heads, ws[0], ws[1], n, d).transpose(0, 1, 4, 2, 5, 6, 3, 7).reshape(b, h, w, n, c)
        if shift:
            o = mx.roll(o, (shift, shift), axis=(1, 2))
        x = x + _lin(o, m["proj"])
        return x + _mlp(_ln(x, m["norm2"]), m)

    @staticmethod
    def _window_scores(
        t: mx.array,
        mask: mx.array | None,
        embed: tuple[mx.array, mx.array, mx.array],
        scale: float,
        pn: tuple[int, int],
    ) -> mx.array:
        """The attention of `[3, windows, heads, P, N, d]` queries / keys / values: `[windows, heads, P, N, d]`."""
        ke, qe, ve = embed
        p, n = pn
        nw, heads, d = t.shape[1], t.shape[2], t.shape[-1]
        length = p * n
        qs = _times(t[0], scale)
        k, v = t[1], t[2]
        s = qs.reshape(nw, heads, length, d) @ k.reshape(nw, heads, length, d).swapaxes(-1, -2)
        s = s.reshape(nw, heads, p, n, p, n)
        t1 = mx.einsum("bhpnc,pqhc->bhpnq", qs, ke)
        t2 = mx.einsum("bhqmc,pqhc->bhpqm", k, qe)
        s = s + t1[..., None] + t2[:, :, :, None, :, :]
        s = s.reshape(nw, heads, length, length)
        if mask is not None:
            s = s + mask[:, None]
        a = mx.softmax(s, axis=-1, precise=True).reshape(nw, heads, p, n, p, n)
        o = a.reshape(nw, heads, length, length) @ v.reshape(nw, heads, length, d)
        return o.reshape(nw, heads, p, n, d) + mx.einsum("bhpnq,pqhc->bhpnc", a.sum(axis=-1), ve)

    # sampling -------------------------------------------------------------------------------------------------------

    @staticmethod
    def _warp(f2: mx.array, disp: mx.array) -> mx.array:
        """`f2` `[B, H, W, C]` sampled at `x - disp` (`[B, H, W, N]`), linear, zeros outside: `[B, H, W, N, C]`."""
        b, h, w, c = f2.shape
        n = disp.shape[-1]
        xs = mx.arange(w, dtype=mx.float32).reshape(1, 1, w, 1)
        src = xs - disp
        x0 = mx.floor(src)
        w1 = src - x0
        i0 = x0.astype(mx.int32)
        out = mx.zeros((b, h, w, n, c), dtype=mx.float32)
        last = runtime_scalar(w - 1, mx.int32)
        for i, wt in ((i0, 1.0 - w1), (i0 + 1, w1)):
            ok = (i >= 0) & (i <= last)
            g = mx.take_along_axis(f2, mx.clip(i, 0, last).reshape(b, h, w * n, 1), axis=2)
            t = g.reshape(b, h, w, n, c).astype(mx.float32) * mx.where(ok, wt, 0.0)[..., None]
            out = out + t
        return out.astype(f2.dtype)

    def _embed(  # noqa: PLR0913, PLR0917 - the maps of both images
        self, f1: mx.array, f1gw: mx.array, f2: mx.array, f2gw: mx.array, labels: mx.array, ffn: list[Lin]
    ) -> mx.array:
        """The label embeddings `[B, H, W, N, 128]`: the features, the warped ones and their group correlations."""
        n = labels.shape[-1]
        b, h, w, _ = f1.shape
        warped = self._warp(mx.concatenate([f2, f2gw], axis=-1), labels)
        wf, wg = warped[..., : f2.shape[-1]], warped[..., f2.shape[-1] :]
        g = GROUPS_GW
        prod = (f1gw.reshape(b, h, w, 1, g, -1) * wg.reshape(b, h, w, n, g, -1)).astype(mx.float32)
        corr = fixed_mean(prod, (-1,))[..., 0]
        x = mx.concatenate(
            [mx.broadcast_to(f1[:, :, :, None], (b, h, w, n, f1.shape[-1])), wf, corr.astype(f1.dtype)], axis=-1
        )
        return _lin(_gelu(_lin(x, ffn[0])), ffn[1])

    def _layers(
        self, x: mx.array, abs_enc: mx.array, layers: list[Any], masks: list[Any], pad: tuple[int, int, int, int]
    ) -> mx.array:
        """Pad to whole windows (zeros, centred), run the layers, crop."""
        top, bottom, left, right = pad
        h, w = x.shape[1:3]
        if top or bottom or left or right:
            p5 = [(0, 0), (top, bottom), (left, right), (0, 0), (0, 0)]
            x, abs_enc = mx.pad(x, p5), mx.pad(abs_enc, p5)
        for i, layer in enumerate(layers):
            if isinstance(layer, tuple):
                x = self._basic(x, abs_enc, layer[0])
                x = self._window(x, abs_enc, layer[1], masks[i % 2])
            else:
                x = self._window(x, abs_enc, layer, masks[i % 2])
        return x[:, top : top + h, left : left + w]

    @staticmethod
    def _pads(h: int, w: int, ws: int) -> tuple[int, int, int, int]:
        hp, wp = (ws - h % ws) % ws, (ws - w % ws) % ws
        return hp // 2, hp - hp // 2, wp // 2, wp - wp // 2

    # forward --------------------------------------------------------------------------------------------------------

    def _forward(self, left: mx.array, right: mx.array) -> mx.array:  # noqa: PLR0915 - the stages in order
        dt = self.dtype
        im = mx.concatenate([left, right], axis=0).transpose(0, 2, 3, 1)
        im = (2.0 * (im / 255.0) - 1.0).astype(dt)
        f8, f4 = self._features(im)
        b = 1
        h8, w8 = f8.shape[1:3]
        # proposals
        vol = gwc_volume(f8[:1].astype(mx.float32), f8[1:].astype(mx.float32), self.depth, self.cost_group)
        v, seeds = self._seeds(vol)
        ctx = self._head(f8[:1], self.ctx)  # [1, H, W, 64]
        ctx = mx.broadcast_to(ctx[:, :, :, None], (b, h8, w8, 4, ctx.shape[-1]))
        cost = self._sample_cost(v, seeds)
        cf = _lin(_gelu(_lin(cost, self.cost_enc[0])), self.cost_enc[1])
        fseed = seeds.astype(mx.float32)
        enc = _fourier(fseed, 3.14 / 64).astype(cf.dtype)
        x = _lin(mx.concatenate([cf, enc], axis=-1), self.prop_proj)
        x = x.reshape(b, h8, w8, 4, -1)
        for layer in self.prop_layers:
            x = self._csw_layer(x, ctx, layer)
        x = _ln(x, self.prop_norm)
        x = tap("dpn.propagation", x.reshape(b, h8 * w8, 4, -1)).reshape(x.shape)
        labels = mx.maximum(_plain_mlp(x, self.prop_head)[..., 0].astype(mx.float32) + fseed.reshape(b, h8, w8, 4), 0)
        # inference at 1/8
        cat8, gw8 = self._heads(f8)
        abs_enc = _fourier(labels, 3.14 / 64).astype(dt)
        x = self._embed(cat8[:1], gw8[:1], cat8[1:], gw8[1:], labels, self.ffn)
        ws = self.infer[0][1]["ws"]
        pad = self._pads(h8, w8, ws[0])
        hp, wp = h8 + pad[0] + pad[1], w8 + pad[2] + pad[3]
        masks = [
            mx.array(_self_mask(ws[0] * ws[1], 4))[None].astype(dt),
            mx.array(_shift_mask(hp, wp, ws, self.infer[1][1]["shift"], 4, self.dtype_name)),
        ]
        x = self._layers(x, abs_enc, self.infer, masks, pad)
        x = _ln(x, self.infer_norm)
        x = tap("inference", x.reshape(b, h8 * w8, 4, -1)).reshape(x.shape)
        delta = _plain_mlp(x, self.infer_head).astype(mx.float32)  # [1, h, w, 4, 64]
        coarse = mx.maximum(labels[..., None] + delta, 0)
        score = _times(_lin(x, self.score_head), 0.25)
        pick = mx.argmax(score, axis=3, keepdims=True)
        disp = _times(mx.take_along_axis(coarse, pick, axis=3)[:, :, :, 0], 2)  # [1, h, w, 64]: an 8 x 8 cell each
        d = disp.reshape(b, h8, w8, 2, 4, 2, 4).transpose(0, 1, 3, 2, 5, 4, 6).reshape(b, h8 * 2, w8 * 2, 16)
        disp_curr = mx.sort(d, axis=-1)[..., 7]  # the lower median of 16
        # refinement at 1/4
        h4, w4 = h8 * 2, w8 * 2
        cat4, gw4 = self._heads(f4)
        lab = disp_curr.reshape(b, h4, w4, 1)
        x = self._embed(cat4[:1], gw4[:1], cat4[1:], gw4[1:], lab, self.rffn)
        abs_enc = _fourier(lab, 3.14 / 128).astype(dt)
        ws = self.refine[0]["ws"]
        pad = self._pads(h4, w4, ws[0])
        hp, wp = h4 + pad[0] + pad[1], w4 + pad[2] + pad[3]
        masks = [None, mx.array(_shift_mask(hp, wp, ws, self.refine[1]["shift"], 1, self.dtype_name))]
        x = self._layers(x, abs_enc, self.refine, masks, pad)
        x = _ln(x, self.refine_norm)
        x = tap("refinement", x.reshape(b, h4 * w4, -1)).reshape(x.shape)
        delta = _plain_mlp(x[:, :, :, 0], self.refine_head).astype(mx.float32)  # [1, h4, w4, 16]
        pred = mx.maximum(disp_curr[..., None] + delta, 0)
        pred = pred.reshape(b, h4, w4, 4, 4).transpose(0, 1, 3, 2, 4).reshape(b, h4 * 4, w4 * 4)
        return _times(pred, 4)

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """Disparity `[1, H, W]` (float32) of a padded 0-255 float32 pair `[1, 3, H, W]` (multiples of 8)."""
        return self._whole(left, right)
