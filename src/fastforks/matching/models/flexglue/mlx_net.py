"""FlexGlue's descriptor and matcher on Apple MLX, written in `mlx.core` operations (no torch).

`MlxFlexGlue(sd, dtype)` is built from `split_checkpoint`'s two state dicts (`{"descriptor": ..., "matcher": ...}`):

- `descriptor`: the DINOv3 ConvNeXt-B (`net.descriptor.ConvNeXt`) and the stride-8 `LinearConvHead` on NHWC maps. The
  ImageNet mean / std are folded into the first (4 x 4 stride-4) conv, the pixel-unshuffle into `fine_proj` (a 2 x 2
  patch conv), the layer scale into `pwconv2`; the head's 1 x 1 convs of the coarse stages run before the resize
  (they commute with it);
- `decode`: the nine transformer layers (`net.flexglue.FlexGlueNet.decode`), the residual stream and the input
  projection in float32 as upstream's autocast leaves them, the layers' matmuls and attention in the run dtype;
- `head` and `sparse`: the last layer's match head, the 1.5-entmax window readout and the mutual nearest neighbours,
  float32 (upstream runs them outside autocast).
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_flow as mf

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

__all__ = ["LAYOUT", "SOURCES", "MlxDescriptor", "MlxFlexGlue"]

LAYOUT = "flexglue-mlx-3"
SOURCES = (Path(__file__), Path(mf.__file__))
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed: upstream `DINOv3Descriptor` mean / std
HEADS = 8  # fixed: `FlexGlueNet` default
ENTMAX_K = 512  # fixed: upstream `entmax15_window_readout` top-k
WINDOW_RADIUS = 1  # fixed: upstream window radius (3 x 3 around the maximum)
QUERY_CHUNK = 4096  # fixed: upstream `query_chunk_size`
BINS = 16  # fixed: `OffsetHead` default
_EPS = 1e-12  # fixed: `F.normalize`'s default eps
_INV_SQRT2 = 1 / math.sqrt(2)


@functools.partial(mx.compile, shapeless=True)
def _gelu(x: mx.array) -> mx.array:
    """Exact GELU, evaluated in float32 inside one fused pass (`nn.GELU()`)."""
    y = x.astype(mx.float32)
    return (0.5 * y * (1 + mx.erf(y * _INV_SQRT2))).astype(x.dtype)


@mx.compile  # per token count (slicing the pairs is not shapeless)
def _rotary(t: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """`apply_rotary` on `[N, H, D / 2, 2]` pairs: (a, b) -> (a cos - b sin, b cos + a sin), float32 math."""
    t = t.astype(mx.float32)
    a, b = t[..., 0], t[..., 1]
    return mx.stack([a * cos - b * sin, b * cos + a * sin], axis=-1)


def _vec(sd: Mapping[str, Any], key: str, dtype: mx.Dtype) -> mx.array:
    return mf.put((int(sd[key].shape[0]),), dtype, lambda: mf.np64(sd[key]))


class _Norm:
    """A `LayerNorm` over the last axis."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype, eps: float = 1e-5) -> None:
        self.w, self.b, self.eps = _vec(sd, f"{p}.weight", dtype), _vec(sd, f"{p}.bias", dtype), eps

    def __call__(self, x: mx.array) -> mx.array:
        return auto_layer_norm(x, self.w, self.b, self.eps)


class _Linear:
    """A `Linear` of `[N, in]` rows (`[out, in]` weight)."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype, *, scale: str | None = None) -> None:
        self.w, self.b = mf.linear(sd, p, dtype, scale=scale)

    def __call__(self, x: mx.array) -> mx.array:
        return mx.addmm(self.b, x, self.w.T)


def _taps(n_in: int, n_out: int) -> tuple[mx.array, mx.array, mx.array]:
    """`F.interpolate(mode="bilinear", align_corners=False)`'s two source rows and the weight of the second."""
    src = np.maximum((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0)
    i0 = np.floor(src).astype(np.int32)
    return mx.array(i0), mx.array(np.minimum(i0 + 1, n_in - 1)), mx.array((src - i0).astype(np.float32))


def _resize(x: mx.array, h: int, w: int) -> mx.array:
    """Bilinear resize of an NHWC map to `h` x `w` (half-pixel centres, edges repeated), float32 weights."""
    _, hi, wi, _ = x.shape
    y0, y1, fy = _taps(hi, h)
    x0, x1, fx = _taps(wi, w)
    x = x.astype(mx.float32)
    rows = mx.take(x, y0, axis=1) * (1 - fy)[None, :, None, None] + mx.take(x, y1, axis=1) * fy[None, :, None, None]
    return (
        mx.take(rows, x0, axis=2) * (1 - fx)[None, None, :, None] + mx.take(rows, x1, axis=2) * fx[None, None, :, None]
    )


class _Block:
    """`ConvNeXtBlock`: depthwise 7 x 7, LayerNorm (eps 1e-6), Linear-GELU-Linear (layer scale folded), residual."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        self.dw = mf.depthwise(sd, f"{p}.dwconv", dtype)
        self.norm = _Norm(sd, f"{p}.norm", dtype, 1e-6)
        self.fc1 = _Linear(sd, f"{p}.pwconv1", dtype)
        self.fc2 = _Linear(sd, f"{p}.pwconv2", dtype, scale=f"{p}.gamma")

    def __call__(self, x: mx.array) -> mx.array:
        y = self.norm(self.dw(x))
        y = self.fc2(_gelu(self.fc1(y.reshape(-1, y.shape[-1]))))
        return x + y.reshape(x.shape)


class MlxDescriptor:
    """The DINOv3 ConvNeXt-B and the stride-8 head: image NHWC `[1, H, W, 3]` in `[0, 1]` -> `[1, H/8, W/8, 256]`."""

    def __init__(self, sd: Mapping[str, Any], dtype: mx.Dtype) -> None:
        """Convert the descriptor's state dict (`backbone.*`, `head.*`)."""
        b = "backbone.downsample_layers"
        w = sd[f"{b}.0.0.weight"]
        c = int(w.shape[0])
        folded: list[tuple[np.ndarray, np.ndarray]] = []

        def embed() -> tuple[np.ndarray, np.ndarray]:
            if not folded:  # (x - mean) / std folded into the conv: w / std, bias - sum(w / std * mean)
                wf = mf.np64(w) / np.array(STD)[None, :, None, None]
                folded.append(
                    (wf, mf.np64(sd[f"{b}.0.0.bias"]) - (wf * np.array(MEAN)[None, :, None, None]).sum((1, 2, 3)))
                )
            return folded[0]

        self.embed = mf.Conv(
            mf.put((c, 48), dtype, lambda: embed()[0].transpose(0, 2, 3, 1).reshape(c, 48)),
            mf.put((c,), dtype, lambda: embed()[1]),
            4,
            0,
            patch=4,
        )
        self.embed_norm = _Norm(sd, f"{b}.0.1", dtype, 1e-6)
        self.down = [
            (_Norm(sd, f"{b}.{i}.0", dtype, 1e-6), mf.conv(sd, f"{b}.{i}.1", dtype, stride=2, padding=0))
            for i in range(1, 4)
        ]
        self.stages = []
        for i in range(4):
            n = 0
            while f"backbone.stages.{i}.{n}.gamma" in sd:
                n += 1
            self.stages.append([_Block(sd, f"backbone.stages.{i}.{j}", dtype) for j in range(n)])
        self.stem_in = _Norm(sd, "head.stem.0", dtype)
        self.stem = mf.conv(sd, "head.stem.1", dtype)
        self.stem_out = _Norm(sd, "head.stem.2", dtype)
        c4 = int(sd["head.stem.1.weight"].shape[0])
        fp = sd["head.fine_proj.weight"]
        d = int(fp.shape[0])
        # pixel_unshuffle's channel order is (c, dy, dx); the patch conv reads (dy, dx, c)
        w = mf.put(
            (d, 4 * c4),
            dtype,
            lambda: mf.np64(fp)[:, :, 0, 0].reshape(d, c4, 2, 2).transpose(0, 2, 3, 1).reshape(d, 4 * c4),
        )
        self.fine_proj = mf.Conv(w, _vec(sd, "head.fine_proj.bias", dtype), 2, 0, patch=2)
        self.norms = [_Norm(sd, f"head.norms.{i}", dtype) for i in range(3)]
        self.projs = [mf.conv(sd, f"head.projs.{i}", dtype, bias=False) for i in range(3)]
        self.mlp_norm = _Norm(sd, "head.mlp.0", dtype)
        self.mlp1 = mf.conv(sd, "head.mlp.1", dtype)
        self.mlp2 = mf.conv(sd, "head.mlp.3", dtype)
        self.down_proj = mf.conv(sd, "head.down", dtype)
        self.out_norm = _Norm(sd, "head.out_norm", dtype)
        self.dtype = dtype

    def __call__(self, image: mx.array) -> mx.array:
        """`[1, H, W, 3]` float32 in `[0, 1]` (sides multiples of 32) -> `[1, H/8, W/8, 256]` in the run dtype."""
        x = self.embed_norm(self.embed(image.astype(self.dtype)))
        feats = []
        for i, stage in enumerate(self.stages):
            if i:
                norm, conv = self.down[i - 1]
                x = conv(norm(x))
            for block in stage:
                x = block(x)
            feats.append(x)
        fine, *coarse = feats
        h, w = coarse[0].shape[1:3]
        x = self.fine_proj(_gelu(self.stem_out(self.stem(self.stem_in(fine)))))
        for norm, proj, level in zip(self.norms, self.projs, coarse, strict=True):
            c = proj(norm(level))  # the 1 x 1 commutes with the bilinear resize: project first
            if c.shape[1:3] != (h, w):
                c = _resize(c, h, w).astype(self.dtype)
            x = x + c
        x = x + self.mlp2(_gelu(self.mlp1(self.mlp_norm(x))))
        return self.out_norm(self.down_proj(x))


def _attention(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    """`[N, H, D]` q, k, v (tokens first) -> `[N, H * D]`: scaled dot-product attention."""
    q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
    return out[0].transpose(1, 0, 2).reshape(q.shape[2], -1)


class _Ffn:
    """`ffn(dim)` on `[x, message]`: Linear, LayerNorm, GELU, Linear; the sum with `x` stays float32."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        self.fc1 = _Linear(sd, f"{p}.ffn.0", dtype)
        self.norm = _Norm(sd, f"{p}.ffn.1", dtype)
        self.fc2 = _Linear(sd, f"{p}.ffn.3", dtype)
        self.message_norm = _Norm(sd, f"{p}.message_norm", dtype)
        self.dtype = dtype

    def __call__(self, x: mx.array, message: mx.array) -> mx.array:
        """`x [N, D]` float32, the attention's output `message` (run dtype) -> `x + ffn([x, norm(message)])`."""
        y = mx.concatenate([x.astype(self.dtype), self.message_norm(message)], axis=-1)
        return x + self.fc2(_gelu(self.norm(self.fc1(y))))


class _SelfBlock:
    """Self-attention with q / k LayerNorms and rotary encoding."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        d = int(sd[f"{p}.Wqkv.weight"].shape[0]) // 3  # the checkpoint's rows are ordered (H, D, 3): q, k, v contiguous
        self.dim = d

        def order(a: np.ndarray) -> np.ndarray:
            return (
                a.reshape(HEADS, d // HEADS, 3, *a.shape[1:]).swapaxes(0, 2).swapaxes(1, 2).reshape(3 * d, *a.shape[1:])
            )

        self.w = mf.put((3 * d, d), dtype, lambda: order(mf.np64(sd[f"{p}.Wqkv.weight"])))
        self.b = mf.put((3 * d,), dtype, lambda: order(mf.np64(sd[f"{p}.Wqkv.bias"])))
        self.q_norm = _Norm(sd, f"{p}.q_norm", dtype)
        self.k_norm = _Norm(sd, f"{p}.k_norm", dtype)
        self.out = _Linear(sd, f"{p}.out_proj", dtype)
        self.ffn = _Ffn(sd, p, dtype)
        self.dtype = dtype

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        n = x.shape[0]
        d, dh = self.dim, self.dim // HEADS
        qkv = mx.addmm(self.b, x.astype(self.dtype), self.w.T)
        q, k, v = (qkv[:, i * d : (i + 1) * d].reshape(n, HEADS, dh) for i in range(3))
        q = _rotary(self.q_norm(q).reshape(n, HEADS, dh // 2, 2), cos, sin).reshape(n, HEADS, dh).astype(self.dtype)
        k = _rotary(self.k_norm(k).reshape(n, HEADS, dh // 2, 2), cos, sin).reshape(n, HEADS, dh).astype(self.dtype)
        return self.ffn(x, self.out(_attention(q, k, v)))


class _CrossBlock:
    """Symmetric cross-attention with shared q / k projections."""

    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        self.to_qk = _Linear(sd, f"{p}.to_qk", dtype)
        self.to_v = _Linear(sd, f"{p}.to_v", dtype)
        self.to_out = _Linear(sd, f"{p}.to_out", dtype)
        self.qk_norm = _Norm(sd, f"{p}.qk_norm", dtype)
        self.ffn = _Ffn(sd, p, dtype)
        self.dtype = dtype

    def __call__(self, x0: mx.array, x1: mx.array) -> tuple[mx.array, mx.array]:
        d = x0.shape[-1]
        xs = [x.astype(self.dtype) for x in (x0, x1)]
        qk = [self.qk_norm(self.to_qk(x).reshape(x.shape[0], HEADS, d // HEADS)) for x in xs]
        v = [self.to_v(x).reshape(x.shape[0], HEADS, d // HEADS) for x in xs]
        m0 = self.to_out(_attention(qk[0], qk[1], v[1]))
        m1 = self.to_out(_attention(qk[1], qk[0], v[0]))
        return self.ffn.__call__(x0, m0), self.ffn.__call__(x1, m1)


class _Layer:
    def __init__(self, sd: Mapping[str, Any], p: str, dtype: mx.Dtype) -> None:
        self.self_attn = _SelfBlock(sd, f"{p}.self_attn", dtype)
        self.cross_attn = _CrossBlock(sd, f"{p}.cross_attn", dtype)

    def __call__(self, x0: mx.array, x1: mx.array, enc0: tuple, enc1: tuple) -> tuple[mx.array, mx.array]:
        return self.cross_attn(self.self_attn(x0, *enc0), self.self_attn(x1, *enc1))


def _cell_centers(h: int, w: int, scale: tuple[float, ...]) -> mx.array:
    """`cell_centers`: normalized (x, y) `[h * w, 2]` of an h x w grid, divided by (sx, sy), in [-1, 1]."""
    y, x = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    xy = np.stack([(x + 0.5) / scale[0], (y + 0.5) / scale[1]], -1).reshape(-1, 2)
    return mx.array((xy * 2 - 1).astype(np.float32))


def _sample(feat: mx.array, h: int, w: int, pts: mx.array) -> mx.array:
    """Bilinear samples of the `[h * w, C]` feature rows at `pts` `[N, 2]` in [-1, 1] (border padding, half-pixel)."""
    x = mx.clip(((pts[:, 0] + 1) * w - 1) / 2, 0, w - 1)
    y = mx.clip(((pts[:, 1] + 1) * h - 1) / 2, 0, h - 1)
    x0, y0 = mx.floor(x), mx.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.astype(mx.int32), y0.astype(mx.int32)
    x1, y1 = mx.minimum(x0 + 1, w - 1), mx.minimum(y0 + 1, h - 1)

    def at(yi: mx.array, xi: mx.array) -> mx.array:
        return mx.take(feat, yi * w + xi, axis=0)

    return (at(y0, x0) * (1 - fx) + at(y0, x1) * fx) * (1 - fy) + (at(y1, x0) * (1 - fx) + at(y1, x1) * fx) * fy


def _threshold(ys: mx.array) -> mx.array:
    """The exact 1.5-entmax threshold `[N, 1]` of scores `[N, K]` sorted in descending order."""
    rho = mx.arange(1, ys.shape[-1] + 1).astype(mx.float32)
    mean = mx.cumsum(ys, axis=-1) / rho
    mean_sq = mx.cumsum(mx.square(ys), axis=-1) / rho
    tau = mean - mx.sqrt(mx.maximum((1 - rho * (mean_sq - mx.square(mean))) / rho, 0))
    support = (tau <= ys).sum(-1, keepdims=True)
    return mx.take_along_axis(tau, support - 1, axis=-1)


def _readout(logits: mx.array, grid: mx.array, h: int, w: int) -> tuple[mx.array, mx.array]:
    """`entmax15_window_readout`: the expected position `[N, 2]` and the mass `[N]` in the 3 x 3 window at the peak."""
    n, cells = logits.shape
    if cells > ENTMAX_K:  # the maximum and the threshold from one top-k
        part = mx.argpartition(logits, cells - ENTMAX_K, axis=-1)[:, cells - ENTMAX_K :]
        topv = mx.take_along_axis(logits, part, axis=-1)
        order = mx.argsort(-topv, axis=-1)
        topv, topi = mx.take_along_axis(topv, order, axis=-1), mx.take_along_axis(part, order, axis=-1)
        vmax, idx = topv[:, :1], topi[:, :1]
        tau = _threshold((topv - vmax) / 2)
    else:
        idx = mx.argmax(logits, axis=-1, keepdims=True)
        vmax = mx.take_along_axis(logits, idx, axis=-1)
        tau = _threshold(mx.sort((logits - vmax) / 2, axis=-1)[:, ::-1])
    y = (logits - vmax) / 2
    r = mx.arange(-WINDOW_RADIUS, WINDOW_RADIUS + 1)
    ny = (idx // w)[:, :, None] + r[:, None]  # [N, 1, 1] + [3, 1]
    nx = (idx % w)[:, :, None] + r[None, :]
    shape = (n, 2 * WINDOW_RADIUS + 1, 2 * WINDOW_RADIUS + 1)
    inside = mx.broadcast_to((ny >= 0) & (ny < h) & (nx >= 0) & (nx < w), shape).reshape(n, -1)
    nidx = mx.broadcast_to(mx.clip(ny, 0, h - 1) * w + mx.clip(nx, 0, w - 1), shape).reshape(n, -1)
    p = mx.square(mx.maximum(mx.take_along_axis(y, nidx, axis=-1) - tau, 0))
    position = (p[..., None] * mx.take(grid, nidx, axis=0)).sum(-2) / p.sum(-1, keepdims=True)
    return position, (p * inside).sum(-1)


class _Mlp:
    """`mlp(dims)`: Linear, LayerNorm, ReLU between the layers (the checkpoint's `0`, `1`, `3`, ... indices)."""

    def __init__(self, sd: Mapping[str, Any], p: str, n: int, dtype: mx.Dtype) -> None:
        self.linears = [_Linear(sd, f"{p}.{3 * i}", dtype) for i in range(n)]
        self.norms = [_Norm(sd, f"{p}.{3 * i + 1}", dtype) for i in range(n - 1)]

    def __call__(self, x: mx.array) -> mx.array:
        for i, linear in enumerate(self.linears):
            x = linear(x)
            if i < len(self.norms):
                x = mx.maximum(self.norms[i](x), 0)
        return x


class _Head:
    """The last layer's `MatchHead` (float32): where each keypoint of `i` lands in `j`, and the confidence."""

    def __init__(self, sd: Mapping[str, Any], dtype: mx.Dtype) -> None:
        self.temperature = mf.put((1,), dtype, lambda: mf.np64(sd["head.temperature"]).reshape(1))
        self.to_search = _Linear(sd, "head.to_search", dtype)
        self.matchability = _Linear(sd, "head.matchability", dtype)
        self.query = _Mlp(sd, "head.offset_head.query_encoder", 2, dtype)
        self.match = _Mlp(sd, "head.offset_head.match_encoder", 2, dtype)
        self.head = _Mlp(sd, "head.offset_head.head", 2, dtype)

    def __call__(
        self, pts: mx.array, cf_i: mx.array, cf_j: mx.array, hw_i: tuple[int, int], hw_j: tuple[int, int]
    ) -> tuple[mx.array, mx.array]:
        """Normalized keypoints `[N, 2]` of `i` -> predicted points `[N, 2]` in `j` (normalized), confidence `[N]`."""
        h, w = hw_j
        search = self.to_search(cf_j)
        search = search / mx.maximum(mx.linalg.norm(search, axis=-1, keepdims=True), _EPS)
        grid = _cell_centers(h, w, (w, h))
        out = []
        for i in range(0, pts.shape[0], QUERY_CHUNK):
            q = _sample(cf_i, *hw_i, pts[i : i + QUERY_CHUNK])
            key = self.to_search(q)
            key = key / mx.maximum(mx.linalg.norm(key, axis=-1, keepdims=True), _EPS)
            pos, mass = _readout((key @ search.T) * self.temperature, grid, h, w)
            m = _sample(cf_j, h, w, pos)
            logits = self.head(mx.concatenate([self.query(q), self.match(m)], axis=-1)).reshape(len(q), 2, BINS + 2)
            prob = mx.softmax(logits[..., : BINS + 1], axis=-1)
            delta = ((prob * mx.arange(BINS + 1)).sum(-1) / BINS - 0.5) * 2  # max_offset 1
            pos = pos + mx.stack([delta[:, 0] * 2 / w, delta[:, 1] * 2 / h], axis=-1)
            out.append((pos, mx.sigmoid(self.matchability(q))[:, 0] * mass))
        return mx.concatenate([o[0] for o in out]), mx.concatenate([o[1] for o in out])


class MlxFlexGlue:
    """The descriptor, the nine transformer layers and the sparse match head."""

    def __init__(self, sd: Mapping[str, Mapping[str, Any]], dtype: mx.Dtype) -> None:
        """Convert `split_checkpoint`'s `{"descriptor": ..., "matcher": ...}`."""
        f32 = mx.float32
        m = sd["matcher"]
        self.descriptor = MlxDescriptor(sd["descriptor"], dtype)
        self.proj = _Linear(m, "input_proj", f32)
        self.wr = mf.put((int(m["posenc.Wr.weight"].shape[0]), 2), f32, lambda: mf.np64(m["posenc.Wr.weight"]))
        n = 0
        while f"transformers.{n}.self_attn.Wqkv.weight" in m:
            n += 1
        self.layers = [_Layer(m, f"transformers.{i}", dtype) for i in range(n)]
        self.head = _Head(m, f32)

    def _encoding(self, h: int, w: int) -> tuple[mx.array, mx.array]:
        """The positional encoding's (cos, sin) `[h * w, 1, D / 2]` of the cell centres (`scale = max(h, w)`)."""
        angle = _cell_centers(h, w, (max(h, w),) * 2) @ self.wr.T
        return mx.cos(angle)[:, None], mx.sin(angle)[:, None]

    def decode(self, f0: mx.array, f1: mx.array) -> tuple[mx.array, mx.array]:
        """Both feature maps `[1, h, w, C]` -> the cross features `[h * w, D]` (float32)."""
        enc = [self._encoding(*f.shape[1:3]) for f in (f0, f1)]
        x0, x1 = (self.proj(f.reshape(-1, f.shape[-1]).astype(mx.float32)) for f in (f0, f1))
        for layer in self.layers:
            x0, x1 = layer(x0, x1, *enc)
        return x0, x1

    def match(  # noqa: PLR0913, PLR0917 - the pair's two images and `Matcher.match`'s arguments
        self,
        cf: tuple[mx.array, mx.array],
        hw: Sequence[tuple[int, int]],
        kpts: Sequence[np.ndarray],
        sizes: Sequence[np.ndarray],
        threshold: float,
        max_distance_px: float,
        stride: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """`Matcher.match`'s index pairs `[M, 2]` (int64) and scores `[M]` from the two images' cross features.

        `kpts` are the keypoints in input pixels (corner origin), `sizes` the `(w, h)` of the inputs, `hw` the feature
        maps' sizes.
        """
        if not all(len(k) for k in kpts):
            return np.zeros((0, 2), np.int64), np.zeros(0, np.float32)
        size = [mx.array(s) for s in sizes]
        resized = [mx.array(np.array([stride * w, stride * h], np.float32)) for h, w in hw]
        k = [mx.array(a) for a in kpts]
        p2d, conf = [], []
        for i, j in ((0, 1), (1, 0)):
            p, c = self.head(k[i] / size[i] * 2 - 1, cf[i], cf[j], hw[i], hw[j])
            p2d.append((p + 1) / 2 * size[j] * (resized[j] / size[j]))  # upstream `to_resized`
            conf.append(c)
        kr = [k[i] * (resized[i] / size[i]) for i in (0, 1)]

        def inside(pts: mx.array, extent: mx.array) -> mx.array:
            return ((pts > 0) & (pts < extent)).all(-1)

        valid = [inside(kr[i], resized[i]) & inside(p2d[i], resized[1 - i]) for i in (0, 1)]
        c0, c1 = resized[0] / 2, resized[1] / 2  # centred on each image for float32 precision
        x = mx.concatenate([p2d[0] - c1, kr[0] - c0], axis=-1)
        y = mx.concatenate([kr[1] - c1, p2d[1] - c0], axis=-1)
        xa = mx.concatenate([-2 * x, mx.square(x).sum(-1, keepdims=True), mx.ones((x.shape[0], 1))], axis=-1)
        ya = mx.concatenate([y, mx.ones((y.shape[0], 1)), mx.square(y).sum(-1, keepdims=True)], axis=-1)
        dist = xa @ ya.T
        m0, m1 = (mx.argmin(dist, axis=a).astype(mx.int32) for a in (1, 0))
        m0 = mx.where(mx.arange(m0.shape[0]) == m1[m0], m0, -1)
        take = mx.maximum(m0, 0)
        dist0 = 0.5 * (mx.linalg.norm(p2d[0] - kr[1][take], axis=-1) + mx.linalg.norm(kr[0] - p2d[1][take], axis=-1))
        scores = mx.sqrt(conf[0] * conf[1][take])
        keep = (m0 > -1) & (scores >= threshold) & valid[0] & valid[1][take] & (dist0 < max_distance_px)
        mx.eval(m0, scores, keep)
        idx = np.flatnonzero(np.asarray(keep))
        return np.stack([idx, np.asarray(m0)[idx]], -1).astype(np.int64), np.asarray(scores)[idx]
