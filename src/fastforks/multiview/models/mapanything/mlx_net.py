"""MapAnything on Apple MLX, written in `mlx.core` operations: `MlxMapAnything(sd, dtype)(images)`.

The maths of `MapAnything.forward` (images only) and the postprocessing of `infer`, on all views of one scene, built
from the state dict:

- the DINOv2 ViT-g/14 encoder (24 blocks, SwiGLU, no registers, no final norm): the patch embedding one matmul, the
  position table interpolated on the host (bicubic, as DINOv2) once per grid size, LayerScale folded into the
  projections, the stream and the GEMMs in the run dtype;
- the fusion LayerNorm on the patch tokens (float32), the class token behind them, the first view's tokens tagged
  with `view_pos_table[0]`, the scale token behind all views;
- the 16 info-sharing blocks (even: all views and the scale token in one sequence, odd: each view alone), the GEMMs in
  the run dtype, the residual stream and the LayerScale products in float32 (upstream runs them under bf16 autocast);
  the norm after blocks 8, 12 and 16 (0-based 7, 11, 15) gives the heads' input;
- the DPT dense head on the encoder features and those three layers, one view at a time: the reassemble branches (1 x 1
  convs, transposed convs as one matmul and a pixel shuffle, a stride-2 conv), the fusion blocks (ReLU'd residual
  units, the 1 x 1 output conv before the bilinear resize it commutes with), the regressor's convs and the last 1 x 1
  conv as a float32 matmul;
- the pose head (float32): per-pixel 1 x 1 residual convs, the mean over the pixels, two linears, translation and
  unit quaternion; the scale head (float32): an MLP on the scale token, `exp`;
- the geometry of upstream's `infer` in float32: rays, points, metric scale, depth, the non-ambiguity mask combined
  with the depth / normal edge mask, confidence, intrinsics from the rays (least squares) and the camera poses.

The image mean and standard deviation are folded into the first step; the caller resizes the views to the network
size (multiples of 14).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_flow as mf
from fastforks.shared.cspnext.mlx_net import stepped, steps
from fastforks.shared.depth_anything_v2 import mlx_sd as sdh
from fastforks.shared.mlx_vit import Stepped, attention, dinov2_table, patches

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fastforks.shared.mlx_flow import Conv

__all__ = ["LAYOUT", "SOURCES", "MlxMapAnything"]

LAYOUT = "mapanything-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__))

PATCH = 14
HEADS = 24  # encoder and info sharing: 24 heads of 64
EPS = 1e-6
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # DINOv2 input normalisation
INTERMEDIATE = (7, 11)  # 0-based info-sharing blocks whose normed output feeds the DPT (and the last one)
GRID = 37  # the position table's side (518 / 14)
OFFSET = 0.1  # DINOv2's `interpolate_offset`
FRAMES = 1  # views per dense-head chunk
TABLES = 16  # tables kept (several per grid size, least recently used dropped)
EDGE_NORMAL = math.radians(5.0)  # upstream `infer()`'s defaults
EDGE_DEPTH_RTOL = 0.03
HIGH_RES = 1_000_000  # above this many pixels upstream recovers the intrinsics from 5 rays


# weights ---------------------------------------------------------------------------------------------------------


def _blocks(sd: Mapping[str, Any], prefix: str, dt: mx.Dtype, *, fold: bool) -> dict[str, mx.array]:
    """The SwiGLU blocks `prefix.<i>` of `sd` as `blocks.<i>.*` (`mlx_vit`'s layout), linear weights `[in, out]`.

    `fold`: LayerScale folded into the projections (`proj`, `w3`); otherwise `ls1` / `ls2` stay float32 vectors.
    """
    out: dict[str, mx.array] = {}
    i = 0
    while f"{prefix}.{i}.norm1.weight" in sd:
        b, o = f"{prefix}.{i}.", f"blocks.{i}."
        c = int(sd[f"{b}norm1.weight"].shape[0])
        hidden = int(sd[f"{b}mlp.w3.weight"].shape[1])

        def take(k: str, b: str = b) -> np.ndarray:
            return mf.np64(sd[b + k])

        for name in ("norm1", "norm2"):
            for kind in ("weight", "bias"):
                out[f"{o}{name}.{kind}"] = mf.put((c,), dt, lambda k=f"{name}.{kind}", take=take: take(k))
        for dst, src, shape, ls in (
            ("qkv", "attn.qkv", (c, 3 * c), None),
            ("proj", "attn.proj", (c, c), "ls1"),
            ("w12", "mlp.w12", (c, 2 * hidden), None),
            ("w3", "mlp.w3", (hidden, c), "ls2"),
        ):

            def scaled(k: str, s: str, ls: str | None, take: Callable[[str], np.ndarray] = take) -> np.ndarray:
                w = take(f"{s}.{k}")
                if not (fold and ls is not None):
                    return w
                g = take(f"{ls}.gamma")
                return w * g[:, None] if w.ndim == 2 else w * g  # noqa: PLR2004 - weight rows = output channels

            out[f"{o}{dst}.weight"] = mf.put(shape, dt, lambda s=src, ls=ls, f=scaled: f("weight", s, ls).T)
            out[f"{o}{dst}.bias"] = mf.put((shape[1],), dt, lambda s=src, ls=ls, f=scaled: f("bias", s, ls))
        if not fold:
            for n in ("ls1", "ls2"):  # float32: multiplies the float32 stream
                out[f"{o}{n}"] = mf.put((c,), mx.float32, lambda n=n, take=take: take(f"{n}.gamma"))
        i += 1
    return out


def _one(weights: dict[str, mx.array], i: int) -> dict[str, mx.array]:
    """Block `i` of `_blocks` as `blocks.0.*` (one compiled function for every block)."""
    k = f"blocks.{i}."
    return {"blocks.0." + n[len(k) :]: v for n, v in weights.items() if n.startswith(k)}


def _blk(w: dict[str, mx.array], x: mx.array) -> mx.array:
    """One info-sharing block on the float32 tokens `x` `[B, N, C]` with the weights `w` (`blocks.0.*`).

    The GEMMs run in the weights' dtype, the residual stream and the LayerScale products in float32.
    """
    p = "blocks.0."
    dt = w[p + "qkv.weight"].dtype
    h = auto_layer_norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"], EPS).astype(dt)
    h = attention(mx.addmm(w[p + "qkv.bias"], h, w[p + "qkv.weight"]), HEADS)
    h = mx.addmm(w[p + "proj.bias"], h, w[p + "proj.weight"]).astype(x.dtype)
    x = x + h * w[p + "ls1"]
    h = auto_layer_norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"], EPS).astype(dt)
    x1, x2 = mx.split(mx.addmm(w[p + "w12.bias"], h, w[p + "w12.weight"]), 2, axis=-1)
    h = mx.addmm(w[p + "w3.bias"], x1 * mx.sigmoid(x1) * x2, w[p + "w3.weight"]).astype(x.dtype)
    return x + h * w[p + "ls2"]


class _Info:
    """The info-sharing blocks, each one compiled function call, one in flight (`mlx_vit.Stepped`'s scheme)."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert `info_sharing.*` and the scale token."""
        p = "info_sharing"
        w = _blocks(sd, f"{p}.self_attention_blocks", dt, fold=False)
        self.weights = [_one(w, i) for i in range(len(w) // 14)]
        c = int(sd[f"{p}.norm.weight"].shape[0])
        self.norm_w = mf.put((c,), mx.float32, lambda: mf.np64(sd[f"{p}.norm.weight"]))
        self.norm_b = mf.put((c,), mx.float32, lambda: mf.np64(sd[f"{p}.norm.bias"]))
        self.view_pos = mf.put((c,), mx.float32, lambda: mf.np64(sd[f"{p}.view_pos_table"])[0])
        self.scale_token = mf.put((c,), mx.float32, lambda: mf.np64(sd["scale_token"]))
        self.fn = mx.compile(_blk)
        self.dt = dt

    def tokens(self, feats: mx.array, cls: mx.array) -> mx.array:
        """Fused patch features `[V, N, C]` and class tokens `[V, C]` (float32) -> `[1, V (N + 1) + 1, C]`."""
        v, n, c = feats.shape
        t = mx.concatenate([feats, cls[:, None]], axis=1)
        t = mx.concatenate([t[:1] + self.view_pos, t[1:]]) if v > 1 else t + self.view_pos
        return mx.concatenate([t.reshape(1, v * (n + 1), c), self.scale_token.reshape(1, 1, c)], axis=1)

    def __call__(self, x: mx.array, v: int, n: int) -> tuple[list[mx.array], mx.array, mx.array]:
        """The tokens `x` -> (the intermediate layers, the last layer, the scale token).

        The normed layers are `[V, N, C]`: the intermediate ones in the run dtype, the last in float32, with the
        final scale token `[C]` (float32).
        """
        prev = None
        layers: list[mx.array] = []
        depth = len(self.weights)
        scale_tok = x[0, -1]
        for i, w in enumerate(self.weights):
            if i % 2 == 0:  # global: all views and the scale token
                x = self.fn(w, x)
            else:  # per view: the scale token sits out
                y = self.fn(w, x[:, :-1].reshape(v, n + 1, -1))
                x = mx.concatenate([y.reshape(1, v * (n + 1), -1), x[:, -1:]], axis=1)
            mx.async_eval(x)
            if prev is not None:
                mx.eval(prev)
            prev = x
            if i in INTERMEDIATE or i == depth - 1:
                nm = auto_layer_norm(x, self.norm_w, self.norm_b, EPS)
                pt = nm[0, :-1].reshape(v, n + 1, -1)[:, :n]
                layers.append(pt if i == depth - 1 else pt.astype(self.dt))
                if i == depth - 1:
                    scale_tok = nm[0, -1]
                mx.async_eval(layers[-1], scale_tok)
        mx.eval(prev)
        return layers[:-1], layers[-1], scale_tok


# network pieces ------------------------------------------------------------------------------------------------


class _Up:
    """`ConvTranspose2d(kernel=stride)` of NHWC maps: one matmul to `[k, k, out]` per pixel and a pixel shuffle."""

    def __init__(self, sd: Mapping[str, Any], name: str, dt: mx.Dtype) -> None:
        """Convert `name`'s `[in, out, k, k]` weight."""
        i, o, k, _ = (int(n) for n in sd[f"{name}.weight"].shape)
        self.k = k
        self.w = mf.put((i, k * k * o), dt, lambda: mf.np64(sd[f"{name}.weight"]).transpose(0, 2, 3, 1).reshape(i, -1))
        self.b = mf.put((k * k * o,), dt, lambda: np.tile(mf.np64(sd[f"{name}.bias"]), k * k))

    def __call__(self, x: mx.array) -> mx.array:
        """`[N, H, W, in]` -> `[N, k H, k W, out]`."""
        n, h, w, _ = x.shape
        k = self.k
        y = mx.addmm(self.b, x.reshape(-1, x.shape[-1]), self.w)
        return y.reshape(n, h, w, k, k, -1).transpose(0, 1, 3, 2, 4, 5).reshape(n, h * k, w * k, -1)


def _rcu(c1: Conv, c2: Conv, x: mx.array) -> mx.array:
    """`ResidualConvUnit`: `conv2(relu(conv1(relu(x)))) + x`."""
    return c2(mf.relu(c1(mf.relu(x)))) + x


class _Dpt:
    """The DPT dense head: the 4 feature maps `[V, N, C]` -> the raw 6-channel prediction `[V, H, W, 6]` (float32)."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert `dense_head.*`."""
        p = "dense_head.0"
        ip = f"{p}.input_process"
        self.proj = [mf.conv(sd, f"{ip}.{i}.0.0", dt) for i in range(4)]
        self.up = [_Up(sd, f"{ip}.{i}.0.1", dt) for i in (0, 1)]
        self.down = mf.conv(sd, f"{ip}.3.0.1", dt, stride=2, padding=1)
        self.rn = [mf.conv(sd, f"{ip}.{i}.1", dt, bias=False) for i in range(4)]
        self.units: list[list[tuple[Conv, Conv] | None]] = []
        self.outs = []
        for i in range(4):
            r = f"{p}.scratch.refinenet{i + 1}"
            self.units.append(
                [
                    (mf.conv(sd, f"{r}.resConfUnit{u}.conv1", dt), mf.conv(sd, f"{r}.resConfUnit{u}.conv2", dt))
                    if f"{r}.resConfUnit{u}.conv1.weight" in sd
                    else None
                    for u in (1, 2)
                ]
            )
            self.outs.append(mf.conv(sd, f"{r}.out_conv", dt))
        self.conv1 = mf.conv(sd, "dense_head.1.conv1", dt)
        self.conv2 = mf.conv(sd, "dense_head.1.conv2.0", dt)
        f32 = mx.float32  # the last 1 x 1 conv: float32
        k = int(sd["dense_head.1.conv2.2.weight"].shape[0])
        c = int(sd["dense_head.1.conv2.2.weight"].shape[1])
        self.w3 = mf.put((c, k), f32, lambda: mf.np64(sd["dense_head.1.conv2.2.weight"])[:, :, 0, 0].T)
        self.b3 = mf.put((k,), f32, lambda: mf.np64(sd["dense_head.1.conv2.2.bias"]))
        self.maps = stepped(self._maps)
        self.fuse = stepped(self._fuse)
        self.tail = stepped(self._tail)

    def _maps(self, toks: list[mx.array], gh: int, gw: int) -> list[mx.array]:
        """The 4 layers' tokens `[S, gh gw, C]` -> their resized maps through `input_process.<i>.1`."""
        maps = []
        for i, t in enumerate(toks):
            x = self.proj[i](t.reshape(t.shape[0], gh, gw, -1))
            if i < len(self.up):
                x = self.up[i](x)
            elif i == len(self.proj) - 1:
                x = self.down(x)
            maps.append(self.rn[i](x))
        return maps

    def _block(self, i: int, x: mx.array | None, skip: mx.array) -> mx.array:
        """`refinenet<i + 1>(x, skip)`: (`x` None: the coarsest block, `skip` its only input), twice the size."""
        u1, u2 = self.units[i]
        out = skip if x is None or u1 is None else x + _rcu(*u1, skip)
        assert u2 is not None  # noqa: S101 - every block has its second unit
        out = self.outs[i](_rcu(*u2, out))  # the 1 x 1 conv commutes with the resize
        return sdh.bilinear(out, 2 * out.shape[1], 2 * out.shape[2], align=True)

    def _fuse(self, rn: list[mx.array]) -> mx.array:
        """The fusion path -> `[S, 8 gh, 8 gw, 256]` (the coarsest output cropped to the next map's size)."""
        x = self._block(3, None, rn[3])[:, : rn[2].shape[1], : rn[2].shape[2]]
        x = self._block(2, x, rn[2])
        x = self._block(1, x, rn[1])
        return self._block(0, x, rn[0])

    def _tail(self, x: mx.array, h: int, w: int) -> mx.array:
        """The fused features -> the regressor at `h x w` (bilinear, align_corners): `[S, h, w, 6]` float32."""
        y = sdh.bilinear(self.conv1(x), h, w, align=True)
        y = mf.relu(self.conv2(y)).astype(mx.float32)
        n = y.shape[0]
        return mx.addmm(self.b3, y.reshape(-1, y.shape[-1]), self.w3).reshape(n, h, w, -1)

    def __call__(self, toks: list[mx.array], gh: int, gw: int, h: int, w: int) -> mx.array:
        """Tokens of the 4 layers of a chunk of views -> `[S, h, w, 6]`."""
        return self.tail(self.fuse(self.maps(toks, gh, gw)), h, w)


class _Pose:
    """`PoseHead` (float32): the last layer's patch tokens `[V, N, C]` -> translation `[V, 3]`, quaternion `[V, 4]`."""

    def __init__(self, sd: Mapping[str, Any]) -> None:
        """Convert `pose_head.*`."""
        f32 = mx.float32

        def linear(name: str) -> tuple[mx.array, mx.array]:
            o, i = (int(n) for n in sd[f"{name}.weight"].shape[:2])
            return (
                mf.put((i, o), f32, lambda: mf.np64(sd[f"{name}.weight"]).reshape(o, i).T),
                mf.put((o,), f32, lambda: mf.np64(sd[f"{name}.bias"])),
            )

        self.proj = linear("pose_head.proj")
        self.res = [[linear(f"pose_head.res_conv.{b}.res_conv{j}") for j in (1, 2, 3)] for b in (0, 1)]
        self.mlps = [linear("pose_head.more_mlps.0"), linear("pose_head.more_mlps.2")]
        self.fc_t, self.fc_rot = linear("pose_head.fc_t"), linear("pose_head.fc_rot")

    def __call__(self, tokens: mx.array) -> tuple[mx.array, mx.array]:
        """Float32 patch tokens `[V, N, C]` -> (translation, quaternion (x, y, z, w))."""
        v, n, c = tokens.shape
        x = mx.addmm(self.proj[1], tokens.reshape(-1, c), self.proj[0])
        for blk in self.res:
            h = x
            for w, b in blk:
                h = mf.relu(mx.addmm(b, h, w))
            x = x + h
        x = x.reshape(v, n, -1).mean(axis=1)
        for w, b in self.mlps:
            x = mf.relu(mx.addmm(b, x, w))
        q = mx.addmm(self.fc_rot[1], x, self.fc_rot[0])
        return mx.addmm(self.fc_t[1], x, self.fc_t[0]), q / mx.maximum(
            mx.sqrt(mx.sum(q * q, axis=1, keepdims=True)), 1e-8
        )


class _Scale:
    """`ScaleHead` (float32): the scale token `[C]` -> the metric scale (one value)."""

    def __init__(self, sd: Mapping[str, Any]) -> None:
        """Convert `scale_head.*`."""
        f32 = mx.float32

        def linear(name: str) -> tuple[mx.array, mx.array]:
            o, i = (int(n) for n in sd[f"{name}.weight"].shape)
            return (
                mf.put((i, o), f32, lambda: mf.np64(sd[f"{name}.weight"]).T),
                mf.put((o,), f32, lambda: mf.np64(sd[f"{name}.bias"])),
            )

        self.proj = linear("scale_head.proj")
        self.mlps = [linear("scale_head.mlp.0.0"), linear("scale_head.mlp.1.0")]
        self.out = linear("scale_head.output_proj")

    def __call__(self, tok: mx.array) -> mx.array:
        """`[C]` -> `[1]`."""
        x = mx.addmm(self.proj[1], tok[None], self.proj[0])
        for w, b in self.mlps:
            x = mf.relu(mx.addmm(b, x, w))
        return mx.maximum(mx.exp(mx.addmm(self.out[1], x, self.out[0]))[0], 1e-8)


# geometry --------------------------------------------------------------------------------------------------------


def _quat_to_rot(q: mx.array) -> mx.array:
    """Quaternions (x, y, z, w) `[V, 4]` -> rotation matrices `[V, 3, 3]` (upstream `quaternion_to_rotation_matrix`)."""
    q = q / mx.sqrt(mx.sum(q * q, axis=1, keepdims=True))
    x, y, z, w = (q[:, i] for i in range(4))
    rows = [
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ]  # fmt: skip
    return mx.stack(rows, axis=1).reshape(-1, 3, 3)


def _shift(x: mx.array, dy: int, dx: int) -> mx.array:
    """`x` `[N, H + 2, W + 2, ...]` (padded) -> the `[N, H, W, ...]` window shifted by (dy, dx) in {-1, 0, 1}."""
    h, w = x.shape[1] - 2, x.shape[2] - 2
    return x[:, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]


def _pad(x: mx.array, mode: str = "constant") -> mx.array:
    """One pixel around the two spatial axes of `[N, H, W, ...]`."""
    return mx.pad(x, [(0, 0), (1, 1), (1, 1)] + [(0, 0)] * (x.ndim - 3), mode=mode)


def _unit(v: mx.array) -> mx.array:
    return v / (mx.sqrt(mx.sum(v * v, axis=-1, keepdims=True)) + 1e-12)


def _cross(a: mx.array, b: mx.array) -> mx.array:
    return mx.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def _pool3(x: mx.array) -> mx.array:
    """3 x 3 / stride-1 max pool of `[N, H, W]` (`-inf` padding; NaN propagates)."""
    h, w = x.shape[1:]
    p = mx.pad(x, [(0, 0), (1, 1), (1, 1)], constant_values=-math.inf)
    out = p[:, 0:h, 0:w]
    for dy in range(3):
        for dx in range(3):
            out = mx.maximum(out, p[:, dy : dy + h, dx : dx + w])
    return out


def edge_mask(pts: mx.array, depth: mx.array, mask: mx.array) -> mx.array:
    """Not-an-edge mask: points `[N, H, W, 3]`, z depth `[N, H, W]`, mask `[N, H, W]` bool -> `[N, H, W]` bool.

    Upstream `~(depth_edge(depth, 0.03, mask) & normals_edge(points_to_normals(pts, mask), 5 deg))` (MoGe utils).
    """
    p = _pad(pts)  # zero padding
    mp = _pad(mask.astype(mx.float32)) > 0.5  # noqa: PLR2004 - False padding
    c = _shift(p, 0, 0)
    up, left, down, right = (_shift(p, -1, 0) - c, _shift(p, 0, -1) - c, _shift(p, 1, 0) - c, _shift(p, 0, 1) - c)
    mc = _shift(mp, 0, 0)
    mu, ml, md, mr = _shift(mp, -1, 0), _shift(mp, 0, -1), _shift(mp, 1, 0), _shift(mp, 0, 1)
    normal = mx.zeros_like(pts)
    nmask = mx.zeros_like(mask)
    for a, b, va in ((up, left, mu & ml), (left, down, ml & md), (down, right, md & mr), (right, up, mr & mu)):
        vm = va & mc
        normal = normal + _unit(_cross(a, b)) * vm[..., None]
        nmask = nmask | vm
    normal = mx.where(nmask[..., None], _unit(normal), 0.0)
    # normals_edge: replicate padding; upstream's mask window is transposed relative to the normal window
    n = _unit(normal)
    npad = _pad(n, "edge")
    mpad = _pad(nmask.astype(mx.float32), "edge") > 0.5  # noqa: PLR2004
    ang = mx.full(depth.shape, -math.inf, dtype=depth.dtype)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            dot = mx.sum(n * _shift(npad, a, b), axis=-1)
            ang = mx.maximum(ang, mx.where(_shift(mpad, b, a), mx.arccos(dot), 0.0))  # NaN propagates (np.max)
    ang = mx.where(mx.isnan(ang), -math.inf, ang)
    normal_edges = _pool3(ang) > EDGE_NORMAL
    diff = _pool3(mx.where(mask, depth, -math.inf)) + _pool3(mx.where(mask, -depth, -math.inf))
    return ~((diff / depth > EDGE_DEPTH_RTOL) & normal_edges)


def _geometry(
    o: mx.array, rot: mx.array, trans: mx.array, scale: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """The raw prediction `[N, H, W, 6]` and the pose of those views -> the maps.

    Returns (depth `[N, H, W]`, confidence, mask as 0 / 1 float32, world points `[N, H, W, 3]`, the sampled unit
    rays for `_intrinsics`).
    """
    n, h, w, _ = o.shape
    rays = o[..., :3]
    rays = rays / mx.maximum(mx.sqrt(mx.sum(rays * rays, axis=-1, keepdims=True)), 1e-8)
    pts_cam = rays * mx.exp(o[..., 3:4])
    pts = (pts_cam.reshape(n, h * w, 3) @ rot.transpose(0, 2, 1)).reshape(n, h, w, 3) + trans[:, None, None]
    pts, pts_cam = pts * scale, pts_cam * scale
    depth = pts_cam[..., 2]
    mask = mx.sigmoid(o[..., 5]) > 0.5  # noqa: PLR2004 - upstream's threshold on the non-ambiguity probability
    mask = mask & edge_mask(pts, depth, mask)
    return depth, 1 + mx.exp(o[..., 4]), mask.astype(mx.float32), pts, _samples(rays)


def _samples(rays: mx.array) -> mx.array:
    """The unit rays `[N, H, W, 3]` at the pixels `_intrinsics` reads: `[N, M, 3]`."""
    n, h, w, _ = rays.shape
    if h * w > HIGH_RES:
        ch, cw = h // 2, w // 2
        qw, tw, qh, th = w // 4, 3 * w // 4, h // 4, 3 * h // 4
        return mx.stack([rays[:, ch, cw], rays[:, ch, qw], rays[:, ch, tw], rays[:, qh, cw], rays[:, th, cw]], axis=1)
    return rays[:, :: max(1, h // 50), :: max(1, w // 50)].reshape(n, -1, 3)


def _intrinsics(s: mx.array, h: int, w: int) -> mx.array:
    """Pinhole intrinsics `[V, 3, 3]` from the sampled unit rays `s` `[V, M, 3]` of `h x w` maps.

    Upstream `recover_pinhole_intrinsics_from_ray_directions`: least squares `x = cx + fx dx/dz` on a ~50 x 50 pixel
    grid, or a 5-ray estimate above 1e6 pixels; pixel centres at integer coordinates.
    """
    v = s.shape[0]
    if h * w > HIGH_RES:
        ch, cw = h // 2, w // 2
        qw, tw, qh, th = w // 4, 3 * w // 4, h // 4, 3 * h // 4
        r = s / s[..., 2:3]
        c, rqw, rtw, rqh, rth = (r[:, i] for i in range(5))
        fx = ((qw - cw) / (rqw[:, 0] - c[:, 0]) + (tw - cw) / (rtw[:, 0] - c[:, 0])) / 2
        fy = ((qh - ch) / (rqh[:, 1] - c[:, 1]) + (th - ch) / (rth[:, 1] - c[:, 1])) / 2
        cx, cy = cw - fx * c[:, 0], ch - fy * c[:, 1]
    else:
        hi, wi = np.arange(0, h, max(1, h // 50)), np.arange(0, w, max(1, w // 50))
        xs = mx.array(np.tile(wi, len(hi)).astype(np.float32))[None]
        ys = mx.array(np.repeat(hi, len(wi)).astype(np.float32))[None]
        m = float(s.shape[1])

        def solve(ratio: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
            """Least squares `b = c + f * ratio` -> (c, f): the 2 x 2 normal equations in closed form."""
            m01, m11 = mx.sum(ratio, axis=1), mx.sum(ratio * ratio, axis=1)
            r0, r1 = mx.sum(b, axis=1), mx.sum(ratio * b, axis=1)
            det = m * m11 - m01 * m01
            return (m11 * r0 - m01 * r1) / det, (m * r1 - m01 * r0) / det

        cx, fx = solve(s[..., 0] / s[..., 2], xs)
        cy, fy = solve(s[..., 1] / s[..., 2], ys)
    zero, one = mx.zeros((v,)), mx.ones((v,))
    return mx.stack([fx, zero, cx, zero, fy, cy, zero, zero, one], axis=1).reshape(v, 3, 3)


# network ---------------------------------------------------------------------------------------------------------


class MlxMapAnything:
    """MapAnything from the state dict `sd` in `dtype` (the name); `__call__`: the views of one scene."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        p = "encoder.model"
        c = int(sd[f"{p}.cls_token"].shape[-1])

        def take(k: str) -> np.ndarray:
            return mf.np64(sd[k])

        rows = int(sd[f"{p}.pos_embed"].shape[1]) - 1
        self.patch_w = mf.put(
            (PATCH * PATCH * 3, c),
            dt,
            lambda: take(f"{p}.patch_embed.proj.weight").transpose(2, 3, 1, 0).reshape(-1, c),
        )
        self.patch_b = mf.put((c,), f32, lambda: take(f"{p}.patch_embed.proj.bias"))  # added to the position table
        self.pos_cls = mf.put((1, c), f32, lambda: take(f"{p}.pos_embed")[0, :1] + take(f"{p}.cls_token")[0])
        self.pos_grid = mf.put((rows, c), f32, lambda: take(f"{p}.pos_embed")[0, 1:])
        self.fusion_w = mf.put((c,), f32, lambda: take("fusion_norm_layer.weight"))
        self.fusion_b = mf.put((c,), f32, lambda: take("fusion_norm_layer.bias"))
        self.enc = Stepped(_blocks(sd, f"{p}.blocks", dt, fold=True), 24, HEADS, EPS)
        self.info = _Info(sd, dt)
        self.dpt = _Dpt(sd, dt)
        self.pose = _Pose(sd)
        self.scale = _Scale(sd)
        self.mean = mx.array(MEAN, f32).reshape(1, 3, 1, 1)
        self.std = mx.array(STD, f32).reshape(1, 3, 1, 1)
        self.geometry = stepped(_geometry)
        self._tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    # host tables (cached per size, least recently used dropped) -------------------------------------------------

    def _table(self, gh: int, gw: int) -> mx.array:
        """`[1 + gh gw, C]` in the run dtype: row 0 = class token + its position, the rest = positions + patch bias."""
        key = (gh, gw)
        if (t := self._tables.get(key)) is None:
            host = dinov2_table(
                np.array(self.pos_cls), np.array(self.pos_grid), np.array(self.patch_b), gh, gw, OFFSET
            )  # float32, as the torch runners' interpolation
            t = self._tables[key] = mx.array(np.asarray(host, dtype=np.float32)).astype(self.dtype)
            mx.eval(t)
            while len(self._tables) > TABLES:
                self._tables.popitem(last=False)
        self._tables.move_to_end(key)
        return t

    # steps -----------------------------------------------------------------------------------------------------

    def _embed(self, x: mx.array, gh: int, gw: int) -> mx.array:
        """Views `[V, 3, H, W]` in `[0, 1]` -> the encoder's tokens `[V, 1 + N, C]` in the run dtype."""
        table = self._table(gh, gw)
        x = ((x - self.mean) / self.std).astype(self.dtype)
        t = patches(x, PATCH) @ self.patch_w + table[1:]
        return mx.concatenate([mx.broadcast_to(table[:1], (x.shape[0], 1, t.shape[-1])), t], axis=1)

    def _run(self, images: mx.array) -> dict[str, mx.array]:
        v, _, h, w = images.shape
        gh, gw = h // PATCH, w // PATCH
        n = gh * gw
        t, _ = self.enc(self._embed(images, gh, gw))
        cls = t[:, 0].astype(mx.float32)
        feats = auto_layer_norm(t[:, 1:].astype(mx.float32), self.fusion_w, self.fusion_b, EPS)
        del t
        mx.async_eval(feats, cls)
        mid, final, scale_tok = self.info(self.info.tokens(feats, cls), v, n)
        toks = [feats.astype(self.dtype), *mid, final.astype(self.dtype)]
        del feats, cls
        trans, quat = self.pose(final)
        scale = self.scale(scale_tok)
        rot = _quat_to_rot(quat)
        mx.eval(trans, rot, scale, *toks)
        del final
        parts = []
        for c0 in range(0, v, FRAMES):
            o = self.dpt([x[c0 : c0 + FRAMES] for x in toks], gh, gw, h, w)
            parts.append(self.geometry(o, rot[c0 : c0 + FRAMES], trans[c0 : c0 + FRAMES], scale))
        del toks
        depth, conf, mask, pts, samples = (mx.concatenate(x) if len(x) > 1 else x[0] for x in zip(*parts, strict=True))
        c2w = mx.concatenate(
            [
                mx.concatenate([rot, (trans * scale)[:, :, None]], axis=2),
                mx.broadcast_to(mx.array([0.0, 0.0, 0.0, 1.0]).reshape(1, 1, 4), (v, 1, 4)),
            ],
            axis=1,
        )
        out = {
            "depth": depth,
            "confidence": conf,
            "mask": mask,
            "world_points": pts,
            "intrinsics": _intrinsics(samples, h, w),
            "cam_to_world": c2w,
            "metric_scale": mx.broadcast_to(scale.reshape(1), (v,)),
        }
        mx.eval(out)
        return out

    def __call__(self, images: mx.array) -> dict[str, mx.array]:
        """Views `[V, 3, H, W]` float32 in `[0, 1]` (H, W multiples of 14) -> the maps of the runner, evaluated.

        `depth`, `confidence`, `mask` (0 / 1) `[V, H, W]`, `world_points` `[V, H, W, 3]`, `intrinsics` `[V, 3, 3]`,
        `cam_to_world` `[V, 4, 4]`, `metric_scale` `[V]`.
        """
        mf.options(half_wino_f32=self.dtype == mx.float16)
        return steps(self._run, images)
