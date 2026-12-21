"""Pi3X on Apple MLX, written in `mlx.core` operations: `MlxPi3X(sd, dtype)(images)` (RGB only, no priors).

Pi3X is Pi3's network (DINOv2 ViT-L/14 with 4 registers, 36 alternating frame / global blocks, point / confidence /
camera decoders and camera head: all of it `pi3`'s `MlxPi3`, which this class extends) with two changes:

- the point and confidence heads are MoGe's `ConvHead`s instead of a linear layer and a pixel shuffle (float32): three
  levels of a transposed convolution (kernel = stride = 2: one matmul and a depth-to-space), a replicate-padded 3x3
  convolution and two residual blocks (GroupNorm, ReLU, 3x3 convolution twice); the view-plane uv map of each level
  enters as an outer sum of its two axes (a matmul of the uv channels of the input is linear in row and column); a
  bilinear resize to the image size, the uv channels, the output blocks (3x3 convolution, ReLU, 1x1 convolution; the
  two point blocks as one convolution). The heavy last stage runs a view or two at a time;
- the metric decoder: one learned token cross-attends to all tokens of all views through 5 cross-only blocks (queries
  from the token, keys and values from the LayerNormed tokens, 2D RoPE on the keys: the token itself sits at position
  0, which rotates by nothing); a linear layer and `exp` give the scale that multiplies points, local points and the
  camera translations.

Everything else is `mlx_net` of Pi3. The conv heads, the camera head and the metric branch run in float32 (as upstream),
whatever the run dtype.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.multiview.models.pi3 import mlx_net as pi3
from fastforks.shared import mlx_flow as mf
from fastforks.shared import mlx_resize, mlx_vggt
from fastforks.shared import mlx_vit as vit
from fastforks.shared.depth_anything_v2 import mlx_sd as sdh

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["LAYOUT", "SOURCES", "MlxPi3X"]

LAYOUT = "pi3x-mlx-1"
SOURCES = (Path(__file__), Path(pi3.__file__), *pi3.SOURCES[1:])

PATCH, SPECIAL, REGISTERS = pi3.PATCH, pi3.SPECIAL, pi3.REGISTERS
EPS = 1e-6  # every transformer block of the network
HEAD_DEPTH = 5  # blocks of each head decoder and of the metric decoder
METRIC_HEADS = 8
LEVELS = 3  # upsampling levels of a conv head
FULL_VIEWS = 2  # views the conv heads' full-resolution stage runs at once
MAX_Z = 15.0  # upstream clamps the depth channel's logit here before `exp`
GROUP = 32  # a residual block's hidden width per group (its second GroupNorm has `hidden // 32` groups)


def _perm(d: int) -> np.ndarray:
    """A head's q / k channel order of `mlx_vggt` (`[0:q, 2q:3q, q:2q, 3q:4q]`, `q = d / 4`)."""
    q = d // 4
    return np.concatenate([np.arange(0, q), np.arange(2 * q, 3 * q), np.arange(q, 2 * q), np.arange(3 * q, 4 * q)])


def _norm(sd: Mapping[str, Any], name: str, dt: mx.Dtype) -> tuple[mx.array, mx.array]:
    """`nn.LayerNorm` / `nn.GroupNorm` `name` as (weight, bias) in `dt`."""
    c = int(sd[f"{name}.weight"].shape[0])
    return (
        mf.put((c,), dt, lambda: mf.np32(sd[f"{name}.weight"])),
        mf.put((c,), dt, lambda: mf.np32(sd[f"{name}.bias"])),
    )


def _conv(sd: Mapping[str, Any], names: tuple[str, ...], dt: mx.Dtype) -> tuple[mx.array, mx.array]:
    """The 3x3 `Conv2d`s `names` (stacked along the output channels) as (weight `[O, 3, 3, I]`, bias `[O]`)."""
    shapes = [tuple(int(n) for n in sd[f"{k}.weight"].shape) for k in names]
    o, i = sum(s[0] for s in shapes), shapes[0][1]
    w = mf.put(
        (o, 3, 3, i), dt, lambda: np.concatenate([mf.np32(sd[f"{k}.weight"]) for k in names]).transpose(0, 2, 3, 1)
    )
    return w, mf.put((o,), dt, lambda: np.concatenate([mf.np32(sd[f"{k}.bias"]) for k in names]))


def _proj(sd: Mapping[str, Any], name: str, rows: np.ndarray | slice, dt: mx.Dtype) -> tuple[mx.array, mx.array]:
    """`nn.Linear` `name` with its output channels reordered by `rows`, as (weight `[in, out]`, bias)."""
    o, i = (int(n) for n in sd[f"{name}.weight"].shape)
    return (
        mf.put((i, o), dt, lambda: mf.np32(sd[f"{name}.weight"])[rows].T),
        mf.put((o,), dt, lambda: mf.np32(sd[f"{name}.bias"])[rows]),
    )


def _pad(x: mx.array) -> mx.array:
    """Replicate padding by one of `[B, H, W, C]`."""
    x = mx.concatenate([x[:, :1], x, x[:, -1:]], axis=1)
    return mx.concatenate([x[:, :, :1], x, x[:, :, -1:]], axis=2)


def _apply(c: tuple[mx.array, mx.array], x: mx.array) -> mx.array:
    """The replicate-padded 3x3 convolution `c` of `[B, H, W, C]`."""
    return mx.conv2d(_pad(x), c[0]) + c[1]


def _axes(h: int, w: int, aspect: float) -> tuple[mx.array, mx.array]:
    """`normalized_view_plane_uv`'s two channels as axes: `u` `[w]` (columns), `v` `[h]` (rows), float32."""
    span_x, span_y = aspect / (1 + aspect**2) ** 0.5, 1 / (1 + aspect**2) ** 0.5
    u = np.linspace(-span_x * (w - 1) / w, span_x * (w - 1) / w, w, dtype=np.float32)
    v = np.linspace(-span_y * (h - 1) / h, span_y * (h - 1) / h, h, dtype=np.float32)
    return mx.array(u), mx.array(v)


class _Residual:
    """`ResidualConvBlock` (equal input and output channels): `x + conv(relu(gn(conv(relu(gn(x))))))`."""

    def __init__(self, sd: Mapping[str, Any], name: str, dt: mx.Dtype) -> None:
        """Convert `name.layers.*`."""
        self.n1 = _norm(sd, f"{name}.layers.0", dt)
        self.c1 = _conv(sd, (f"{name}.layers.2",), dt)
        self.n2 = _norm(sd, f"{name}.layers.3", dt)
        self.c2 = _conv(sd, (f"{name}.layers.5",), dt)
        self.groups = int(self.n2[0].shape[0]) // GROUP

    def __call__(self, x: mx.array) -> mx.array:
        """`[B, H, W, C]` -> the same shape."""
        y = _apply(self.c1, mf.relu(mf.group_norm(x, self.n1, 1)))
        return x + _apply(self.c2, mf.relu(mf.group_norm(y, self.n2, self.groups)))


class _ConvHead:
    """MoGe's `ConvHead` (as Pi3X uses it: identity projection, uv inputs) on tokens `[S, hp wp, C]` in float32."""

    def __init__(self, sd: Mapping[str, Any], name: str, outputs: int) -> None:
        """Convert `name.*`; `outputs`: the output blocks (they share their input)."""
        f32 = mx.float32
        self.up = []
        for i in range(LEVELS):
            t = f"{name}.upsample_blocks.{i}.0.0"
            cin, cout = (int(n) for n in sd[f"{t}.weight"].shape[:2])
            cin -= 2  # the uv channels

            def rows(lo: int, hi: int, t: str = t) -> np.ndarray:  # [I, O, 2, 2] rows -> [rows, (a, b, O)]
                return mf.np32(sd[f"{t}.weight"])[lo:hi].transpose(0, 2, 3, 1).reshape(hi - lo, -1)

            wt = mf.put((cin, 4 * cout), f32, lambda r=rows, c=cin: r(0, c))
            wuv = mf.put((2, 4 * cout), f32, lambda r=rows, c=cin: r(c, c + 2))
            bt = mf.put((4 * cout,), f32, lambda t=t: np.tile(mf.np32(sd[f"{t}.bias"]), 4))
            res = [_Residual(sd, f"{name}.upsample_blocks.{i}.{j}", f32) for j in (1, 2)]
            self.up.append((wt, wuv, bt, _conv(sd, (f"{name}.upsample_blocks.{i}.0.1",), f32), res))
        self.out = _conv(sd, tuple(f"{name}.output_block.{k}.0" for k in range(outputs)), f32)
        self.sizes = [int(sd[f"{name}.output_block.{k}.2.weight"].shape[0]) for k in range(outputs)]
        self.last = [
            (
                mf.put((32, o), f32, lambda k=k: mf.np32(sd[f"{name}.output_block.{k}.2.weight"])[:, :, 0, 0].T),
                mf.put((o,), f32, lambda k=k: mf.np32(sd[f"{name}.output_block.{k}.2.bias"])),
            )
            for k, o in enumerate(self.sizes)
        ]

    def low(self, tokens: mx.array, hp: int, wp: int) -> mx.array:
        """The three upsampling levels: tokens `[S, hp wp, C]` -> `[S, 8 hp, 8 wp, C']`."""
        aspect = wp / hp  # the image's: both sides are multiples of 14
        x = tokens.reshape(tokens.shape[0], hp, wp, -1)
        for wt, wuv, bt, conv, res in self.up:
            s, h, w, _ = x.shape
            u, v = _axes(h, w, aspect)
            y = mx.addmm(bt, x, wt) + (u[None, :, None] * wuv[0] + v[:, None, None] * wuv[1])
            y = y.reshape(s, h, w, 2, 2, -1).transpose(0, 1, 3, 2, 4, 5).reshape(s, 2 * h, 2 * w, -1)
            x = _apply(conv, y)
            for r in res:
                x = r(x)
        return x

    def high(self, x: mx.array, h: int, w: int) -> list[mx.array]:
        """Resize `[S, h', w', C']` to the image (`h` x `w`), the uv channels, the output blocks: one map per block."""
        s = x.shape[0]
        x = mlx_resize.bilinear(x.transpose(0, 3, 1, 2), (h, w)).transpose(0, 2, 3, 1)
        u, v = _axes(h, w, w / h)
        uv = mx.stack([mx.broadcast_to(u[None, :], (h, w)), mx.broadcast_to(v[:, None], (h, w))], axis=-1)
        x = mx.concatenate([x, mx.broadcast_to(uv[None], (s, h, w, 2))], axis=-1)
        y = mf.relu(_apply(self.out, x))
        outs, at = [], 0
        for w1, b1 in self.last:
            outs.append(mx.addmm(b1, y[..., at : at + 32], w1))
            at += 32
        return outs

    def __call__(self, tokens: mx.array, hp: int, wp: int, chunk: int) -> list[mx.array]:
        """Tokens `[S, hp wp, C]` (float32) -> maps `[S, 14 hp, 14 wp, o]` per output block, evaluated."""
        views = tokens.shape[0]
        outs: list[list[mx.array]] = [[] for _ in self.sizes]
        for a in range(0, views, chunk):
            low = self.low(tokens[a : a + chunk], hp, wp)
            mx.eval(low)
            for b in range(0, low.shape[0], FULL_VIEWS):
                part = self.high(low[b : b + FULL_VIEWS], hp * PATCH, wp * PATCH)
                mx.eval(part)
                for o, p in zip(outs, part, strict=True):
                    o.append(p)
        return [o[0] if len(o) == 1 else mx.concatenate(o) for o in outs]


class _Metric:
    """`ContextOnlyTransformerDecoder` and `metric_head`: the scale `exp(linear(...))` of the scene."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert `metric_token`, `metric_decoder.*` and `metric_head.*`."""
        n = "metric_decoder"
        c = int(sd[f"{n}.linear_out.weight"].shape[0])
        d = c // METRIC_HEADS
        head = np.concatenate([h * d + _perm(d) for h in range(METRIC_HEADS)])
        self.token = mf.put((int(sd["metric_token"].shape[-1]),), dt, lambda: mf.np32(sd["metric_token"]).reshape(-1))
        self.x, self.y = (pi3._linear(sd, f"{n}.projects_{k}", dt) for k in "xy")  # noqa: SLF001
        self.out = pi3._linear(sd, f"{n}.linear_out", dt)  # noqa: SLF001
        self.head = pi3._linear(sd, "metric_head", mx.float32)  # noqa: SLF001
        self.blocks = []
        for i in range(HEAD_DEPTH):
            b = f"{n}.blocks.{i}"
            w: dict[str, Any] = {k: _norm(sd, f"{b}.{k}", dt) for k in ("norm2", "norm_y", "norm3")}
            for k, perm in (("q_proj", head), ("k_proj", head), ("v_proj", slice(None))):
                w[k] = _proj(sd, f"{b}.cross_attn.{k}", perm, dt)
            for k, src in (("proj", "cross_attn.proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
                w[k] = pi3._linear(sd, f"{b}.{src}", dt)  # noqa: SLF001
            self.blocks.append(w)

    def __call__(self, hidden: mx.array, rope: tuple[mx.array, mx.array]) -> mx.array:
        """Tokens `[S, P, 2 C]` of all views, their RoPE tables `[S P, d]` -> the scale (float32 scalar)."""
        ln = mx.fast.layer_norm
        y = mx.addmm(self.y[1], hidden.reshape(1, -1, hidden.shape[-1]), self.y[0])
        x = mx.addmm(self.x[1], self.token.reshape(1, 1, -1), self.x[0])
        c = x.shape[-1]
        d = c // METRIC_HEADS
        for w in self.blocks:
            ctx = ln(y, *w["norm_y"], EPS)
            q = ln(x, *w["norm2"], EPS)
            q = mx.addmm(w["q_proj"][1], q, w["q_proj"][0]).reshape(1, 1, METRIC_HEADS, d).transpose(0, 2, 1, 3)
            k = mx.addmm(w["k_proj"][1], ctx, w["k_proj"][0]).reshape(1, -1, METRIC_HEADS, d).transpose(0, 2, 1, 3)
            v = mx.addmm(w["v_proj"][1], ctx, w["v_proj"][0]).reshape(1, -1, METRIC_HEADS, d).transpose(0, 2, 1, 3)
            k = vit.rotate(k, *rope).astype(v.dtype)  # the query sits at position 0: no rotation
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=d**-0.5)
            x = x + mx.addmm(w["proj"][1], a.transpose(0, 2, 1, 3).reshape(1, 1, c), w["proj"][0])
            h = vit.gelu(mx.addmm(w["fc1"][1], ln(x, *w["norm3"], EPS), w["fc1"][0]))
            x = x + mx.addmm(w["fc2"][1], h, w["fc2"][0])
            mx.eval(x)
        out = mx.addmm(self.out[1], x, self.out[0]).astype(mx.float32)
        return mx.exp(mx.addmm(self.head[1], out, self.head[0]).reshape(()))


class MlxPi3X(pi3.MlxPi3):
    """Pi3X from the state dict `sd` in `dtype` (the name); `__call__`: the views of one scene."""

    point_head: _ConvHead  # Pi3's are linear projections
    conf_head: _ConvHead

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        self.dino = sdh.vit(sd, "encoder", dt, table=False)
        c = int(sd["encoder.cls_token"].shape[-1])
        self.dino_reg = mf.put((REGISTERS, c), f32, lambda: mf.np32(sd["encoder.register_tokens"])[0])
        self.dino_blocks = vit.Stepped(self.dino, vit.depth_of(self.dino), pi3.HEADS, EPS)
        self.reg = mf.put((SPECIAL, c), dt, lambda: mf.np32(sd["register_token"])[0, 0])
        self.mean = mf.put((3,), f32, lambda: mf.np32(sd["image_mean"]).reshape(3))
        self.std = mf.put((3,), f32, lambda: mf.np32(sd["image_std"]).reshape(3))
        depth = 0
        while f"decoder.{2 * depth + 1}.norm1.weight" in sd:
            depth += 1
        self.agg = mlx_vggt.Aggregator(
            sd,
            dt,
            heads=pi3.HEADS,
            eps=EPS,
            depth=depth,
            names=lambda i: (f"decoder.{2 * i}", f"decoder.{2 * i + 1}"),
            fused=True,
        )
        self.last = depth - 1
        self.point, self.conf, self.camera = (
            pi3._Decoder(sd, f"{n}_decoder", dt, self.agg.fn)  # noqa: SLF001
            for n in ("point", "conf", "camera")
        )
        self.metric = _Metric(sd, dt)
        self.point_head = _ConvHead(sd, "point_head", 2)
        self.conf_head = _ConvHead(sd, "conf_head", 1)
        self.res = [
            [pi3._linear(sd, f"camera_head.res_conv.{i}.res_conv{k}", f32) for k in (1, 2, 3)]  # noqa: SLF001
            for i in range(2)
        ]  # fmt: skip
        self.mlp = [pi3._linear(sd, f"camera_head.more_mlps.{k}", f32) for k in (0, 2)]  # noqa: SLF001
        self.fc_t = pi3._linear(sd, "camera_head.fc_t", f32)  # noqa: SLF001
        self.fc_rot = pi3._linear(sd, "camera_head.fc_rot", f32)  # noqa: SLF001
        self._tables: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def __call__(self, images: mx.array, chunk: int = 64) -> dict[str, mx.array]:
        """Views `[S, 3, H, W]` float32 in `[0, 1]` (H, W multiples of 14) -> upstream's prediction, evaluated.

        `points` / `local_points` `[S, H, W, 3]` (metric), `conf` `[S, H, W, 1]` (the logit), `camera_poses`
        `[S, 4, 4]` (metric translations). `chunk`: the conv heads' batch of views.
        """
        s, _, h, w = images.shape
        hp, wp = h // PATCH, w // PATCH
        t, _ = self.dino_blocks(self._embed(images, self._dino_table(hp, wp)))
        t = self._tokens(t)
        frame_rope, global_rope = self._rope(hp, wp, s)
        (hidden,) = self.agg(t, frame_rope, global_rope, [self.last])
        del t
        mx.eval(hidden)
        f32 = mx.float32
        metric = self.metric(hidden, global_rope)
        mx.eval(metric)
        xy, z = self.point_head(self.point(hidden, frame_rope)[:, SPECIAL:].astype(f32), hp, wp, chunk)
        z = mx.exp(mx.minimum(z, MAX_Z))
        local = mx.concatenate([xy * z, z], axis=-1)
        mx.eval(local)
        (conf,) = self.conf_head(self.conf(hidden, frame_rope)[:, SPECIAL:].astype(f32), hp, wp, chunk)
        mx.eval(conf)
        rot, trans = self._camera(self.camera(hidden, frame_rope)[:, SPECIAL:].astype(f32))
        del hidden
        points = (local.reshape(s, h * w, 3) @ rot.transpose(0, 2, 1) + trans[:, None]).reshape(s, h, w, 3) * metric
        trans = trans * metric
        pose = mx.concatenate(
            [
                mx.concatenate([rot, trans[:, :, None]], axis=2),
                mx.broadcast_to(mx.array([[[0.0, 0.0, 0.0, 1.0]]]), (s, 1, 4)),
            ],
            axis=1,
        )
        out = {"points": points, "local_points": local * metric, "conf": conf, "camera_poses": pose}
        mx.eval(out)
        return out
