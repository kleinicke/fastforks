"""Pi3 on Apple MLX, written in `mlx.core` operations: `MlxPi3(sd, dtype)(images)`.

The maths of `Pi3.forward` on all views of one scene, built from the state dict:

- the DINOv2 ViT-L/14 with 4 registers (`mlx_vit.Stepped`, LayerScale folded, the patch embedding one matmul, the
  position table resized on the host by PyTorch's antialiased bicubic weights, as upstream's interpolation),
  its final norm on the patch tokens, the decoder's 5 register tokens in front of them;
- the 36 alternating frame / global blocks (`mlx_vggt.Aggregator`, 2D RoPE folded into permuted q / k channels): the
  outputs of the last two blocks side by side are the heads' input;
- the point, confidence and camera decoders (5 plain RoPE blocks each, `mlx_vggt.Blocks`) on every view;
- the patch heads (a linear layer and a pixel shuffle, float32), `exp` of the depth channel for the local points;
- the camera head (float32): two residual MLPs per token, the token mean, two more layers, `fc_t` / `fc_rot` and the
  rotation's SVD orthogonalisation (`mx.linalg.svd` on the CPU, the determinant written out), the world points.

The image mean and standard deviation are folded into the first step; the caller resizes the views to the network
size. Upstream runs the patch heads and the camera head in float32 and so does this port, whatever the run dtype.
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
from fastforks.shared import mlx_resize, mlx_vggt
from fastforks.shared.depth_anything_v2 import mlx_sd as sdh
from fastforks.shared.mlx_vit import Stepped, depth_of, patches

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = ["LAYOUT", "SOURCES", "MlxPi3"]

LAYOUT = "pi3-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__), Path(sdh.__file__), Path(mlx_vggt.__file__))

PATCH = 14
REGISTERS = 4  # DINOv2's register tokens
SPECIAL = 5  # the decoder's register tokens in front of each view's patch tokens
HEADS, EPS = 16, 1e-6  # every transformer block of the network
HEAD_DEPTH = 5  # blocks of each head decoder
TABLES = 8  # position tables kept (one per grid and view count, least recently used dropped)


def _linear(sd: Mapping[str, Any], name: str, dt: mx.Dtype) -> tuple[mx.array, mx.array]:
    """`nn.Linear` `name` as (weight `[in, out]`, bias) in `dt`."""
    o, i = (int(n) for n in sd[f"{name}.weight"].shape)
    w = mf.put((i, o), dt, lambda: mf.np32(sd[f"{name}.weight"]).T)
    return w, mf.put((o,), dt, lambda: mf.np32(sd[f"{name}.bias"]))


class _Decoder:
    """`TransformerDecoder`: the projection, 5 plain RoPE blocks (`Blocks`), the output layer."""

    def __init__(self, sd: Mapping[str, Any], name: str, dt: mx.Dtype, fn: Callable[..., mx.array]) -> None:
        """Convert `name.*`; `fn`: the aggregator's compiled block function."""
        self.proj = _linear(sd, f"{name}.projects", dt)
        self.blocks = mlx_vggt.Blocks(sd, f"{name}.blocks", HEAD_DEPTH, dt, HEADS, fn)
        self.out = _linear(sd, f"{name}.linear_out", dt)

    def __call__(self, hidden: mx.array, rope: tuple[mx.array, mx.array]) -> mx.array:
        """`[S, P, 2 C]` -> `[S, P, out]`."""
        h = self.blocks(mx.addmm(self.proj[1], hidden, self.proj[0]), rope)
        return mx.addmm(self.out[1], h, self.out[0])


def _pixels(h: mx.array, head: tuple[mx.array, mx.array], hp: int, wp: int) -> mx.array:
    """`PatchHead` on the patch tokens `[S, hp wp, C]` (float32): the maps `[S, hp 14, wp 14, channels]`."""
    y = mx.addmm(head[1], h, head[0])
    s, c = y.shape[0], y.shape[-1] // (PATCH * PATCH)
    return y.reshape(s, hp, wp, c, PATCH, PATCH).transpose(0, 1, 4, 2, 5, 3).reshape(s, hp * PATCH, wp * PATCH, c)


def _det3(m: mx.array) -> mx.array:
    """Determinants of `[S, 3, 3]`."""
    a, b, c, d, e, f, g, h, i = (m[:, r, k] for r in range(3) for k in range(3))
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _orthogonalize(m: mx.array) -> mx.array:
    """`CameraHead.svd_orthogonalize` of `[S, 3, 3]` (float32): the rotation nearest to the row-normalised `m`."""
    n = m / mx.maximum(mx.sqrt(mx.sum(m * m, axis=-1, keepdims=True)), 1e-12)
    u, _, vt = mx.linalg.svd(n.transpose(0, 2, 1), stream=mx.cpu)
    v, ut = vt.transpose(0, 2, 1), u.transpose(0, 2, 1)
    det = _det3(v @ ut)
    return mx.concatenate([v[:, :, :2], v[:, :, 2:] * det[:, None, None]], axis=2) @ ut


class MlxPi3:
    """Pi3 from the state dict `sd` in `dtype` (the name); `__call__`: the views of one scene."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        self.dino = sdh.vit(sd, "encoder", dt, table=False)
        c = int(sd["encoder.cls_token"].shape[-1])
        self.dino_reg = mf.put((REGISTERS, c), f32, lambda: mf.np32(sd["encoder.register_tokens"])[0])
        self.dino_blocks = Stepped(self.dino, depth_of(self.dino), HEADS, EPS)
        self.reg = mf.put((SPECIAL, c), dt, lambda: mf.np32(sd["register_token"])[0, 0])
        self.mean = mf.put((3,), f32, lambda: mf.np32(sd["image_mean"]).reshape(3))
        self.std = mf.put((3,), f32, lambda: mf.np32(sd["image_std"]).reshape(3))
        depth = 0
        while f"decoder.{2 * depth + 1}.norm1.weight" in sd:
            depth += 1
        self.agg = mlx_vggt.Aggregator(
            sd,
            dt,
            heads=HEADS,
            eps=EPS,
            depth=depth,
            names=lambda i: (f"decoder.{2 * i}", f"decoder.{2 * i + 1}"),
            fused=True,
        )
        self.last = depth - 1  # the last frame / global pair: decoder.(n - 2) and decoder.(n - 1)
        self.point, self.conf, self.camera = (
            _Decoder(sd, f"{n}_decoder", dt, self.agg.fn) for n in ("point", "conf", "camera")
        )
        self.point_head = _linear(sd, "point_head.proj", f32)
        self.conf_head = _linear(sd, "conf_head.proj", f32)
        self.res = [
            [_linear(sd, f"camera_head.res_conv.{i}.res_conv{k}", f32) for k in (1, 2, 3)]
            for i in range(2)
        ]  # fmt: skip
        self.mlp = [_linear(sd, f"camera_head.more_mlps.{k}", f32) for k in (0, 2)]
        self.fc_t = _linear(sd, "camera_head.fc_t", f32)
        self.fc_rot = _linear(sd, "camera_head.fc_rot", f32)
        self._tables: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    # host tables (cached per size, least recently used dropped) -------------------------------------------------

    def _cached(self, key: tuple[Any, ...], make: Callable[[], Any]) -> Any:  # noqa: ANN401 - arrays or tuples of them
        if (t := self._tables.get(key)) is None:
            t = self._tables[key] = make()
            while len(self._tables) > TABLES:
                self._tables.popitem(last=False)
        else:
            self._tables.move_to_end(key)
        return t

    def _dino_table(self, h0: int, w0: int) -> mx.array:
        """`[1 + registers + h0 w0, C]` in the run dtype: cls + its position, the registers, patch bias + position."""

        def make() -> mx.array:
            p = self.dino
            g = np.array(p["pos.grid"], dtype=np.float32)
            side = math.isqrt(g.shape[0])
            chw = np.ascontiguousarray(g.reshape(side, side, -1).transpose(2, 0, 1))
            if (h0, w0) != (side, side):
                chw = np.array(mlx_resize.antialias_bicubic(mx.array(chw[None]), (h0, w0))[0])
            grid = chw.transpose(1, 2, 0).reshape(h0 * w0, -1) + np.array(p["pos.bias"])
            rows = [np.array(p["pos.cls"]), np.array(self.dino_reg), grid]
            return mx.array(np.concatenate(rows).astype(np.float32)).astype(self.dtype)

        return self._cached(("dino", h0, w0), make)

    def _rope(self, h0: int, w0: int, views: int) -> tuple[tuple[mx.array, mx.array], tuple[mx.array, mx.array]]:
        """(frame, global) RoPE tables of a scene of `views` views."""

        def make() -> tuple[tuple[mx.array, mx.array], tuple[mx.array, mx.array]]:
            frame = mlx_vggt.rope(h0, w0, SPECIAL, 1)
            return frame, (mx.tile(frame[0], (views, 1)), mx.tile(frame[1], (views, 1)))

        return self._cached(("rope", h0, w0, views), make)

    # steps -----------------------------------------------------------------------------------------------------

    def _embed(self, x: mx.array, table: mx.array) -> mx.array:
        """Views `[S, 3, H, W]` in `[0, 1]` -> DINOv2 tokens `[S, 1 + registers + N, C]`."""
        x = ((x - self.mean.reshape(1, 3, 1, 1)) / self.std.reshape(1, 3, 1, 1)).astype(table.dtype)
        t = patches(x, PATCH) @ self.dino["patch.weight"] + table[1 + REGISTERS :]
        lead = mx.broadcast_to(table[None, : 1 + REGISTERS], (t.shape[0], 1 + REGISTERS, t.shape[-1]))
        return mx.concatenate([lead, t], axis=1)

    def _tokens(self, t: mx.array) -> mx.array:
        """The final norm on DINOv2's patch tokens, the decoder's register tokens before them: `[S, 5 + N, C]`."""
        p = self.dino
        pt = auto_layer_norm(t[:, 1 + REGISTERS :], p["norm.weight"], p["norm.bias"], EPS)
        return mx.concatenate([mx.broadcast_to(self.reg.astype(pt.dtype), (pt.shape[0], *self.reg.shape)), pt], axis=1)

    def _camera(self, h: mx.array) -> tuple[mx.array, mx.array]:
        """`CameraHead` on the patch tokens `[S, N, 512]` (float32): rotations `[S, 3, 3]`, translations `[S, 3]`."""
        for w1, w2, w3 in self.res:
            x = mf.relu(mx.addmm(w1[1], h, w1[0]))
            x = mf.relu(mx.addmm(w2[1], x, w2[0]))
            h = h + mf.relu(mx.addmm(w3[1], x, w3[0]))
        m = mx.mean(h, axis=1)
        for w, b in self.mlp:
            m = mf.relu(mx.addmm(b, m, w))
        rot = mx.addmm(self.fc_rot[1], m, self.fc_rot[0]).reshape(-1, 3, 3)
        return _orthogonalize(rot), mx.addmm(self.fc_t[1], m, self.fc_t[0])

    def __call__(self, images: mx.array) -> dict[str, mx.array]:
        """Views `[S, 3, H, W]` float32 in `[0, 1]` (H, W multiples of 14) -> upstream's prediction, evaluated.

        `points` / `local_points` `[S, H, W, 3]`, `conf` `[S, H, W, 1]` (the logit), `camera_poses` `[S, 4, 4]`.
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
        ret = _pixels(self.point(hidden, frame_rope)[:, SPECIAL:].astype(f32), self.point_head, hp, wp)
        z = mx.exp(ret[..., 2:])
        local = mx.concatenate([ret[..., :2] * z, z], axis=-1)
        mx.eval(local)
        conf = _pixels(self.conf(hidden, frame_rope)[:, SPECIAL:].astype(f32), self.conf_head, hp, wp)
        mx.eval(conf)
        rot, trans = self._camera(self.camera(hidden, frame_rope)[:, SPECIAL:].astype(f32))
        del hidden
        pose = mx.concatenate(
            [
                mx.concatenate([rot, trans[:, :, None]], axis=2),
                mx.broadcast_to(mx.array([[[0.0, 0.0, 0.0, 1.0]]]), (s, 1, 4)),
            ],
            axis=1,
        )
        points = (local.reshape(s, h * w, 3) @ rot.transpose(0, 2, 1) + trans[:, None]).reshape(s, h, w, 3)
        out = {"points": points, "local_points": local, "conf": conf, "camera_poses": pose}
        mx.eval(out)
        return out
