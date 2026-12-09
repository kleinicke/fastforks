"""AnySplat on Apple MLX, written in `mlx.core` operations: `MlxAnySplat(sd, dtype)(images)`.

The maths of `Net.forward` (AnySplat's encoder: VGGT's aggregator, camera head and depth head, plus the Gaussian head)
on all views of one scene, built from the state dict (keys without the checkpoint's `encoder.` prefix); this is
`../vggt/mlx_net.py` (families do not import each other) with the Gaussian head instead of the point head:

- the DINOv2 ViT-L/14 with 4 registers (`mlx_vit.Stepped`, LayerScale folded, the patch embedding one matmul, the
  position table resized on the host by PyTorch's antialiased bicubic weights, as upstream's interpolation), its
  final norm on the patch tokens, the camera and register tokens (one row for the first view, one for the others) in
  front of them;
- the 24 frame / global block pairs (`mlx_vggt.Aggregator`, 2D RoPE folded into permuted q / k channels): the layers
  4, 11, 17 and 23, each frame output beside its global output, are the heads' input;
- the camera head (float32 token stream): four refinement steps of the modulated camera token through the 4-block
  trunk (`mlx_vit.Stepped`, one sequence of the views) and the pose MLP;
- the two DPT heads (depth; the Gaussian head `GSHead`) on chunks of frames: per layer a LayerNorm, the projection, the
  sine position embedding (0.1), the resize (transposed convs as one matmul and a pixel shuffle, a stride-2 conv), the
  fusion blocks (ReLU'd residual units as upstream's in-place ReLU, the 1 x 1 output conv before the bilinear resize it
  commutes with), `output_conv1`, the resize to the image size, the 128-channel position embedding (separable: rows
  and columns added to each half of the channels, no `H W 128` table), the head's last convs; the last 1 x 1 conv
  and the activations (depth: `exp`, `1 + exp`) in float32. The Gaussian head adds a 7 x 7 conv + ReLU of the
  `[0, 1]` images to the fused features before the position embedding and returns the raw 84 channels (float32, no
  activation: the parameters' activations, the voxel fusion and the unprojection stay on the host, `../model.py`).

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
from fastforks.shared import mlx_resize, mlx_vggt
from fastforks.shared.cspnext.mlx_net import stepped, steps
from fastforks.shared.depth_anything_v2 import mlx_sd as sdh
from fastforks.shared.mlx_vit import Stepped, depth_of, patches

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fastforks.shared.mlx_flow import Conv

__all__ = ["LAYOUT", "SOURCES", "MlxAnySplat"]

LAYOUT = "anysplat-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__), Path(sdh.__file__), Path(mlx_vggt.__file__))

PATCH = 14
REGISTERS = 4  # DINOv2's register tokens
SPECIAL = 5  # the aggregator's camera token and 4 register tokens in front of each view's patch tokens
DEPTH = 24  # frame / global block pairs
LAYERS = (4, 11, 17, 23)  # 0-based aggregator blocks the heads read
HEADS, DINO_EPS = 16, 1e-6
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics (upstream's `_resnet_mean` / `_std`)
ITERATIONS = 4  # camera refinement steps
FRAMES = 4  # views per DPT chunk (upstream: 8)
TABLES = 16  # position tables kept (several per grid size, least recently used dropped)


# host tables ---------------------------------------------------------------------------------------------------


def _sincos(d: int, pos: np.ndarray) -> np.ndarray:
    """`make_sincos_pos_embed`: `[M, d]` = `[sin(pos w), cos(pos w)]`, `w = 1 / 100^(k / (d / 2))`."""
    omega = 1.0 / 100.0 ** (np.arange(d // 2, dtype=np.float64) / (d / 2))
    out = pos.reshape(-1, 1) * omega
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def _uv_axes(d: int, h: int, w: int, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """0.1 x upstream's `position_grid_to_embed(create_uv_grid(w, h, aspect), d)`: `[x(col) | y(row)]`, two halves.

    The first `d / 2` channels depend only on the column, the last `d / 2` only on the row: `[w, d / 2]`, `[h, d / 2]`.
    """
    diag = math.sqrt(aspect**2 + 1.0)
    sx, sy = aspect / diag, 1.0 / diag
    xs = np.linspace(-sx * (w - 1) / w, sx * (w - 1) / w, w)
    ys = np.linspace(-sy * (h - 1) / h, sy * (h - 1) / h, h)
    return 0.1 * _sincos(d // 2, xs), 0.1 * _sincos(d // 2, ys)


def _add_pos(x: mx.array, xp: mx.array, yp: mx.array) -> mx.array:
    """`x + pos` of `[N, H, W, 2 d]`: the column embedding `xp` `[1, 1, W, d]` on the first half, `yp` on the last."""
    d = xp.shape[-1]
    return mx.concatenate([x[..., :d] + xp.astype(x.dtype), x[..., d:] + yp.astype(x.dtype)], axis=-1)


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
    """Upstream's `ResidualConvUnit` with its in-place ReLU: the residual is `relu(x)`."""
    x = mf.relu(x)
    return c2(mf.relu(c1(x))) + x


class _Head:
    """`DPTHead` (or `GSHead` with an `input_merger`): the aggregator's layers `[S, N, 2 C]` -> maps of `out` channels.

    The depth head returns (depth, confidence) activated; the Gaussian head the raw `[S, H, W, out]` (float32).
    """

    def __init__(self, sd: Mapping[str, Any], p: str, dt: mx.Dtype) -> None:
        """Convert `p.*`."""
        c = int(sd[f"{p}.norm.weight"].shape[0])
        self.nw = mf.put((c,), dt, lambda: mf.np64(sd[f"{p}.norm.weight"]))
        self.nb = mf.put((c,), dt, lambda: mf.np64(sd[f"{p}.norm.bias"]))
        self.proj = [mf.conv(sd, f"{p}.projects.{i}", dt) for i in range(4)]
        self.up = [_Up(sd, f"{p}.resize_layers.{i}", dt) for i in (0, 1)]
        self.down = mf.conv(sd, f"{p}.resize_layers.3", dt, stride=2, padding=1)
        s = f"{p}.scratch"
        self.rn = [mf.conv(sd, f"{s}.layer{i + 1}_rn", dt, bias=False) for i in range(4)]
        self.units: list[list[tuple[Conv, Conv] | None]] = []
        self.outs = []
        for i in range(4):
            r = f"{s}.refinenet{i + 1}"
            self.units.append(
                [
                    (mf.conv(sd, f"{r}.resConfUnit{u}.conv1", dt), mf.conv(sd, f"{r}.resConfUnit{u}.conv2", dt))
                    if f"{r}.resConfUnit{u}.conv1.weight" in sd
                    else None
                    for u in (1, 2)
                ]
            )
            self.outs.append(mf.conv(sd, f"{r}.out_conv", dt))
        self.out1 = mf.conv(sd, f"{s}.output_conv1", dt)
        self.out2 = mf.conv(sd, f"{s}.output_conv2.0", dt)
        o, k = (int(n) for n in sd[f"{s}.output_conv2.2.weight"].shape[:2])
        f32 = mx.float32  # the last 1 x 1 conv: float32 (as upstream's fp16 path)
        self.w3 = mf.put((k, o), f32, lambda: mf.np64(sd[f"{s}.output_conv2.2.weight"])[:, :, 0, 0].T)
        self.b3 = mf.put((o,), f32, lambda: mf.np64(sd[f"{s}.output_conv2.2.bias"]))
        self.dims = [c.out for c in self.proj]
        # `GSHead.input_merger`: Conv(3, 128, 7) + ReLU of the images, added to the fused features
        self.merger = mf.conv(sd, f"{p}.input_merger.0", dt) if f"{p}.input_merger.0.weight" in sd else None
        self.maps = stepped(self._maps)
        self.fuse = stepped(self._fuse)
        self.tail = stepped(self._tail)

    def _maps(self, toks: list[mx.array], pos: list[tuple[mx.array, mx.array]]) -> list[mx.array]:
        """The 4 layers' patch tokens `[S, h0 w0, 2 C]` -> their resized maps through `layer<i>_rn`."""
        maps = []
        for i, t in enumerate(toks):
            xp, yp = pos[i]
            x = auto_layer_norm(t, self.nw, self.nb, 1e-5).reshape(t.shape[0], yp.shape[1], xp.shape[2], -1)
            x = _add_pos(self.proj[i](x), xp, yp)
            if i < len(self.up):
                x = self.up[i](x)
            elif i == len(self.proj) - 1:
                x = self.down(x)
            maps.append(self.rn[i](x))
        return maps

    def _block(self, i: int, x: mx.array | None, skip: mx.array, size: tuple[int, int]) -> mx.array:
        """`refinenet<i + 1>(x, skip, size=size)` (`x` None: the coarsest block, `skip` its only input)."""
        u1, u2 = self.units[i]
        out = skip if x is None or u1 is None else x + _rcu(*u1, skip)
        assert u2 is not None  # noqa: S101 - every block has its second unit
        out = self.outs[i](_rcu(*u2, out))  # the 1 x 1 conv commutes with the resize (its weights sum to 1)
        if (out.shape[1], out.shape[2]) != size:
            out = sdh.bilinear(out, *size, align=True)
        return out

    def _fuse(self, rn: list[mx.array]) -> mx.array:
        """The fusion path and `output_conv1` -> `[S, 8 h0, 8 w0, 128]`."""
        size = [(m.shape[1], m.shape[2]) for m in rn]
        x = self._block(3, None, rn[3], size[2])
        x = self._block(2, x, rn[2], size[1])
        x = self._block(1, x, rn[1], size[0])
        x = self._block(0, x, rn[0], (2 * size[0][0], 2 * size[0][1]))
        return self.out1(x)

    def _tail(
        self, x: mx.array, xp: mx.array, yp: mx.array, imgs: mx.array | None
    ) -> tuple[mx.array, mx.array] | mx.array:
        """The features -> the image size, (+ the merged images), position embedding, the last convs, activations.

        Depth head: (depth, confidence); Gaussian head (`imgs`: the views `[S, H, W, 3]`): the raw channels.
        """
        x = sdh.bilinear(x, yp.shape[1], xp.shape[2], align=True)
        if self.merger is not None:
            assert imgs is not None  # noqa: S101 - the Gaussian head reads the images
            x = x + mf.relu(self.merger(imgs))
        x = _add_pos(x, xp, yp)
        x = mf.relu(self.out2(x)).astype(mx.float32)
        n, h, w, k = x.shape
        y = mx.addmm(self.b3, x.reshape(-1, k), self.w3).reshape(n, h, w, -1)
        if self.merger is not None:
            return y
        return mx.exp(y[..., :-1]), 1 + mx.exp(y[..., -1])

    def __call__(
        self,
        toks: list[mx.array],
        pos: list[tuple[mx.array, mx.array]],
        full: tuple[mx.array, mx.array],
        imgs: mx.array | None = None,
    ) -> tuple[mx.array, mx.array] | mx.array:
        """Patch tokens of the 4 layers of a chunk of views -> (depth `[S, H, W, 1]`, confidence `[S, H, W]`) or raw."""
        return self.tail(self.fuse(self.maps(toks, pos)), *full, imgs)


class _Camera:
    """`CameraHead`: the last layer's camera tokens `[S, 2 C]` -> the pose encoding `[S, 9]` (float32 tokens)."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert `camera_head.*` (the trunk's blocks in `dt`, the small layers in float32)."""
        p = "camera_head"
        f32 = mx.float32
        c = int(sd[f"{p}.token_norm.weight"].shape[0])
        self.trunk = sdh.blocks(sd, f"{p}.trunk", dt)
        self.steps = Stepped(self.trunk, depth_of(self.trunk), HEADS, 1e-5)
        self.norms = {
            f"{n}.{k}": mf.put((c,), f32, lambda key=f"{p}.{n}.{k}": mf.np64(sd[key]))
            for n in ("token_norm", "trunk_norm")
            for k in ("weight", "bias")
        }

        def linear(name: str) -> tuple[mx.array, mx.array]:
            o, i = (int(n) for n in sd[f"{name}.weight"].shape)
            return (
                mf.put((i, o), f32, lambda: mf.np64(sd[f"{name}.weight"]).T),
                mf.put((o,), f32, lambda: mf.np64(sd[f"{name}.bias"])),
            )

        self.empty = mf.put((9,), f32, lambda: mf.np64(sd[f"{p}.empty_pose_tokens"]).reshape(9))
        self.embed = linear(f"{p}.embed_pose")
        self.mod = linear(f"{p}.poseLN_modulation.1")
        self.fc1, self.fc2 = linear(f"{p}.pose_branch.fc1"), linear(f"{p}.pose_branch.fc2")

    def __call__(self, cam: mx.array) -> mx.array:
        """Camera tokens `[S, 2 C]` -> `pose_enc` `[S, 9]`: translation, quaternion, field of view (ReLU)."""
        n = self.norms
        tok = auto_layer_norm(cam.astype(mx.float32), n["token_norm.weight"], n["token_norm.bias"], 1e-5)
        s = tok.shape[0]
        pred: mx.array | None = None
        for _ in range(ITERATIONS):
            pose = mx.broadcast_to(self.empty, (s, 9)) if pred is None else pred
            e = mx.addmm(self.embed[1], pose, self.embed[0])
            shift, scale, gate = mx.split(mx.addmm(self.mod[1], e * mx.sigmoid(e), self.mod[0]), 3, axis=-1)
            x = gate * (auto_layer_norm(tok, None, None, 1e-6) * (1 + scale) + shift) + tok
            x, _ = self.steps(x[None])
            h = auto_layer_norm(x[0], n["trunk_norm.weight"], n["trunk_norm.bias"], 1e-5)
            delta = mx.addmm(self.fc2[1], mf.gelu(mx.addmm(self.fc1[1], h, self.fc1[0])), self.fc2[0])
            pred = delta if pred is None else pred + delta
            mx.eval(pred)
        assert pred is not None  # noqa: S101 - at least one iteration
        return mx.concatenate([pred[:, :7], mf.relu(pred[:, 7:])], axis=-1)


class MlxAnySplat:
    """AnySplat from the state dict `sd` in `dtype` (the name); `__call__`: the views of one scene."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        p = "aggregator"
        self.dino = sdh.vit(sd, f"{p}.patch_embed", dt, table=False)
        c = int(sd[f"{p}.patch_embed.cls_token"].shape[-1])
        self.dino_reg = mf.put((REGISTERS, c), f32, lambda: mf.np64(sd[f"{p}.patch_embed.register_tokens"])[0])
        self.dino_blocks = Stepped(self.dino, depth_of(self.dino), HEADS, DINO_EPS)
        self.special = mf.put(  # row 0: the first view's camera and register tokens, row 1: every other view's
            (2, SPECIAL, c),
            dt,
            lambda: np.concatenate(
                [mf.np64(sd[f"{p}.camera_token"])[0], mf.np64(sd[f"{p}.register_token"])[0]], axis=1
            ),
        )
        self.agg = mlx_vggt.Aggregator(
            sd,
            dt,
            heads=HEADS,
            depth=DEPTH,
            names=lambda i: (f"{p}.frame_blocks.{i}", f"{p}.global_blocks.{i}"),
            fused=True,
        )
        self.camera = _Camera(sd, dt)
        self.depth = _Head(sd, "depth_head", dt)
        self.gs = _Head(sd, "gaussian_param_head", dt)
        self.mean = mx.array(MEAN, f32).reshape(1, 3, 1, 1)
        self.std = mx.array(STD, f32).reshape(1, 3, 1, 1)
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
                chw = mlx_resize.antialias_host(chw, (h0, w0), "bicubic")
            grid = chw.transpose(1, 2, 0).reshape(h0 * w0, -1) + np.array(p["pos.bias"])
            rows = [np.array(p["pos.cls"]), np.array(self.dino_reg), grid]
            return mx.array(np.concatenate(rows).astype(np.float32)).astype(self.dtype)

        return self._cached(("dino", h0, w0), make)

    def _pos(self, d: int, h: int, w: int) -> tuple[mx.array, mx.array]:
        """The position embedding of `d` channels on an `h` x `w` grid (aspect `w / h`): `(xp, yp)` for `_add_pos`."""

        def make() -> tuple[mx.array, mx.array]:
            xe, ye = _uv_axes(d, h, w, w / h)
            return (
                mx.array(xe.astype(np.float32)).astype(self.dtype).reshape(1, 1, w, -1),
                mx.array(ye.astype(np.float32)).astype(self.dtype).reshape(1, h, 1, -1),
            )

        return self._cached(("pos", d, h, w), make)

    def _rope(self, h0: int, w0: int, views: int) -> tuple[tuple[mx.array, mx.array], tuple[mx.array, mx.array]]:
        """(frame, global) RoPE tables of a scene of `views` views."""

        def make() -> tuple[tuple[mx.array, mx.array], tuple[mx.array, mx.array]]:
            frame = mlx_vggt.rope(h0, w0, SPECIAL, 1)
            return frame, (mx.tile(frame[0], (views, 1)), mx.tile(frame[1], (views, 1)))

        return self._cached(("rope", h0, w0, views), make)

    # steps -----------------------------------------------------------------------------------------------------

    def _embed(self, x: mx.array, table: mx.array) -> mx.array:
        """Views `[S, 3, H, W]` in `[0, 1]` -> DINOv2 tokens `[S, 1 + registers + N, C]`."""
        x = ((x - self.mean) / self.std).astype(table.dtype)
        t = patches(x, PATCH) @ self.dino["patch.weight"] + table[1 + REGISTERS :]
        lead = mx.broadcast_to(table[None, : 1 + REGISTERS], (t.shape[0], 1 + REGISTERS, t.shape[-1]))
        return mx.concatenate([lead, t], axis=1)

    def _tokens(self, t: mx.array) -> mx.array:
        """The final norm on DINOv2's patch tokens, the aggregator's special tokens before them: `[S, 5 + N, C]`."""
        p = self.dino
        s = t.shape[0]
        pt = auto_layer_norm(t[:, 1 + REGISTERS :], p["norm.weight"], p["norm.bias"], DINO_EPS)
        sp = self.special.astype(pt.dtype)
        sp = mx.concatenate([sp[:1], mx.broadcast_to(sp[1:], (s - 1, *sp.shape[1:]))]) if s > 1 else sp[:1]
        return mx.concatenate([sp, pt], axis=1)

    def _run(self, images: mx.array) -> dict[str, mx.array]:
        s, _, h, w = images.shape
        h0, w0 = h // PATCH, w // PATCH
        t, _ = self.dino_blocks(self._embed(images, self._dino_table(h0, w0)))
        t = self._tokens(t)
        frame_rope, global_rope = self._rope(h0, w0, s)
        hs = self.agg(t, frame_rope, global_rope, LAYERS)
        del t
        pose = self.camera(hs[-1][:, 0])
        mx.eval(pose)
        pos = [self._pos(d, h0, w0) for d in self.depth.dims]
        full = self._pos(128, h, w)
        nhwc = images.transpose(0, 2, 3, 1).astype(self.dtype)
        depth, conf, raw = [], [], []
        for c0 in range(0, s, FRAMES):
            toks = [x[c0 : c0 + FRAMES, SPECIAL:] for x in hs]
            d, c = self.depth(toks, pos, full)
            depth.append(d)
            conf.append(c)
            raw.append(self.gs(toks, pos, full, nhwc[c0 : c0 + FRAMES]))
        del hs
        cat = mx.concatenate
        out = {
            "pose_enc": pose,
            "depth": cat(depth) if len(depth) > 1 else depth[0],
            "depth_conf": cat(conf) if len(conf) > 1 else conf[0],
            "gs": cat(raw) if len(raw) > 1 else raw[0],
        }
        mx.eval(out)
        return out

    def __call__(self, images: mx.array) -> dict[str, mx.array]:
        """Views `[S, 3, H, W]` float32 in `[0, 1]` (H, W multiples of 14) -> upstream's prediction, evaluated.

        `pose_enc` `[S, 9]`, `depth` `[S, H, W, 1]`, `depth_conf` `[S, H, W]`, `gs` `[S, H, W, 84]` (raw, float32).
        """
        mf.options(half_wino_f32=self.dtype == mx.float16)
        return steps(self._run, images)
