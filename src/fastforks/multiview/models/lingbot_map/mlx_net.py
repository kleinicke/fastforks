"""LingBot-Map on Apple MLX, written in `mlx.core` operations: `MlxLingbotMap(sd, dtype)(images, scale_frames, window)`.

The streaming pass of `model.py` (upstream `GCTStream.inference_streaming`, SDPA backend) built from the state dict:

- the DINOv2 ViT-L/14 with 4 registers (`mlx_vit.Stepped`, LayerScale folded, the position table resized on the host by
  PyTorch's antialiased bicubic weights) on the views of a step, its final norm on the patch tokens, then the camera
  token, 4 register tokens and the scale token in front of them (row 0 for the first view, the scale views, row 1 for
  the others);
- the 24 frame / global block pairs: frame blocks as VGGT's (2D RoPE folded into permuted q / k channels, one compiled
  block function), global blocks with the q / k LayerNorm and the 3D RoPE (frame index, row, column: 20 / 22 / 22 head
  channels; q / k channels permuted per head so the interleaved pairs become two halves) in two compiled halves around
  the attention. The first `scale_frames` views run together (bidirectional attention among them), every later view
  alone, attending to the KV cache: one buffer `[1, heads, L, 64]` per layer and k / v whose live keys are one slice
  (the special tokens of the frames that left the window, the scale frames, the ring of the last `window` frames), so a
  step writes its keys with a slice update and attends to a view, never concatenating. Without later views no cache is
  built;
- the depth head (DPT) on the layers 4, 11, 17, 23 per chunk of frames as soon as eight are pending;
- the camera head once at the end over all camera tokens, its trunk with the streaming mask (each frame sees the scale
  frames and every earlier frame), float32 tokens.

The image mean and standard deviation are folded into the first step; the caller resizes the views to the network
size (multiples of 14). The DPT head and the DINOv2 embedding are copies of VGGT's (`vggt/mlx_net.py`).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import mlx as mlx_core
from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_flow as mf
from fastforks.shared import mlx_resize, mlx_vggt
from fastforks.shared.cspnext.mlx_net import stepped, steps
from fastforks.shared.depth_anything_v2 import mlx_sd as sdh
from fastforks.shared.mlx_vit import Stepped, block, depth_of, gelu, patches, rotate

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fastforks.shared.mlx_flow import Conv

__all__ = ["LAYOUT", "SOURCES", "MlxLingbotMap"]

LAYOUT = "lingbot-map-mlx-1"
SOURCES = (Path(__file__), Path(mf.__file__), Path(sdh.__file__), Path(mlx_vggt.__file__))

PATCH = 14
REGISTERS = 4  # DINOv2's register tokens
SPECIAL = 6  # the aggregator's camera token, 4 register tokens and scale token in front of each view's patch tokens
DEPTH = 24  # frame / global block pairs
LAYERS = (4, 11, 17, 23)  # 0-based aggregator blocks the heads read
HEADS, HEAD_DIM, DINO_EPS, EPS = 16, 64, 1e-6, 1e-5
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics (upstream's `_resnet_mean` / `_std`)
FHW = (20, 22, 22)  # 3D RoPE: head-dim channels for frame index, row, column
THETA = 10000.0  # upstream's RoPE base
ITERATIONS = 4  # camera refinement steps
CHUNK = 8  # views pending before the depth head runs (upstream `frames_chunk_size`)
FRAMES = 2  # views per DPT call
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


# the DPT depth head --------------------------------------------------------------------------------------------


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
    """`DPTHead`: the aggregator's layers `[S, N, 2 C]` -> depth `[S, H, W, 1]` and confidence (float32)."""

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

    def _tail(self, x: mx.array, xp: mx.array, yp: mx.array) -> tuple[mx.array, mx.array]:
        """The features -> the image size, position embedding, the last convs, activations: (depth, confidence)."""
        x = _add_pos(sdh.bilinear(x, yp.shape[1], xp.shape[2], align=True), xp, yp)
        x = mf.relu(self.out2(x)).astype(mx.float32)
        n, h, w, k = x.shape
        y = mx.addmm(self.b3, x.reshape(-1, k), self.w3).reshape(n, h, w, -1)
        return mx.exp(y[..., 0]), 1 + mx.exp(y[..., 1])

    def __call__(
        self, toks: list[mx.array], pos: list[tuple[mx.array, mx.array]], full: tuple[mx.array, mx.array]
    ) -> tuple[mx.array, mx.array]:
        """Patch tokens of the 4 layers of a chunk of views -> (depth `[S, H, W]`, confidence `[S, H, W]`)."""
        return self.tail(self.fuse(self.maps(toks, pos)), *full)


# the camera head -----------------------------------------------------------------------------------------------


def _masked_block(p: dict[str, mx.array], i: int, x: mx.array, mask: mx.array) -> mx.array:
    """The camera trunk's block `i` (no RoPE, no q / k norm) on `[1, S, C]` with the attention mask `[S, S]`."""
    b = f"blocks.{i}."
    h = auto_layer_norm(x, p[b + "norm1.weight"], p[b + "norm1.bias"], EPS).astype(p[b + "qkv.weight"].dtype)
    qkv = mx.addmm(p[b + "qkv.bias"], h, p[b + "qkv.weight"])
    n, c = qkv.shape[1], qkv.shape[2] // 3
    qkv = qkv.reshape(1, n, 3, 16, c // 16).transpose(2, 0, 3, 1, 4)
    o = mlx_core.attention(qkv[0], qkv[1], qkv[2], scale=(c // 16) ** -0.5, mask=mask)
    x = x + mx.addmm(p[b + "proj.bias"], o.transpose(0, 2, 1, 3).reshape(1, n, c), p[b + "proj.weight"])
    h = auto_layer_norm(x, p[b + "norm2.weight"], p[b + "norm2.bias"], EPS).astype(p[b + "proj.weight"].dtype)
    h = gelu(mx.addmm(p[b + "fc1.bias"], h, p[b + "fc1.weight"]))
    return x + mx.addmm(p[b + "fc2.bias"], h, p[b + "fc2.weight"])


class _Camera:
    """`CameraCausalHead`: the last layer's camera tokens `[S, 2 C]` -> the pose encoding `[S, 9]` (float32 tokens)."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert `camera_head.*` (the trunk's blocks in `dt`, the small layers in float32)."""
        p = "camera_head"
        f32 = mx.float32
        c = int(sd[f"{p}.token_norm.weight"].shape[0])
        self.trunk = sdh.blocks(sd, f"{p}.trunk", dt)
        self.depth = depth_of(self.trunk)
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

    def __call__(self, cam: mx.array, scale_frames: int) -> mx.array:
        """Camera tokens `[S, 2 C]` -> `pose_enc` `[S, 9]`: translation, quaternion, field of view (ReLU).

        The trunk's attention mask: frame `q` sees the frames `k < scale_frames` and `k <= q`.
        """
        n = self.norms
        tok = auto_layer_norm(cam.astype(mx.float32), n["token_norm.weight"], n["token_norm.bias"], EPS)
        s = tok.shape[0]
        g = mx.arange(s)
        mask = (g[None] < scale_frames) | (g[None] <= g[:, None])
        pred: mx.array | None = None
        for _ in range(ITERATIONS):
            pose = mx.broadcast_to(self.empty, (s, 9)) if pred is None else pred
            e = mx.addmm(self.embed[1], pose, self.embed[0])
            shift, scale, gate = mx.split(mx.addmm(self.mod[1], e * mx.sigmoid(e), self.mod[0]), 3, axis=-1)
            x = (gate * (auto_layer_norm(tok, None, None, 1e-6) * (1 + scale) + shift) + tok)[None]
            for i in range(self.depth):
                x = _masked_block(self.trunk, i, x, mask)
            h = auto_layer_norm(x[0], n["trunk_norm.weight"], n["trunk_norm.bias"], EPS)
            delta = mx.addmm(self.fc2[1], mf.gelu(mx.addmm(self.fc1[1], h, self.fc1[0])), self.fc2[0])
            pred = delta if pred is None else pred + delta
            mx.eval(pred)
        assert pred is not None  # noqa: S101 - at least one iteration
        return mx.concatenate([pred[:, :7], mf.relu(pred[:, 7:])], axis=-1)


# the global blocks and the KV cache ----------------------------------------------------------------------------


def _gblock(sd: Mapping[str, Any], b: str, dt: mx.Dtype) -> dict[str, mx.array]:
    """The global block `b` of `sd` as one block's weights: linear weights `[in, out]`, LayerScale folded.

    The q / k output channels of each head (and the q / k norms with them) are permuted to `[0, 2, .., 62, 1, 3, ..]`:
    RoPE's interleaved pairs `(2 j, 2 j + 1)` become `(j, j + 32)`, which `mlx_vit.rotate` turns.
    """
    c = int(sd[f"{b}.norm1.weight"].shape[0])
    hidden = int(sd[f"{b}.mlp.fc1.weight"].shape[0])
    head = np.concatenate([np.arange(0, HEAD_DIM, 2), np.arange(1, HEAD_DIM, 2)])
    heads = c // HEAD_DIM
    rows = np.concatenate(
        [s * c + h * HEAD_DIM + head for s in (0, 1) for h in range(heads)] + [np.arange(2 * c, 3 * c)]
    )

    def take(k: str) -> np.ndarray:
        return mf.np64(sd[f"{b}.{k}"])

    out: dict[str, mx.array] = {}
    for name in ("norm1", "norm2"):
        for kind in ("weight", "bias"):
            out[f"{name}.{kind}"] = mf.put((c,), dt, lambda k=f"{name}.{kind}": take(k))
    out["qkv.weight"] = mf.put((c, 3 * c), dt, lambda: take("attn.qkv.weight")[rows].T)
    out["qkv.bias"] = mf.put((3 * c,), dt, lambda: take("attn.qkv.bias")[rows])
    for kind in ("weight", "bias"):  # float32 (the statistics and the rotation run in float32)
        out[f"qk_norm.{kind}"] = mf.put(
            (2, HEAD_DIM),
            mx.float32,
            lambda k=kind: np.stack([take(f"attn.q_norm.{k}")[head], take(f"attn.k_norm.{k}")[head]]),
        )
    for dst, src, shape, gamma in (
        ("proj", "attn.proj", (c, c), "ls1.gamma"),
        ("fc1", "mlp.fc1", (c, hidden), None),
        ("fc2", "mlp.fc2", (hidden, c), "ls2.gamma"),
    ):

        def scale(g: str | None = gamma) -> Any:  # noqa: ANN401 - an array or 1
            return take(g) if g is not None and f"{b}.{g}" in sd else 1.0

        out[f"{dst}.weight"] = mf.put(shape, dt, lambda s=src, f=scale: take(f"{s}.weight").T * f())
        out[f"{dst}.bias"] = mf.put((shape[1],), dt, lambda s=src, f=scale: take(f"{s}.bias") * f())
    return out


def _pre(x: mx.array, w: dict[str, mx.array], cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Global block, first half: tokens `[1, N, C]` -> q, k (norm, 3D RoPE) and v `[1, heads, N, 64]`."""
    h = auto_layer_norm(x, w["norm1.weight"], w["norm1.bias"], EPS).astype(w["qkv.weight"].dtype)
    qkv = mx.addmm(w["qkv.bias"], h, w["qkv.weight"])
    n = qkv.shape[1]
    qkv = qkv.reshape(1, n, 3, HEADS, HEAD_DIM).transpose(2, 0, 3, 1, 4)  # [3, 1, heads, N, 64]
    y = qkv[:2].astype(mx.float32)
    y = y - mx.mean(y, axis=-1, keepdims=True)
    y = y * mx.rsqrt(mx.mean(y * y, axis=-1, keepdims=True) + EPS)
    nw, nb = (w[f"qk_norm.{k}"].reshape(2, 1, 1, 1, HEAD_DIM) for k in ("weight", "bias"))
    y = rotate(y * nw + nb, cos, sin).astype(qkv.dtype)
    return y[0], y[1], qkv[2]


def _post(x: mx.array, o: mx.array, w: dict[str, mx.array]) -> mx.array:
    """Global block, second half: the attention output `[1, heads, N, 64]` -> the block's output tokens."""
    n = x.shape[1]
    x = x + mx.addmm(w["proj.bias"], o.transpose(0, 2, 1, 3).reshape(1, n, -1), w["proj.weight"])
    h = auto_layer_norm(x, w["norm2.weight"], w["norm2.bias"], EPS).astype(w["proj.weight"].dtype)
    h = gelu(mx.addmm(w["fc1.bias"], h, w["fc1.weight"]))
    return x + mx.addmm(w["fc2.bias"], h, w["fc2.weight"])


class _Cache:
    """Per-layer k / v buffers `[1, heads, L, 64]` whose live keys are one contiguous slice at every step.

    Layout (tokens): [special tokens of evicted frames (filled right to left) | scale frames | ring of `window` frames].
    """

    def __init__(self, n_img: int, s: int, win: int, p: int, dt: mx.Dtype) -> None:
        """Buffers for `n_img` views of `p` tokens, `s` scale frames and a window of `win` frames."""
        self.s, self.win, self.p, self.evicted = s, win, p, 0
        self.ring = min(win, n_img - s)
        self.spec = SPECIAL * max(0, n_img - s - win)
        total = self.spec + p * (s + self.ring)
        self.k = [mx.zeros((1, HEADS, total, HEAD_DIM), dt) for _ in range(DEPTH)]
        self.v = [mx.zeros((1, HEADS, total, HEAD_DIM), dt) for _ in range(DEPTH)]
        mx.eval(self.k, self.v)

    def step(self, fr: range) -> tuple[slice, slice | None]:
        """Frames `fr` (the scale frames, or one later frame) -> (where their k / v go, the keys they attend to).

        A later frame that makes the oldest of the window leave first copies that frame's special tokens (every
        layer) to the evicted region, so call this once per step, before the layers.
        """
        s, p, spec = self.s, self.p, self.spec
        if fr.start < s:  # the scale frames: bidirectional, fill the scale slots, attend to their own keys
            return slice(spec, spec + p * s), None
        at = spec + p * (s + (fr.start - s) % self.win)
        if fr.start - s >= self.win:  # frame start - win leaves the window: keep its special tokens
            self.evicted += 1
            dst = slice(spec - SPECIAL * self.evicted, spec - SPECIAL * (self.evicted - 1))
            bufs = self.k + self.v
            moved = [mx.contiguous(b[:, :, at : at + SPECIAL]) for b in bufs]
            mx.eval(moved)  # copies, so the buffers are not shared with a view when they are updated in place
            for b, m in zip(bufs, moved, strict=True):
                b[:, :, dst] = m
        put = slice(at, at + p)
        end = spec + p * (s + min(self.ring, max(0, fr.stop - s)))
        return put, slice(spec - SPECIAL * self.evicted, end)


# the network ---------------------------------------------------------------------------------------------------


class MlxLingbotMap:
    """LingBot-Map from the state dict `sd` in `dtype` (the name); `__call__`: the views of one stream."""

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
            (2, 1 + REGISTERS, c),
            dt,
            lambda: np.concatenate(
                [mf.np64(sd[f"{p}.camera_token"])[0], mf.np64(sd[f"{p}.register_token"])[0]], axis=1
            ),
        )
        self.scale = mf.put((2, 1, c), dt, lambda: mf.np64(sd[f"{p}.scale_token"])[0])  # row 0: the scale views
        self.frame = mlx_vggt.Blocks(
            sd,
            f"{p}.frame_blocks",
            DEPTH,
            dt,
            HEADS,
            mx.compile(lambda x, w, cos, sin: block(w, 0, x, HEADS, EPS, (cos, sin))),
        )
        self.glob = [_gblock(sd, f"{p}.global_blocks.{i}", dt) for i in range(DEPTH)]
        self.pre = mx.compile(_pre)
        self.post = mx.compile(_post)
        self.camera = _Camera(sd, dt)
        self.depth = _Head(sd, "depth_head", dt)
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
                chw = np.array(mlx_resize.antialias_bicubic(mx.array(chw[None]), (h0, w0))[0])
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

    def _frame_rope(self, h0: int, w0: int) -> tuple[mx.array, mx.array]:
        """The frame blocks' 2D RoPE tables of one view (identity rows for the special tokens)."""
        return self._cached(("frame", h0, w0), lambda: mlx_vggt.rope(h0, w0, SPECIAL, 1))

    def _rope3d(self, frames: range, h0: int, w0: int) -> tuple[mx.array, mx.array]:
        """The global blocks' 3D RoPE `(cos, sin)` `[len(frames) P, 64]` float32 for the permuted channels.

        Angles `position * THETA^(-2 j / d)` per axis (frame index, row + 6, column + 6; the special tokens at
        0 .. 5 on both spatial axes), in float64 on the host; `[cos, cos]` / `[sin, sin]` for `mlx_vit.rotate`.
        """
        om = [1.0 / THETA ** (np.arange(0, d, 2, dtype=np.float64) / d) for d in FHW]

        def spatial() -> tuple[np.ndarray, np.ndarray]:
            i = np.arange(SPECIAL, dtype=np.float64)
            hh = np.concatenate([i, np.repeat(np.arange(h0, dtype=np.float64) + SPECIAL, w0)])
            ww = np.concatenate([i, np.tile(np.arange(w0, dtype=np.float64) + SPECIAL, h0)])
            ang = np.concatenate([hh[:, None] * om[1], ww[:, None] * om[2]], axis=1)  # [P, 22]
            return np.cos(ang), np.sin(ang)

        cs, sn = self._cached(("spatial", h0, w0), spatial)
        f = np.arange(frames.start, frames.stop, dtype=np.float64)[:, None] * om[0]  # [F, 10]
        n, p = len(frames), cs.shape[0]

        def table(fn: Callable[[np.ndarray], np.ndarray], sp: np.ndarray) -> mx.array:
            t = np.concatenate(
                [np.broadcast_to(fn(f)[:, None], (n, p, f.shape[1])), np.broadcast_to(sp, (n, *sp.shape))], axis=-1
            ).reshape(n * p, -1)
            return mx.array(np.concatenate([t, t], axis=-1).astype(np.float32))

        return table(np.cos, cs), table(np.sin, sn)

    # steps -----------------------------------------------------------------------------------------------------

    def _embed(self, x: mx.array, table: mx.array) -> mx.array:
        """Views `[S, 3, H, W]` in `[0, 1]` -> DINOv2 tokens `[S, 1 + registers + N, C]`."""
        x = ((x - self.mean) / self.std).astype(table.dtype)
        t = patches(x, PATCH) @ self.dino["patch.weight"] + table[1 + REGISTERS :]
        lead = mx.broadcast_to(table[None, : 1 + REGISTERS], (t.shape[0], 1 + REGISTERS, t.shape[-1]))
        return mx.concatenate([lead, t], axis=1)

    def _tokens(self, images: mx.array, frames: range, s: int, table: mx.array) -> mx.array:
        """Views `[F, 3, H, W]` of `frames` -> the aggregator's tokens `[F, 6 + N, C]`.

        The final norm on DINOv2's patch tokens, the camera, register and scale tokens in front of them.
        """
        p = self.dino
        t, _ = self.dino_blocks(self._embed(images, table))
        pt = auto_layer_norm(t[:, 1 + REGISTERS :], p["norm.weight"], p["norm.bias"], DINO_EPS)
        cr = self.special[mx.array([0 if g == 0 else 1 for g in frames])].astype(pt.dtype)
        sc = self.scale[mx.array([0 if g < s else 1 for g in frames])].astype(pt.dtype)
        return mx.concatenate([cr, sc, pt], axis=1)

    def _global(
        self,
        i: int,
        x: mx.array,
        rope: tuple[mx.array, mx.array],
        cache: _Cache | None,
        slots: tuple[slice, slice | None],
    ) -> mx.array:
        """Global block `i` on `[1, N, C]`: its k / v go to the cache slice `put`, it attends to the slice `keys`.

        `keys` None: the scale frames, which attend to their own keys (no read from the cache).
        """
        w = self.glob[i]
        q, k, v = self.pre(x, w, *rope)
        if cache is not None:
            put, keys = slots
            kb, vb = cache.k[i], cache.v[i]
            kb[:, :, put] = k
            vb[:, :, put] = v
            if keys is not None:
                k, v = kb[:, :, keys], vb[:, :, keys]
        return self.post(x, mlx_core.attention(q, k, v, scale=HEAD_DIM**-0.5), w)

    def _view(
        self,
        t: mx.array,
        frame_rope: tuple[mx.array, mx.array],
        rope: tuple[mx.array, mx.array],
        cache: _Cache | None,
        slots: tuple[slice, slice | None],
    ) -> tuple[list[mx.array], mx.array]:
        """The 24 block pairs on the tokens `[F, P, C]` of a step, one block in flight.

        Returns `cat[frame, global]` patch tokens of the head layers and the last layer's camera tokens `[F, 2 C]`.
        """
        feats: list[mx.array] = []
        prev = None
        for i in range(DEPTH):
            f = self.frame.fn(t, self.frame.weights[i], *frame_rope)
            t = self._global(i, f.reshape(1, -1, f.shape[-1]), rope, cache, slots).reshape(f.shape)
            keep: list[mx.array] = [] if cache is None else [cache.k[i], cache.v[i]]
            if i in LAYERS:
                feats.append(mx.concatenate([f[:, SPECIAL:], t[:, SPECIAL:]], axis=-1))
                keep.append(feats[-1])
            if i == DEPTH - 1:
                keep.append(mx.concatenate([f[:, 0], t[:, 0]], axis=-1))
            mx.async_eval(t, *keep)
            if prev is not None:
                mx.eval(prev)
            prev = t
        mx.eval(prev)
        return feats, keep[-1]

    def _heads(
        self, pend: list[list[mx.array]], pos: list[tuple[mx.array, mx.array]], full: tuple[mx.array, mx.array]
    ) -> list[tuple[mx.array, mx.array]]:
        """The depth head on the pending views (`pend`: per head layer the views' tokens), `FRAMES` views per call."""
        toks = [mx.concatenate(x) if len(x) > 1 else x[0] for x in pend]
        for x in pend:
            x.clear()
        return [self.depth([x[c0 : c0 + FRAMES] for x in toks], pos, full) for c0 in range(0, toks[0].shape[0], FRAMES)]

    def _run(self, images: mx.array, scale_frames: int, window: int) -> tuple[mx.array, mx.array, mx.array]:
        n_img, _, h, w = images.shape
        h0, w0 = h // PATCH, w // PATCH
        s = min(scale_frames, n_img)
        cache = _Cache(n_img, s, window, SPECIAL + h0 * w0, self.dtype) if n_img > s else None
        table, frame_rope, full = self._dino_table(h0, w0), self._frame_rope(h0, w0), self._pos(128, h, w)
        pos = [self._pos(d, h0, w0) for d in self.depth.dims]
        cams: list[mx.array] = []
        pend: list[list[mx.array]] = [[] for _ in LAYERS]
        pending = 0
        out: list[tuple[mx.array, mx.array]] = []
        for fr in [range(s)] + [range(g, g + 1) for g in range(s, n_img)]:
            t = self._tokens(images[fr.start : fr.stop], fr, s, table)
            slots = (slice(0), None) if cache is None else cache.step(fr)
            feats, cam = self._view(t, frame_rope, self._rope3d(fr, h0, w0), cache, slots)
            for x, f in zip(pend, feats, strict=True):
                x.append(f)
            cams.append(cam)
            pending += len(fr)
            if fr.stop < n_img and pending >= CHUNK:
                out += self._heads(pend, pos, full)
                pending = 0
        cache = None  # free the buffers before the heads of the last views
        if pending:
            out += self._heads(pend, pos, full)
        pose = self.camera(mx.concatenate(cams) if len(cams) > 1 else cams[0], s)
        depth = mx.concatenate([d for d, _ in out]) if len(out) > 1 else out[0][0]
        conf = mx.concatenate([c for _, c in out]) if len(out) > 1 else out[0][1]
        mx.eval(pose, depth, conf)
        return pose, depth, conf

    def __call__(self, images: mx.array, scale_frames: int, window: int) -> tuple[mx.array, mx.array, mx.array]:
        """Views `[S, 3, H, W]` float32 in `[0, 1]` (H, W multiples of 14) -> (pose encodings, depth, confidence).

        The pose encodings are `[S, 9]`, depth and confidence `[S, H, W]` (float32, evaluated), streamed as `model.py`.
        """
        mf.options(half_wino_f32=self.dtype == mx.float16)
        return steps(self._run, images, scale_frames, window)
