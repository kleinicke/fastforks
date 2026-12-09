"""VGGT-Omega on Apple MLX, written in `mlx.core` operations: `MlxVggtOmega(sd, dtype)(images)`.

The maths of `VGGTOmega.forward` (camera and dense depth heads) on all views of one scene, built from the state dict:

- the DINOv3 ViT-L/16 trunk with its class token and 4 storage tokens (no position table, the patch embedding one
  matmul, RoPE from the trunk's own `periods` on the patch tokens, the k-bias mask folded into the qkv bias, the
  LayerScale a float32 product: folded into float16 weights the first MLPs' outputs overflow; every block's residual
  stream is float32, the GEMMs run in the weights' dtype), its final norm on the patch tokens, the aggregator's
  camera and register tokens (one row for the first view, one for the others) in front of them;
- the 24 frame / inter-frame block pairs: the frame blocks on each view's tokens with the aggregator's RoPE on the
  patch tokens and per-head q / k LayerNorms, the inter-frame blocks without RoPE on all views at once, except
  blocks 2, 6, 9, 14 and 20: those attend between the camera and register tokens of all views only (the patch tokens
  pass unchanged); the layers 4, 11, 17 and 23, each frame output beside its inter-frame output, are the heads' input;
- the camera head (float32 token stream): the token norm, the 4-block trunk over the camera and register tokens of all
  views (one sequence), the norm on the camera tokens, the pose MLP (no refinement steps);
- the dense head on chunks of views: per layer a LayerNorm, the projection, the sine position embedding (0.1), the
  resize (transposed convs as one matmul and a pixel shuffle, a stride-2 conv), the fusion blocks (ReLU'd residual
  units, the 1 x 1 output conv before the bilinear resize it commutes with) down to 1/4 of the image size, the
  position embedding again, the two 1 x 1 prediction convs as one float32 matmul, the pixel shuffle by 4 and the
  activations (`exp`, `1 + exp`) in float32.

The image mean and standard deviation are folded into the first step; the caller resizes the views to the network
size (multiples of 16).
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
from fastforks.shared.mlx_vit import attention, gelu, patches, rope_tables

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from fastforks.shared.mlx_flow import Conv

__all__ = ["LAYOUT", "SOURCES", "MlxVggtOmega"]

LAYOUT = "vggt-omega-mlx-3"
SOURCES = (Path(__file__), Path(mf.__file__))

PATCH = 16
STORAGE = 4  # DINOv3's storage tokens (after the class token)
REGISTERS = 16  # the aggregator's register tokens
SPECIAL = 1 + REGISTERS  # camera token and registers in front of each view's patch tokens
DEPTH = 24  # frame / inter-frame block pairs, and the trunk's blocks
REGISTER_BLOCKS = frozenset({2, 6, 9, 14, 20})  # inter-frame blocks over the camera and register tokens only
LAYERS = (4, 11, 17, 23)  # 0-based aggregator blocks the heads read
HEADS, EPS = 16, 1e-5
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics (`_RESNET_MEAN` / `_RESNET_STD`)
SHUFFLE = 4  # the dense head's pixel shuffle (patch 16 / 4)
# views per dense-head chunk (upstream: 8); 8 views at 320 x 512, float16: dense peak 2444 / 1254 / 582 MB at 4 / 2 / 1
FRAMES = 1
TABLES = 16  # tables kept (several per grid size, least recently used dropped)


# weights ---------------------------------------------------------------------------------------------------------


def _block(sd: Mapping[str, Any], b: str, o: str, dt: mx.Dtype, out: dict[str, mx.array]) -> None:
    """The block `b` of `sd` as `_blk`'s `<o>.*` in `out`.

    Linear weights `[in, out]`, the qkv bias times its mask (`LinearKMaskedBias`), the LayerScale gammas (float32),
    per-head q / k LayerNorms (float32) where the block has them.
    """
    c = int(sd[f"{b}.norm1.weight"].shape[0])
    hidden = int(sd[f"{b}.mlp.fc1.weight"].shape[0])

    def take(k: str) -> np.ndarray:
        return mf.np64(sd[f"{b}.{k}"])

    for name in ("norm1", "norm2"):
        for kind in ("weight", "bias"):
            out[f"{o}.{name}.{kind}"] = mf.put((c,), dt, lambda k=f"{name}.{kind}": take(k))
    masked = f"{b}.attn.qkv.bias_mask" in sd
    out[f"{o}.qkv.weight"] = mf.put((c, 3 * c), dt, lambda: take("attn.qkv.weight").T)
    out[f"{o}.qkv.bias"] = mf.put(
        (3 * c,), dt, lambda: take("attn.qkv.bias") * (take("attn.qkv.bias_mask") if masked else 1.0)
    )
    for kind in ("weight", "bias") if f"{b}.attn.q_norm.weight" in sd else ():  # float32: `mlx_vit.attention`'s
        d = int(sd[f"{b}.attn.q_norm.weight"].shape[0])
        out[f"{o}.qk_norm.{kind}"] = mf.put(
            (2, d), mx.float32, lambda k=kind: np.stack([take(f"attn.q_norm.{k}"), take(f"attn.k_norm.{k}")])
        )
    for dst, src, shape in (
        ("proj", "attn.proj", (c, c)),
        ("fc1", "mlp.fc1", (c, hidden)),
        ("fc2", "mlp.fc2", (hidden, c)),
    ):
        out[f"{o}.{dst}.weight"] = mf.put(shape, dt, lambda s=src: take(f"{s}.weight").T)
        out[f"{o}.{dst}.bias"] = mf.put((shape[1],), dt, lambda s=src: take(f"{s}.bias"))
    for n in ("ls1", "ls2"):  # float32: the fc2 output times its gamma (up to 7) overflows float16, so not folded
        if f"{b}.{n}.gamma" in sd:
            out[f"{o}.{n}"] = mf.put((c,), mx.float32, lambda n=n: take(f"{n}.gamma"))


def _blk(w: dict[str, mx.array], x: mx.array, rope: tuple[mx.array, mx.array] | None = None) -> mx.array:
    """One pre-norm block on the float32 tokens `x` `[B, N, C]` with the weights `w` (`blocks.0.*`).

    The GEMMs run in the weights' dtype, the residual stream and the LayerScale products in float32 (the first MLPs'
    outputs reach thousands, beyond float16).
    """
    p = "blocks.0."
    dt = w[p + "qkv.weight"].dtype
    norm = (w[p + "qk_norm.weight"], w[p + "qk_norm.bias"]) if p + "qk_norm.weight" in w else None
    h = auto_layer_norm(x, w[p + "norm1.weight"], w[p + "norm1.bias"], EPS).astype(dt)
    h = attention(mx.addmm(w[p + "qkv.bias"], h, w[p + "qkv.weight"]), HEADS, rope, norm, fused=True)
    h = mx.addmm(w[p + "proj.bias"], h, w[p + "proj.weight"]).astype(mx.float32)
    x = x + (h * w[p + "ls1"] if p + "ls1" in w else h)
    h = auto_layer_norm(x, w[p + "norm2.weight"], w[p + "norm2.bias"], EPS).astype(dt)
    h = mx.addmm(w[p + "fc2.bias"], gelu(mx.addmm(w[p + "fc1.bias"], h, w[p + "fc1.weight"])), w[p + "fc2.weight"])
    h = h.astype(mx.float32)
    return x + (h * w[p + "ls2"] if p + "ls2" in w else h)


class _Blocks:
    """The blocks of `p` (`_chain`) as one compiled block function, one in flight (`mlx_vit.Stepped`'s scheme)."""

    def __init__(self, p: dict[str, mx.array], depth: int) -> None:
        """`p`: `blocks.<i>.*` for `i < depth`."""
        self.weights = [_one(p, i) for i in range(depth)]
        self.fn = mx.compile(_blk)

    def __call__(self, t: mx.array, rope: tuple[mx.array, mx.array] | None = None) -> mx.array:
        """The tokens after the last block."""
        prev = None
        for w in self.weights:
            t = self.fn(w, t, rope)
            mx.async_eval(t)
            if prev is not None:
                mx.eval(prev)
            prev = t
        return t


def _chain(sd: Mapping[str, Any], prefix: str, depth: int, dt: mx.Dtype) -> dict[str, mx.array]:
    """`prefix.<i>` for `i < depth` as `blocks.<i>.*` (`_Blocks`' layout)."""
    out: dict[str, mx.array] = {}
    for i in range(depth):
        _block(sd, f"{prefix}.{i}", f"blocks.{i}", dt, out)
    return out


def _compiled(*, rope: bool) -> Callable[..., mx.array]:
    """One compiled block `fn(x, weights[, cos, sin])` (the weights are arguments: a trace per input shape)."""

    def with_rope(x: mx.array, w: dict[str, mx.array], cos: mx.array, sin: mx.array) -> mx.array:
        return _blk(w, x, (cos, sin))

    def plain(x: mx.array, w: dict[str, mx.array]) -> mx.array:
        return _blk(w, x)

    return mx.compile(with_rope if rope else plain)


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
    """`ResidualConvUnit` (a ReLU that does not work in place): `conv2(relu(conv1(relu(x)))) + x`."""
    return c2(mf.relu(c1(mf.relu(x)))) + x


class _Dense:
    """`DenseHead`: the aggregator's layers `[S, N, 2 C]` -> the activated depth and confidence maps (float32)."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert `dense_head.*`."""
        p = "dense_head"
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
        o = int(sd[f"{p}.proj.weight"].shape[0])  # depth and confidence maps: `SHUFFLE^2` channels each
        k = int(sd[f"{p}.proj.weight"].shape[1])
        f32 = mx.float32  # the last 1 x 1 convs, as one matmul: float32
        self.w3 = mf.put(
            (k, 2 * o),
            f32,
            lambda: np.concatenate([mf.np64(sd[f"{p}.{n}.weight"])[:, :, 0, 0] for n in ("proj", "proj_conf")]).T,
        )
        self.b3 = mf.put(
            (2 * o,), f32, lambda: np.concatenate([mf.np64(sd[f"{p}.{n}.bias"]) for n in ("proj", "proj_conf")])
        )
        self.dims = [c.out for c in self.proj]
        self.fused = int(sd[f"{p}.scratch.layer1_rn.weight"].shape[0])
        self.maps = stepped(self._maps)
        self.fuse = stepped(self._fuse)
        self.tail = stepped(self._tail)

    def norm(self, t: mx.array) -> mx.array:
        """The layer norm of a layer's tokens, in the run dtype."""
        return auto_layer_norm(t, self.nw, self.nb, EPS).astype(self.nw.dtype)

    def _maps(self, toks: list[mx.array], pos: list[tuple[mx.array, mx.array]]) -> list[mx.array]:
        """The 4 layers' patch tokens `[S, h0 w0, 2 C]` -> their resized maps through `layer<i>_rn`."""
        maps = []
        for i, t in enumerate(toks):
            xp, yp = pos[i]
            x = t.reshape(t.shape[0], yp.shape[1], xp.shape[2], -1)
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
        out = self.outs[i](_rcu(*u2, out))  # the 1 x 1 conv commutes with the resize
        if (out.shape[1], out.shape[2]) != size:
            out = sdh.bilinear(out, *size, align=True)
        return out

    def _fuse(self, rn: list[mx.array]) -> mx.array:
        """The fusion path -> `[S, 4 h0, 4 w0, features]`."""
        size = [(m.shape[1], m.shape[2]) for m in rn]
        x = self._block(3, None, rn[3], size[2])
        x = self._block(2, x, rn[2], size[1])
        x = self._block(1, x, rn[1], size[0])
        return self._block(0, x, rn[0], size[0])

    def _tail(self, x: mx.array, xp: mx.array, yp: mx.array) -> tuple[mx.array, mx.array]:
        """The features -> position embedding, the prediction convs, shuffle, activations: (depth, confidence)."""
        x = _add_pos(x, xp, yp).astype(mx.float32)
        n, h, w, k = x.shape
        y = mx.addmm(self.b3, x.reshape(-1, k), self.w3).reshape(n, h, w, 2, SHUFFLE, SHUFFLE)
        y = mx.exp(y).transpose(0, 1, 4, 3, 2, 5)  # [n, h, i, 2, w, j]: row `h SHUFFLE + i`, column `w SHUFFLE + j`
        y = y.reshape(n, h * SHUFFLE, 2, w * SHUFFLE)
        return y[:, :, 0, :, None], 1 + y[:, :, 1]

    def __call__(
        self, toks: list[mx.array], pos: list[tuple[mx.array, mx.array]], full: tuple[mx.array, mx.array]
    ) -> tuple[mx.array, mx.array]:
        """Patch tokens of the 4 layers of a chunk of views -> (depth `[S, H, W, 1]`, confidence `[S, H, W]`)."""
        return self.tail(self.fuse(self.maps(toks, pos)), *full)


class _Camera:
    """`CameraHead`: the last layer's camera and register tokens `[S, 17, 2 C]` -> the pose encoding `[S, 9]`."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert `camera_head.*` (the trunk's blocks in `dt`, the small layers in float32)."""
        p = "camera_head"
        f32 = mx.float32
        c = int(sd[f"{p}.token_norm.weight"].shape[0])
        self.trunk = _chain(sd, f"{p}.trunk", 4, dt)
        self.steps = _Blocks(self.trunk, 4)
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

        self.fc1, self.fc2 = linear(f"{p}.camera_branch.0"), linear(f"{p}.camera_branch.2")

    def __call__(self, tokens: mx.array) -> mx.array:
        """`[S, 17, 2 C]` -> `pose_enc` `[S, 9]`: translation, quaternion, field of view (ReLU + 0.01)."""
        n = self.norms
        s = tokens.shape[0]
        tok = auto_layer_norm(tokens.astype(mx.float32), n["token_norm.weight"], n["token_norm.bias"], EPS)
        x = self.steps(tok.reshape(1, s * SPECIAL, -1))
        h = auto_layer_norm(x.reshape(s, SPECIAL, -1)[:, 0], n["trunk_norm.weight"], n["trunk_norm.bias"], EPS)
        raw = mx.addmm(self.fc2[1], mf.gelu(mx.addmm(self.fc1[1], h, self.fc1[0])), self.fc2[0])
        return mx.concatenate([raw[:, :7], mf.relu(raw[:, 7:]) + 0.01], axis=-1)


class _Aggregator:
    """The frame and inter-frame blocks (`aggregator.frame_blocks.<i>`, `aggregator.inter_frame_blocks.<i>`)."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert the 24 pairs."""
        p = "aggregator"
        frame, inter = _chain(sd, f"{p}.frame_blocks", DEPTH, dt), _chain(sd, f"{p}.inter_frame_blocks", DEPTH, dt)
        self.frame = [_one(frame, i) for i in range(DEPTH)]
        self.inter = [_one(inter, i) for i in range(DEPTH)]
        self.rope = _compiled(rope=True)
        self.plain = _compiled(rope=False)

    def __call__(
        self,
        t: mx.array,
        rope: tuple[mx.array, mx.array],
        layers: Sequence[int],
        post: Callable[[mx.array], mx.array],
    ) -> tuple[list[mx.array], mx.array]:
        """Tokens `[S, P, C]` -> the heads' inputs at each of `layers` and the last one's special tokens.

        The layer's output is `cat[frame block output, inter-frame block output]` `[S, P, 2 C]`: `post` of it without
        the special tokens (so only that stays alive, not the float32 stream), and its raw special tokens
        `[S, 17, 2 C]` for the last layer. `layers`: 0-based block indices; `rope` `[P, d]`: the frame blocks' tables
        (identity rows for the special tokens).
        """
        s, p, c = t.shape
        out, special, prev = [], None, None
        for i, (wf, wi) in enumerate(zip(self.frame, self.inter, strict=True)):
            if i > max(layers):
                break
            fr = self.rope(t, wf, *rope)
            mx.async_eval(fr)
            if prev is not None:
                mx.eval(prev)
            if i in REGISTER_BLOCKS:  # the camera and register tokens of all views attend to each other
                sp = self.plain(fr[:, :SPECIAL].reshape(1, s * SPECIAL, c), wi).reshape(s, SPECIAL, c)
                t = mx.concatenate([sp, fr[:, SPECIAL:]], axis=1)
            else:
                t = self.plain(fr.reshape(1, s * p, c), wi).reshape(s, p, c)
            mx.async_eval(t)
            mx.eval(fr)
            prev = t
            if i in layers:
                cat = mx.concatenate([fr, t], axis=-1)
                out.append(post(cat[:, SPECIAL:]))
                mx.async_eval(out[-1])
                special = cat[:, :SPECIAL]
        assert special is not None  # noqa: S101 - `layers` is not empty
        mx.eval(special)
        return out, special


def _one(weights: dict[str, mx.array], i: int) -> dict[str, mx.array]:
    """Block `i` of a `_chain` as `blocks.0.*` (one compiled function for every block)."""
    k = f"blocks.{i}."
    return {"blocks.0." + n[len(k) :]: v for n, v in weights.items() if n.startswith(k)}


class MlxVggtOmega:
    """VGGT-Omega from the state dict `sd` in `dtype` (the name); `__call__`: the views of one scene."""

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        p = "aggregator.patch_embed"
        c = int(sd[f"{p}.cls_token"].shape[-1])

        def take(k: str) -> np.ndarray:
            return mf.np64(sd[k])

        self.patch_w = mf.put(
            (PATCH * PATCH * 3, c),
            dt,
            lambda: take(f"{p}.patch_embed.proj.weight").transpose(2, 3, 1, 0).reshape(-1, c),
        )
        self.patch_b = mf.put((c,), dt, lambda: take(f"{p}.patch_embed.proj.bias"))
        self.lead = mf.put(  # class token and storage tokens: no position embedding (RoPE only)
            (1 + STORAGE, c), dt, lambda: np.concatenate([take(f"{p}.cls_token")[0], take(f"{p}.storage_tokens")[0]])
        )
        self.norm_w = mf.put((c,), dt, lambda: take(f"{p}.norm.weight"))
        self.norm_b = mf.put((c,), dt, lambda: take(f"{p}.norm.bias"))
        self.special = mf.put(  # row 0: the first view's camera and register tokens, row 1: every other view's
            (2, SPECIAL, c),
            dt,
            lambda: np.concatenate([take("aggregator.camera_token")[0], take("aggregator.register_token")[0]], axis=1),
        )
        self.periods = {
            "trunk": mf.put((16,), f32, lambda: take(f"{p}.rope_embed.periods")),
            "aggregator": mf.put((16,), f32, lambda: take("aggregator.rope_embed.periods")),
        }
        self.trunk = _Blocks(_chain(sd, f"{p}.blocks", DEPTH, dt), DEPTH)
        self.agg = _Aggregator(sd, dt)
        self.camera = _Camera(sd, dt)
        self.dense = _Dense(sd, dt)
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

    def _rope(self, which: str, h0: int, w0: int, prefix: int) -> tuple[mx.array, mx.array]:
        """`RopePositionEmbedding` (`normalize_coords="max"`) of the `h0` x `w0` grid with the `periods` of `which`.

        Float32 `(cos, sin)` `[prefix + h0 w0, 64]`, identity rows for the `prefix` tokens in front of the patches.
        """

        def make() -> tuple[mx.array, mx.array]:
            periods = np.array(self.periods[which]).astype(np.float64)
            m = max(h0, w0)
            ch, cw = (2.0 * (np.arange(n, dtype=np.float64) + 0.5) / m - 1.0 for n in (h0, w0))
            hh, ww = np.meshgrid(ch, cw, indexing="ij")
            coords = np.stack([hh.reshape(-1), ww.reshape(-1)], axis=-1)  # [h0 w0, 2]
            ang = (2.0 * np.pi * coords[:, :, None] / periods).reshape(h0 * w0, -1)  # [h0 w0, 32]: rows, columns
            ang = np.tile(ang, (1, 2))
            cos, sin = (mx.array(f(ang).astype(np.float32)) for f in (np.cos, np.sin))
            return rope_tables(cos, sin, prefix)

        return self._cached(("rope", which, h0, w0), make)

    def _pos(self, d: int, h: int, w: int) -> tuple[mx.array, mx.array]:
        """The position embedding of `d` channels on an `h` x `w` grid (aspect `w / h`): `(xp, yp)` for `_add_pos`."""

        def make() -> tuple[mx.array, mx.array]:
            xe, ye = _uv_axes(d, h, w, w / h)
            return (
                mx.array(xe.astype(np.float32)).astype(self.dtype).reshape(1, 1, w, -1),
                mx.array(ye.astype(np.float32)).astype(self.dtype).reshape(1, h, 1, -1),
            )

        return self._cached(("pos", d, h, w), make)

    # steps -----------------------------------------------------------------------------------------------------

    def _embed(self, x: mx.array) -> mx.array:
        """Views `[S, 3, H, W]` in `[0, 1]` -> the trunk's tokens `[S, 1 + storage + N, C]`."""
        x = ((x - self.mean) / self.std).astype(self.dtype)
        t = patches(x, PATCH) @ self.patch_w + self.patch_b
        lead = mx.broadcast_to(self.lead[None], (t.shape[0], *self.lead.shape))
        return mx.concatenate([lead, t], axis=1).astype(mx.float32)

    def _tokens(self, t: mx.array) -> mx.array:
        """The final norm on the trunk's patch tokens, the aggregator's special tokens before them: `[S, 17 + N, C]`."""
        s = t.shape[0]
        pt = auto_layer_norm(t[:, 1 + STORAGE :], self.norm_w, self.norm_b, EPS)
        sp = self.special.astype(pt.dtype)
        sp = mx.concatenate([sp[:1], mx.broadcast_to(sp[1:], (s - 1, *sp.shape[1:]))]) if s > 1 else sp[:1]
        return mx.concatenate([sp, pt], axis=1)

    def _run(self, images: mx.array) -> dict[str, mx.array]:
        s, _, h, w = images.shape
        h0, w0 = h // PATCH, w // PATCH
        t = self.trunk(self._embed(images), self._rope("trunk", h0, w0, 1 + STORAGE))
        t = self._tokens(t)
        hs, special = self.agg(t, self._rope("aggregator", h0, w0, SPECIAL), LAYERS, self.dense.norm)
        del t
        pose = self.camera(special)
        mx.eval(pose)
        pos = [self._pos(d, h0, w0) for d in self.dense.dims]
        full = self._pos(self.dense.fused, SHUFFLE * h0, SHUFFLE * w0)
        parts = [self.dense([x[c0 : c0 + FRAMES] for x in hs], pos, full) for c0 in range(0, s, FRAMES)]
        del hs, special
        vals, conf = zip(*parts, strict=True)
        out = {
            "pose_enc": pose,
            "depth": mx.concatenate(vals) if len(vals) > 1 else vals[0],
            "depth_conf": mx.concatenate(conf) if len(conf) > 1 else conf[0],
        }
        mx.eval(out)
        return out

    def __call__(self, images: mx.array) -> dict[str, mx.array]:
        """Views `[S, 3, H, W]` float32 in `[0, 1]` (H, W multiples of 16) -> upstream's prediction, evaluated.

        `pose_enc` `[S, 9]`, `depth` `[S, H, W, 1]`, `depth_conf` `[S, H, W]`.
        """
        mf.options(half_wino_f32=self.dtype == mx.float16)
        return steps(self._run, images)
