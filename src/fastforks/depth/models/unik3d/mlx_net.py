"""UniK3D on Apple MLX (`device="mlx"`), channels-last and torch-free: NumPy weights and images in, MLX arrays out.

`UniK3D.infer` with the demo settings (see `model`), written out in `mlx.core` operations instead of replayed from an
exported graph (the export was most of a 3.9 s first call at 994 x 1482 whose network runs in ~0.95 s):

- *Input.* Normalise, zero-pad in the normalised space (to the aspect-ratio bounds) and resize bilinearly to the
  network size are one gather-and-lerp per axis, the padding folded into the taps (`mlx_resample`).
- *Encoder.* The shared DINOv2 blocks (`fastforks.shared.mlx_vit`, LayerScale folded; upstream's eps 1e-5), the
  position table as upstream's (bicubic by output size, float32 on the host, kept per grid).
- *Angular module* (without given intrinsics), the camera rays and the ray embedding in float32: 18 camera tokens,
  then per pixel the trigonometry and the spherical harmonics; the antialiased downsampling of the rays to the token
  grid is two matrix products.
- *Attention blocks* with their LayerNorms' affines folded into the projections after them, LayerScale into the last
  ones.
- *Decoder.* The kernel == stride transposed convolutions as one GEMM and a depth-to-space, the residual units' gamma
  folded into their second conv, 1x1 convs as GEMMs, the 3x3 ones through the shared conv core (its channel padding
  onto MLX's fast tiles), the bilinear resizes on the shared kernel (`bilinear_nhwc`); the two heads' LayerNorm +
  Linear as one GEMM of the shared normalised features.
- *Output.* `points = rays * exp(clip(log radius) + 2)` and the confidence are resized bilinearly from the network
  size to the padded size and cropped (one gather-and-lerp per axis, the crop folded into the taps).

The run dtype covers the encoder and the radial module (the torch fp16 runner's pure-fp16 encoder and decoder); the
camera part stays float32.
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx import ops
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_convcore as cc
from fastforks.shared.mlx_resample import Taps, lerp, resize_taps
from fastforks.shared.mlx_resample import rays as pinhole_rays
from fastforks.shared.mlx_resize import antialias_weights, bicubic_host
from fastforks.shared.mlx_vit import block, dinov2_params, gelu

from .params import HEADS, HIDDEN, LAYERS, PATCH, SH_PARAMS, UPS, rsh_terms

if TYPE_CHECKING:
    from .params import Geometry

__all__ = ["LAYOUT", "Engine", "fp32", "prepare"]

LAYOUT = "unik3d-v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
ENCODER_HEADS = 16  # attention heads of ViT-L
EPS = 1e-5  # every LayerNorm (the encoder's set by upstream, the decoder's torch's default)
SLOPE = 0.01  # nn.LeakyReLU default
TABLES = 4  # position tables kept (one per token grid, least recently used dropped)
ONE, ZERO = (1, 1), (0, 0)
_HOST = ("pos.cls", "pos.grid", "patch.bias")  # float32 arrays for the position tables

leaky = mx.compile(lambda x: mx.maximum(x, SLOPE * x), shapeless=True)


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype: the host tables and the camera part."""
    return k in _HOST or k.startswith("cam.")


# ------------------------------------------------------------------------------------------------ conversion
def _a(v: np.ndarray) -> mx.array:
    return mx.array(np.ascontiguousarray(v, dtype=np.float32))


def _scale(g: np.ndarray | float) -> np.ndarray:
    return np.reshape(g, (-1, 1))


def _fold(
    s: dict[str, np.ndarray], norm: str, lin: str, gamma: np.ndarray | float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """`lin(norm(x)) * gamma` as `(weight [C, O], bias [O])` on the affine-free normalised `x`."""
    w = s[lin + ".weight"] * _scale(gamma)
    b = w @ s[norm + ".bias"] + (s[lin + ".bias"] * gamma if lin + ".bias" in s else 0.0)
    return (w * s[norm + ".weight"][None]).T, b


def _fold_into(out: dict[str, mx.array], k: str, s: dict[str, np.ndarray], norm: str, lin: str) -> None:
    w, b = _fold(s, norm, lin)
    out[k + ".weight"], out[k + ".bias"] = _a(w), _a(b)


def _linear(out: dict[str, mx.array], k: str, s: dict[str, np.ndarray], name: str) -> None:
    out[k + ".weight"], out[k + ".bias"] = _a(s[name + ".weight"].T), _a(s[name + ".bias"])


def _conv(
    out: dict[str, mx.array], k: str, s: dict[str, np.ndarray], name: str, gamma: np.ndarray | None = None
) -> None:
    """A convolution as `[O, kh, kw, I]`, scaled per output channel by `gamma`."""
    g = np.ones(s[name + ".weight"].shape[0]) if gamma is None else gamma.reshape(-1)
    out[k + ".weight"] = _a((s[name + ".weight"] * g[:, None, None, None]).transpose(0, 2, 3, 1))
    out[k + ".bias"] = _a(s[name + ".bias"] * g)


def _attention(out: dict[str, mx.array], k: str, s: dict[str, np.ndarray], name: str, *, scaled: bool) -> None:
    """`AttentionBlock` `name`: norms folded into q / kv / mlp1, the two LayerScales (if `scaled`) into out / mlp2."""
    g1, g2 = (s[name + ".ls1_1.gamma"], s[name + ".ls2.gamma"]) if scaled else (1.0, 1.0)
    _fold_into(out, k + ".q", s, name + ".norm_attnx", name + ".q")
    _fold_into(out, k + ".kv", s, name + ".norm_attnctx", name + ".kv")
    _fold_into(out, k + ".mlp1", s, name + ".mlp.norm", name + ".mlp.proj1")
    out[k + ".out"] = _a((s[name + ".out.weight"] * _scale(g1)).T)
    out[k + ".mlp2.weight"] = _a((s[name + ".mlp.proj2.weight"] * _scale(g2)).T)
    out[k + ".mlp2.bias"] = _a(s[name + ".mlp.proj2.bias"] * g2)


def prepare(state: dict[str, Any]) -> dict[str, mx.array]:
    """Checkpoint arrays (upstream names) -> the float32 arrays `Engine` uses; empties `state`."""
    vit = {k.removeprefix("pixel_encoder."): state.pop(k) for k in list(state) if k.startswith("pixel_encoder.")}
    vit.pop("register_tokens", None)  # unused: no register tokens
    vit.pop("mask_token", None)
    out = dinov2_params(vit, PATCH)
    s = {k.removeprefix("pixel_decoder."): f64(v) for k, v in state.items() if k.startswith("pixel_decoder.")}
    state.clear()
    for i in range(len(LAYERS)):
        _linear(out, f"in{i}", s, f"input_adapter.input_adapters.{i}")
        _linear(out, f"cam.tok{i}", s, f"camera_token_adapter.input_adapters.{i}")
    ang = "angular_module"
    for j in (1, 2):
        _attention(out, f"cam.a{j}", s, f"{ang}.aggregate{j}", scaled=True)
    out["cam.pos"] = _a(s[f"{ang}.latents_pos"][0])
    for i, (proj, mlp) in enumerate(
        zip(("pin", "deg1", "deg2", "deg3"), ("pinhole", "deg1", "deg2", "deg3"), strict=True)
    ):
        out[f"cam.proj{i}.weight"] = _a(s[f"{ang}.project_{proj}.weight"].T)
        _fold_into(out, f"cam.out{i}.fc1", s, f"{ang}.out_{mlp}.norm", f"{ang}.out_{mlp}.proj1")
        _linear(out, f"cam.out{i}.fc2", s, f"{ang}.out_{mlp}.proj2")
    rad = "radial_module"
    for i in range(len(LAYERS)):
        _attention(out, f"prompt{i}", s, f"{rad}.prompt_camera.{i}.layers.0", scaled=False)
    _linear(out, "latents", s, f"{rad}.to_latents")
    for i in range(len(UPS)):
        t = s[f"{rad}.process_features.{i}.weight"]  # ConvTranspose2d [I, O, k, k] -> [I, (a, b, O)]
        out[f"pf{i}.weight"] = _a(t.transpose(0, 2, 3, 1).reshape(t.shape[0], -1))
        out[f"pf{i}.bias"] = _a(np.tile(s[f"{rad}.process_features.{i}.bias"], t.shape[2] * t.shape[3]))
        for j in range(2):  # the residual conv units: gamma folded into the second conv
            r = f"{rad}.ups.{i}.convs.{j}"
            _conv(out, f"up{i}.{j}.c1", s, r + ".conv1")
            _conv(out, f"up{i}.{j}.c2", s, r + ".conv2", s[r + ".gamma"])
        out[f"up{i}.out.weight"] = _a(s[f"{rad}.ups.{i}.up.0.weight"][:, :, 0, 0].T)
        out[f"up{i}.out.bias"] = _a(s[f"{rad}.ups.{i}.up.0.bias"])
    fused: list[tuple[np.ndarray, np.ndarray]] = []
    for name, mlp, lr, hr in (
        ("depth", "depth_mlp.2", "to_depth_lr", "to_depth_hr"),
        ("conf", "confidence_mlp", "to_confidence_lr", "to_confidence_hr"),
    ):
        fused.append(_fold(s, f"{rad}.{mlp}.0", f"{rad}.{mlp}.1"))
        _conv(out, f"{name}.lr", s, f"{rad}.{lr}")
        _conv(out, f"{name}.hr", s, f"{rad}.{hr}.0")
        out[f"{name}.last.weight"] = _a(s[f"{rad}.{hr}.2.weight"][:, :, 0, 0].T)
        out[f"{name}.last.bias"] = _a(s[f"{rad}.{hr}.2.bias"])
    out["heads.lin.weight"] = _a(np.concatenate([w for w, _ in fused], axis=1))  # both heads' Linear: [128, 2 * 128]
    out["heads.lin.bias"] = _a(np.concatenate([b for _, b in fused]))
    return out


# ------------------------------------------------------------------------------------------------ tables
class Grid(NamedTuple):
    """The host-built tables of one network size."""

    xs: mx.array  # pixel centres of the network grid `[nw]`, `[nh]`
    ys: mx.array
    ah: mx.array  # antialiased bilinear matrices network -> token grid `[h, nh]`, `[w, nw]`
    aw: mx.array
    scales: mx.array  # the ray embedding's band frequencies `[256]`


class Taps4(NamedTuple):
    """The resize taps of one input size (`mlx_resample`)."""

    rows: Taps  # input -> padded -> network, height
    cols: Taps
    back_rows: Taps  # network -> padded -> cropped, height
    back_cols: Taps


@functools.lru_cache(maxsize=8)
def _grid(net: tuple[int, int]) -> Grid:
    nh, nw = net
    grid = (nh // PATCH, nw // PATCH)
    bands = (2.0 ** np.linspace(0.0, math.log2(max(grid) // 2), HIDDEN // 2)).astype(np.float32)  # upstream's bands
    return Grid(
        xs=mx.array(np.arange(nw, dtype=np.float32) + np.float32(0.5)),
        ys=mx.array(np.arange(nh, dtype=np.float32) + np.float32(0.5)),
        ah=mx.array(antialias_weights(nh, grid[0], "bilinear")),
        aw=mx.array(antialias_weights(nw, grid[1], "bilinear")),
        scales=mx.array(bands),
    )


@functools.lru_cache(maxsize=8)
def _taps(
    size: tuple[int, int], paddings: tuple[int, int, int, int], padded: tuple[int, int], net: tuple[int, int]
) -> Taps4:
    (h, w), (pl, pr, pt, pb), (hp, wp), (nh, nw) = size, paddings, padded, net
    return Taps4(
        rows=resize_taps(h, nh, pad=pt, outer=hp),
        cols=resize_taps(w, nw, pad=pl, outer=wp),
        back_rows=resize_taps(nh, hp, lo=pt, size=hp - pt - pb),
        back_cols=resize_taps(nw, wp, lo=pl, size=wp - pl - pr),
    )


# ------------------------------------------------------------------------------------------------ network
def _ln(x: mx.array) -> mx.array:
    return auto_layer_norm(x, None, None, EPS)


def _lin(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return mx.addmm(p[k + ".bias"], x, p[k + ".weight"])


def _attend(p: dict[str, mx.array], k: str, x: mx.array, context: mx.array, pos: mx.array | None = None) -> mx.array:
    """`AttentionBlock.forward(x, context, pos_embed)` on tokens `[B, N, C]`."""
    b, n, c = x.shape
    d = c // HEADS
    kv = _lin(p, k + ".kv", _ln(context)).reshape(b, context.shape[1], 2, HEADS, d).transpose(2, 0, 3, 1, 4)
    q = _lin(p, k + ".q", _ln(x))
    if pos is not None:
        q = q + pos
    q = q.reshape(b, n, HEADS, d).transpose(0, 2, 1, 3)
    o = mx.fast.scaled_dot_product_attention(q, kv[0], kv[1], scale=d**-0.5)
    x = x + o.transpose(0, 2, 1, 3).reshape(b, n, c) @ p[k + ".out"]
    return x + _lin(p, k + ".mlp2", gelu(_lin(p, k + ".mlp1", _ln(x))))


def _mlp(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`MLP.forward` (the angular module's output MLPs)."""
    return _lin(p, k + ".fc2", gelu(_lin(p, k + ".fc1", _ln(x))))


def camera_rays(fov: mx.array, sh: mx.array, xs: mx.array, ys: mx.array) -> mx.array:
    """`net.camera_rays` (float32): field of view / principal point `[B, 4]`, SH `[B, 15, 3]` -> rays `[B, H, W, 3]`."""
    b, h, w = fov.shape[0], ys.shape[0], xs.shape[0]
    lon = (xs[None, None] - fov[:, 2, None, None]) / w * fov[:, 0, None, None]  # [B, 1, W]
    lat = (ys[None, :, None] - fov[:, 3, None, None]) / h * fov[:, 1, None, None]  # [B, H, 1]
    cl = mx.cos(lat)
    sx, sy, sz = cl * mx.sin(lon), mx.broadcast_to(-mx.sin(lat), (b, h, w)), cl * mx.cos(lon)
    norm = mx.maximum(mx.sqrt(sx * sx + sy * sy + sz * sz), 1e-5)
    sx, sy, sz = sx / norm, sy / norm, sz / norm
    r = mx.stack(rsh_terms(sx, sy, sz), -1).reshape(b, h * w, 15) @ sh
    r = r / mx.maximum(mx.sqrt(mx.sum(r * r, axis=-1, keepdims=True)), 1e-5)
    return r.reshape(b, h, w, 3)


def embed_rays(r: mx.array, g: Grid) -> mx.array:
    """`net.embed_rays` (float32): rays `[B, H, W, 3]` -> the Fourier embedding `[B, h w, 512]` of the token grid."""
    b, nh = r.shape[:2]
    if (nh, r.shape[2]) != (g.ah.shape[0], g.aw.shape[0]):  # antialiased bilinear, one axis per matrix product
        y = g.aw @ r  # [B, nh, w, 3]
        w = y.shape[2]
        r = (g.ah @ y.reshape(b, nh, w * 3)).reshape(b, g.ah.shape[0], w, 3)
    r = r / mx.maximum(mx.sqrt(mx.sum(r * r, axis=-1, keepdims=True)), 1e-4)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    x_clipped = mx.maximum(mx.abs(x), 1e-3) * mx.where(x >= 0, 1.0, -1.0)
    angles = mx.stack([mx.arccos(mx.clip(z, -1.0, 1.0)), mx.arctan2(y, x_clipped)], -1)
    return mx.sin(angles[..., None] * g.scales * math.pi).reshape(b, -1, HIDDEN)


def _conv2d(x: mx.array, w: mx.array, b: mx.array, *, reflect: bool = False) -> mx.array:
    """3x3 conv with bias: zero padding, or upstream's one-pixel reflection (`reflect`)."""
    if reflect:
        x = mx.concatenate([x[:, 1:2], x, x[:, -2:-1]], axis=1)
        x = mx.concatenate([x[:, :, 1:2], x, x[:, :, -2:-1]], axis=2)
    return cc._conv2d(x, w, ONE, ZERO if reflect else ONE, ONE, 1) + b  # noqa: SLF001 - the shared conv dispatch


# ------------------------------------------------------------------------------------------------ engine
class Engine:
    """The MLX network of one loaded model: converted weights and the per-size tables."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Split the arrays of `prepare` (as the conversion cache stored them, `p32`, emptied) by dtype."""
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in _HOST}
        self.cls, self.pos, self.bias = host["pos.cls"], host["pos.grid"], host["patch.bias"]
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    def _table(self, rows: int, cols: int) -> mx.array:
        """`[1 + rows * cols, C]` in the run dtype: row 0 = cls token + its position, the rest = positions + bias."""
        key = (rows, cols)
        if key not in self.tables:
            side = math.isqrt(self.pos.shape[0])
            grid = self.pos
            g = np.ascontiguousarray(grid.reshape(1, side, side, -1).transpose(0, 3, 1, 2))
            grid = bicubic_host(g, (rows, cols))[0].transpose(1, 2, 0).reshape(rows * cols, -1)  # by output size
            self.tables[key] = mx.array(np.concatenate([self.cls, grid + self.bias])).astype(self.dtype)
            mx.eval(self.tables[key])
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def _encode(self, x: mx.array, grid: tuple[int, int]) -> list[mx.array]:
        """Normalised `[B, nh, nw, 3]` -> the normed tokens `[B, 1 + h w, C]` of `LAYERS`."""
        p, table = self.p, self._table(*grid)
        b, _, _, c = x.shape
        t = x.astype(self.dtype).reshape(b, grid[0], PATCH, grid[1], PATCH, c).transpose(0, 1, 3, 2, 4, 5)
        t = t.reshape(b, grid[0] * grid[1], PATCH * PATCH * c) @ p["patch.weight"] + table[1:]
        t = mx.concatenate([mx.broadcast_to(table[:1], (b, 1, t.shape[-1])), t], axis=1)
        outs, prev = [], None
        for i in range(LAYERS[-1] + 1):
            t = block(p, i, t, ENCODER_HEADS, EPS)
            if i in LAYERS:
                outs.append(auto_layer_norm(t, p["norm.weight"], p["norm.bias"], EPS))
            mx.async_eval(t, *outs)
            if prev is not None:  # one block queued, the one before awaited: the queue never holds every block
                mx.eval(prev)
            prev = t
        return outs

    def _angular(self, cls: list[mx.array], net: tuple[int, int]) -> tuple[mx.array, mx.array]:
        """`AngularModule.forward` (float32): class tokens `[B, C]` -> fov / centre `[B, 4]`, SH `[B, 15, 3]`."""
        p, b = self.p, cls[0].shape[0]
        adapted = [_lin(p, f"cam.tok{i}", c.astype(mx.float32)) for i, c in enumerate(cls)]
        tokens = mx.concatenate(
            [
                (a @ p[f"cam.proj{i}.weight"]).reshape(b, n, HIDDEN)
                for i, (a, n) in enumerate(zip(adapted, SH_PARAMS, strict=True))
            ],
            axis=1,
        )
        for j in (1, 2):
            tokens = _attend(p, f"cam.a{j}", tokens, tokens, p["cam.pos"])
        ends = np.cumsum(SH_PARAMS)
        parts = [tokens[:, e - n : e] for e, n in zip(ends, SH_PARAMS, strict=True)]
        x = _mlp(p, "cam.out0", parts[0])[..., 0]
        sh = mx.concatenate([_mlp(p, f"cam.out{i}", t) for i, t in enumerate(parts[1:], 1)], axis=1)
        h, w = net
        hfov = mx.sigmoid(x[:, 0] - 1.1)
        k = mx.stack([hfov, hfov * (h / w), mx.sigmoid(x[:, 1]), mx.sigmoid(x[:, 2])], 1)
        return mx.array([2 * math.pi, 2 * math.pi, w, h], dtype=mx.float32) * k, sh

    def _radial(
        self, feats: list[mx.array], r: mx.array, g: Grid, grid: tuple[int, int], *, confidence: bool
    ) -> list[mx.array]:
        """`RadialModule.forward` -> the float32 log maps `[B, H, W]` (depth, then confidence)."""
        p, b, (h, w) = self.p, feats[0].shape[0], grid
        hh, ww = r.shape[1:3]
        emb = embed_rays(r, g).astype(self.dtype)
        cond = []
        for i, f in enumerate(feats):
            cond.append(_attend(p, f"prompt{i}", f, emb))
            mx.async_eval(cond[-1])
        x = _lin(p, "latents", cond[0]).reshape(b, h, w, -1)
        for i, c in enumerate(cond[1:]):
            s = max(1, 2 * i)  # the transposed convolution's kernel == stride
            y = _lin(p, f"pf{i}", c).reshape(b, h, w, s, s, -1).transpose(0, 1, 3, 2, 4, 5)
            x = x + y.reshape(x.shape)
            for j in range(2):
                y = _conv2d(leaky(x), p[f"up{i}.{j}.c1.weight"], p[f"up{i}.{j}.c1.bias"])
                x = x + _conv2d(leaky(y), p[f"up{i}.{j}.c2.weight"], p[f"up{i}.{j}.c2.bias"])
                mx.eval(x)
            x = _lin(p, f"up{i}.out", x)
            x = ops.bilinear_nhwc(x, (2 * x.shape[1], 2 * x.shape[2]), (0.5, 0.5), align=False)
            mx.eval(x)
        n = 2 if confidence else 1
        c = p["heads.lin.weight"].shape[1] // 2
        z = mx.addmm(p["heads.lin.bias"][: n * c], _ln(x), p["heads.lin.weight"][:, : n * c])
        ratios = ((x.shape[1] - 1) / (hh - 1), (x.shape[2] - 1) / (ww - 1))
        outs = []
        for i, name in enumerate(("depth", "conf")[:n]):
            t = _conv2d(z[..., i * c : (i + 1) * c], p[f"{name}.lr.weight"], p[f"{name}.lr.bias"], reflect=True)
            t = ops.bilinear_nhwc(t, (hh, ww), ratios, align=True)
            mx.eval(t)  # one full-resolution map at a time (the lazy graph holds both heads' maps at once)
            t = leaky(_conv2d(t, p[f"{name}.hr.weight"], p[f"{name}.hr.bias"], reflect=True))
            outs.append(_lin(p, f"{name}.last", t).astype(mx.float32).reshape(b, hh, ww))
            mx.eval(outs[-1])
        return outs

    def network(
        self, x: mx.array, given: mx.array | None, *, confidence: bool = True
    ) -> tuple[mx.array, mx.array | None, mx.array]:
        """`UniK3DNet.forward`: normalised `[B, nh, nw, 3]` float32 (sides multiples of 14) and given rays or `None`.

        Returns the float32 log-radius `[B, nh, nw]`, log-confidence (or `None`) and the rays `[B, nh, nw, 3]`.
        """
        cc._KERNELS, cc._GEMM1X1 = False, True  # noqa: SLF001 - the shared conv dispatch's options
        cc._HALF_WINO_F32 = cc._HALF_WINO_PAD = False  # noqa: SLF001
        net = (x.shape[1], x.shape[2])
        grid = (net[0] // PATCH, net[1] // PATCH)
        g = _grid(net)
        toks = self._encode(x, grid)
        feats = [_lin(self.p, f"in{i}", t[:, 1:]) for i, t in enumerate(toks)]
        if given is None:
            fov, sh = self._angular([t[:, 0] for t in toks], net)
            given = camera_rays(fov, sh, g.xs, g.ys)
        del toks
        outs = self._radial(feats, given, g, grid, confidence=confidence)
        return outs[0], outs[1] if confidence else None, given

    def __call__(  # noqa: PLR0913 - the input's pieces
        self,
        image: np.ndarray,
        geometry: Geometry,
        k_net: np.ndarray | None,
        mean: tuple[float, ...],
        std: tuple[float, ...],
        *,
        confidence: bool,
    ) -> dict[str, mx.array]:
        """Image `[B, 3, H, W]` float32 in `[0, 1]` -> `points`, `depth`, `confidence` at the input size (lazy).

        `k_net`: the given intrinsics in network pixels (`mlx_resample.net_intrinsics`), or `None` for the predicted
        camera.
        """
        _, _, h, w = image.shape
        t = _taps((h, w), geometry.paddings, geometry.padded, geometry.net)
        x = mx.array(image).transpose(0, 2, 3, 1)  # NHWC
        x = (x - mx.array(np.asarray(mean, np.float32))) / mx.array(np.asarray(std, np.float32))
        x = lerp(lerp(x, t.rows, 1), t.cols, 2)  # the zero padding and the resize in the taps
        given = None
        if k_net is not None:
            g = _grid(geometry.net)
            kinv = mx.array(np.linalg.inv(k_net.astype(np.float64)).astype(np.float32))
            given = pinhole_rays(kinv, g.xs, g.ys)
        logr, logc, r = self.network(x, given, confidence=confidence)
        maps = [r * mx.exp(mx.clip(logr, -8.0, 8.0) + 2.0)[..., None]]
        if logc is not None:
            maps.append(mx.exp(mx.clip(logc, -8.0, 10.0))[..., None])
        y = lerp(lerp(mx.concatenate(maps, axis=-1), t.back_rows, 1), t.back_cols, 2)
        out = {"points": y[..., :3], "depth": y[..., 2]}
        if logc is not None:
            out["confidence"] = y[..., 3]
        return out
