"""LingBot-Depth on Apple MLX (`device="mlx"`), channels-last: the RGB-D ViT, MoGe's neck and the depth / mask heads.

The maths of `model.Portable` for a resized, normalised `[B, 3, 14 rows, 14 cols]` image and the log depth of the
prompt at the same size (`depth_input`: the patches with a depth value get a token):

- *Encoder.* DINOv2 ViT-L over `[class, image tokens, depth tokens]` of each sample on its own token count (the shared
  blocks of `fastforks.shared.mlx_vit`, evaluated block by block), the depth tokens the 14 x 14 log-depth patches of
  the valid cells (a gather, no key mask). The residual stream is float32 (upstream's autocast keeps it, an fp16 stream
  rounds the metric depth the tokens carry), the weights and the GEMM / attention operands are in the run dtype. The
  last norm covers the class and image tokens; the image tokens are projected and the normalised class token is added.
- *Neck, heads.* MoGe's conv stacks (hand-written MLX, as `moge.mlx_net`): the view-plane uv inputs are one outer sum of
  the two axes each, transposed convolutions (kernel = stride = 2) are one matmul and a depth-to-space, and the heads'
  full-resolution level (two bilinear 2x resamplers, 3x3 and 1x1 convolutions) is folded to half resolution (four
  phases per output, a pixel shuffle and the uv plane): one 3x3 convolution on each head's half-resolution features
  and one, shared by both heads, on the neck's. The weights are folded in float64 at conversion; the level runs in
  the run dtype (a float16 level measured as accurate and as fast as float32).
- *Outputs.* The maps are resized bilinearly (no antialias) to the input size, the depth map of `-dc` through `exp`.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_vit import EPS, PATCH, blocks, depth_of, dinov2_params, dinov2_table, patches

if TYPE_CHECKING:
    import torch

__all__ = ["LAYOUT", "PATCH", "Engine", "depth_input", "fp32", "grid", "prepare"]

LAYOUT = "lingbot-depth-v2"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
HEADS = 16  # attention heads of ViT-L
TABLES = 4  # position tables kept (one per input size, least recently used dropped)
MIN_DEPTH = 0.01  # upstream treats depth <= 1 cm as missing
_LEVELS = 4  # levels below the folded full-resolution one
_NAMES = ("depth", "mask")  # the heads, in the order of the top level's neck convolution
_HOST = ("pos.cls", "pos.grid", "patch.bias", "dpatch.bias")  # float32 arrays for the position tables
_TOKENS = (1200, 3600)  # ViT tokens at resolution level 0 and 9 (upstream `infer`)


def fp32(k: str) -> bool:
    """Parameters the conversion cache stores float32 whatever the run dtype: the host tables and the last norm."""
    return k in _HOST or k.startswith("norm.")


def grid(h: int, w: int, resolution_level: int) -> tuple[int, int]:
    """Token rows and columns for an `h x w` image (upstream `infer`)."""
    n = int(_TOKENS[0] + resolution_level / 9 * (_TOKENS[1] - _TOKENS[0]))
    a = w / h
    return round((n / a) ** 0.5), round((n * a) ** 0.5)


# ------------------------------------------------------------------------------------------------ host side
@functools.lru_cache(maxsize=64)
def nearest_index(n: int, m: int) -> np.ndarray:
    """The source indices `F.interpolate(mode="nearest")` reads for `m` of `n` samples (torch's float32 rule)."""
    if n == m:
        return np.arange(m)
    scale = np.float32(n) / np.float32(m)
    return np.minimum(np.floor(np.arange(m, dtype=np.float32) * scale).astype(np.int64), n - 1)


def depth_input(prompt: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Depth `[B, 1, h, w]` (metres, missing: 0 / NaN / inf) -> the log-depth patches and the patches with a token.

    Returns the log depth `[B, rows * cols, 14 * 14]` (0 where missing; patch rows, then columns) and the patches that
    get a depth token `[B, rows * cols]` (bool): as `model.depth_input`, in NumPy.
    """
    b, h, w = prompt.shape[0], prompt.shape[2], prompt.shape[3]
    d = prompt[:, 0][:, nearest_index(h, rows * PATCH)][:, :, nearest_index(w, cols * PATCH)]
    with np.errstate(invalid="ignore"):
        ok = (d > np.float32(MIN_DEPTH)) & np.isfinite(d)
    logd = np.log(np.where(ok, d, np.float32(1)))
    pix = ok & (logd != 0)  # upstream marks raw 0 (here log 1 m) missing in the token test
    tok = pix.reshape(b, rows, PATCH, cols, PATCH).any(axis=(2, 4)).reshape(b, -1)
    cells = logd.reshape(b, rows, PATCH, cols, PATCH).transpose(0, 1, 3, 2, 4).reshape(b, rows * cols, PATCH * PATCH)
    return np.ascontiguousarray(cells, dtype=np.float32), tok


def _axes(w: int, h: int, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    """The `u` (`[w]`) and `v` (`[h]`) axes of upstream's `normalized_view_plane_uv` (the half diagonal is 1)."""
    sx, sy = aspect / (1 + aspect**2) ** 0.5, 1 / (1 + aspect**2) ** 0.5
    u = np.linspace(-sx * (w - 1) / w, sx * (w - 1) / w, w)
    v = np.linspace(-sy * (h - 1) / h, sy * (h - 1) / h, h)
    return u.astype(np.float32), v.astype(np.float32)


# ------------------------------------------------------------------------------------------------ conversion
def _a(v: np.ndarray) -> mx.array:
    return mx.array(np.ascontiguousarray(v, dtype=np.float32))


def _conv_params(out: dict[str, mx.array], k: str, w: np.ndarray, b: np.ndarray) -> None:
    """A 3x3 convolution as `[O, 3, 3, I]`."""
    out[k + ".weight"] = _a(w.transpose(0, 2, 3, 1))
    out[k + ".bias"] = _a(b)


def _stack_params(out: dict[str, mx.array], k: str, state: dict[str, np.ndarray], src: str) -> None:
    """The residual blocks and resamplers of the levels below the top one of the stack `src` (`neck`, `depth_head`)."""
    for i in range(_LEVELS):
        j = 0
        while f"{src}.res_blocks.{i}.{j}.layers.2.weight" in state:
            for n, c in ((1, 2), (2, 5)):
                _conv_params(
                    out,
                    f"{k}.res{i}.{j}.conv{n}",
                    state[f"{src}.res_blocks.{i}.{j}.layers.{c}.weight"],
                    state[f"{src}.res_blocks.{i}.{j}.layers.{c}.bias"],
                )
            j += 1
        if i < _LEVELS - 1:
            t = state[f"{src}.resamplers.{i}.0.weight"]  # [I, O, 2, 2] -> [I, (a, b, O)]
            out[f"{k}.up{i}.t.weight"] = _a(t.transpose(0, 2, 3, 1).reshape(t.shape[0], -1))
            out[f"{k}.up{i}.t.bias"] = _a(np.tile(state[f"{src}.resamplers.{i}.0.bias"], 4))
            _conv_params(
                out, f"{k}.up{i}.conv", state[f"{src}.resamplers.{i}.1.weight"], state[f"{src}.resamplers.{i}.1.bias"]
            )


# Rows `[dy, t]` of the 2x bilinear resize (align_corners=False) seen through a 3x3 replicate-padded conv: output row
# `2 i + a` reads resized rows `2 i + a + dy - 1`, each a mix of the input rows `i + t - 1` (index clamped, which is
# both the resize's own border rule and the conv's replicate padding).
_PHASE = np.array(
    [
        [[0.75, 0.25, 0.0], [0.25, 0.75, 0.0], [0.0, 0.75, 0.25]],
        [[0.25, 0.75, 0.0], [0.0, 0.75, 0.25], [0.0, 0.25, 0.75]],
    ],
    dtype=np.float64,
)


def _phase_weight(k: np.ndarray) -> np.ndarray:
    """The 3x3 conv `[4 O, C, 3, 3]` on the input that equals the 3x3 replicate-padded conv `k` on its 2x resize.

    Its output is the result's four phases per channel (pixel-shuffle order); the input is replicate-padded by one.
    """
    p = np.einsum("ocyx,ayt,bxs->oabcts", k, _PHASE, _PHASE)
    return p.reshape(-1, *p.shape[3:])


def _fold(state: dict[str, np.ndarray], head: str) -> dict[str, np.ndarray]:
    """The last level of the neck and of `head` as one half-resolution step (float64; `moge.model._FoldedTop`).

    That level is linear: the neck's and the head's bilinear resamplers (2x resize, 3x3 conv), the 1x1 convs of the
    view-plane uv and of the neck's level, the sum and the 1x1 output conv.
    """
    last = _LEVELS

    def mat(k: str) -> np.ndarray:
        return state[k + ".weight"][:, :, 0, 0]

    out, mid, uv = (
        mat(f"{head}.output_blocks.{last}"),
        mat(f"{head}.input_blocks.{last}"),
        mat(f"neck.input_blocks.{last}"),
    )
    through = out @ mid
    bias = (
        out
        @ (
            state[f"{head}.resamplers.{last - 1}.1.bias"]
            + state[f"{head}.input_blocks.{last}.bias"]
            + mid @ (state[f"neck.resamplers.{last - 1}.1.bias"] + state[f"neck.input_blocks.{last}.bias"])
        )
        + state[f"{head}.output_blocks.{last}.bias"]
    )

    def fold(m: np.ndarray, k: str) -> np.ndarray:
        return _phase_weight(np.einsum("po,ocyx->pcyx", m, state[k + ".weight"]))

    return {
        "head": fold(out, f"{head}.resamplers.{last - 1}.1"),
        "neck": fold(through, f"neck.resamplers.{last - 1}.1"),
        "plane": through @ uv,
        "bias": bias,
    }


def prepare(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:
    """Checkpoint tensors (upstream names) -> the float32 arrays `forward` uses."""
    vit = {k.removeprefix("encoder.backbone."): state.pop(k) for k in list(state) if k.startswith("encoder.backbone.")}
    dw, db = f64(vit.pop("depth_patch_embed.proj.weight")), vit.pop("depth_patch_embed.proj.bias")
    out = dinov2_params(vit, PATCH)
    out["dpatch.weight"] = _a(dw.reshape(dw.shape[0], -1).T)  # [14 * 14, C]: patch rows, then columns
    out["dpatch.bias"] = _a(f64(db))
    np_state = {k: f64(v) for k, v in state.items() if not k.startswith("encoder.image_")}
    state.clear()
    out["proj.weight"] = _a(np_state["encoder.output_projections.0.weight"][:, :, 0, 0].T)
    out["proj.bias"] = _a(np_state["encoder.output_projections.0.bias"])
    width = dw.shape[0]
    for i in range(_LEVELS):  # the neck's inputs: the features (level 0) and the view-plane uv
        w = np_state[f"neck.input_blocks.{i}.weight"][:, :, 0, 0]
        if i == 0:
            out["neck.feat.weight"] = _a(w[:, :width].T)
        out[f"neck.uv{i}.weight"] = _a(w[:, -2:].T)  # [2, C]: the rows for u and v
        out[f"neck.uv{i}.bias"] = _a(np_state[f"neck.input_blocks.{i}.bias"])
    _stack_params(out, "neck", np_state, "neck")
    tops = {}
    for name in _NAMES:
        src, k = f"{name}_head", f"head.{name}"
        for i in range(_LEVELS):
            out[f"{k}.in{i}.weight"] = _a(np_state[f"{src}.input_blocks.{i}.weight"][:, :, 0, 0].T)
            out[f"{k}.in{i}.bias"] = _a(np_state[f"{src}.input_blocks.{i}.bias"])
        _stack_params(out, k, np_state, src)
        tops[name] = _fold(np_state, src)
        out[f"{k}.top.weight"] = _a(tops[name]["head"].transpose(0, 2, 3, 1))
        out[f"{k}.top.plane"] = _a(tops[name]["plane"].T)  # [2, O]
        out[f"{k}.top.bias"] = _a(tops[name]["bias"])
    # the neck's part of every head's top level: one convolution, its outputs split per head
    out["head.top.neck.weight"] = _a(np.concatenate([tops[n]["neck"] for n in _NAMES]).transpose(0, 2, 3, 1))
    return out


# ------------------------------------------------------------------------------------------------ network
def _pad(x: mx.array) -> mx.array:
    """Replicate padding by one of `[B, H, W, C]`."""
    x = mx.concatenate([x[:, :1], x, x[:, -1:]], axis=1)
    return mx.concatenate([x[:, :, :1], x, x[:, :, -1:]], axis=2)


def _conv(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """3x3 replicate-padded convolution."""
    return mx.conv2d(_pad(x), p[k + ".weight"]) + p[k + ".bias"]


def _res(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """The residual blocks `k.<j>` of one level: `x + conv2(relu(conv1(relu(x))))` each."""
    j = 0
    while f"{k}.{j}.conv1.weight" in p:
        y = _conv(p, f"{k}.{j}.conv1", mx.maximum(x, 0))
        x = x + _conv(p, f"{k}.{j}.conv2", mx.maximum(y, 0))
        j += 1
    return x


def _up(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """Resampler: transposed convolution (kernel = stride = 2: a matmul to the four phases), 3x3 convolution."""
    b, h, w, _ = x.shape
    y = mx.addmm(p[k + ".t.bias"], x, p[k + ".t.weight"])
    y = y.reshape(b, h, w, 2, 2, -1).transpose(0, 1, 3, 2, 4, 5).reshape(b, 2 * h, 2 * w, -1)
    return _conv(p, k + ".conv", y)


def _plane(w: mx.array, bias: mx.array, u: mx.array, v: mx.array) -> mx.array:
    """The 1x1 convolution `w` (`[2, C]`) of the view-plane uv map with axes `u` `[W]`, `v` `[H]`: `[H, W, C]`."""
    return u[None, :, None] * w[0] + (v[:, None, None] * w[1] + bias)


def encode(p: dict[str, mx.array], t: mx.array, n: int) -> mx.array:
    """Tokens `[1, 1 + n + m, C]` (float32: class, image, depth) -> the neck's input features `[1, n, C]`.

    The blocks run one in flight (`blocks(bounded=True)`), the last norm and the projection on the class and image
    tokens only; the sum with the normalised class token happens in float32, as upstream's autocast.
    """
    t, _ = blocks(p, depth_of(p), HEADS, EPS, t, (), bounded=True)
    t = auto_layer_norm(t[:, : n + 1], p["norm.weight"], p["norm.bias"], EPS)
    f = mx.addmm(p["proj.bias"], t[:, 1:].astype(p["proj.weight"].dtype), p["proj.weight"])
    return (f.astype(mx.float32) + t[:, :1]).astype(p["proj.weight"].dtype)


def decode(
    p: dict[str, mx.array],
    feat: mx.array,
    axes: list[tuple[mx.array, mx.array]],
) -> list[mx.array]:
    """Features `[B, rows, cols, C]` -> the heads' float32 maps `[B, 16 rows, 16 cols, 1]` (`_NAMES` order).

    Evaluation points (`mx.async_eval`) keep the neck's levels, the neck's part of the top level and each head's map
    from being held in one graph: compiling the full-resolution decoder in float16 peaked 1.8 GB higher.
    """
    b = feat.shape[0]
    levels = []
    y = feat @ p["neck.feat.weight"]
    for i in range(_LEVELS):
        y = _res(p, f"neck.res{i}", y + _plane(p[f"neck.uv{i}.weight"], p[f"neck.uv{i}.bias"], *axes[i]))
        levels.append(y)
        if i < _LEVELS - 1:
            y = _up(p, f"neck.up{i}", y)
    low = mx.conv2d(_pad(levels[-1]), p["head.top.neck.weight"])
    mx.async_eval(*levels, low)

    outs = []
    at = 0
    for name in _NAMES:
        k = f"head.{name}"
        y = _res(p, f"{k}.res0", mx.addmm(p[f"{k}.in0.bias"], levels[0], p[f"{k}.in0.weight"]))
        for i in range(1, _LEVELS):
            y = _up(p, f"{k}.up{i - 1}", y) + mx.addmm(p[f"{k}.in{i}.bias"], levels[i], p[f"{k}.in{i}.weight"])
            y = _res(p, f"{k}.res{i}", y)
        w = p[f"{k}.top.weight"]
        y = mx.conv2d(_pad(y), w) + low[..., at : at + w.shape[0]]
        at += w.shape[0]
        _, h, wd, c = y.shape
        y = y.reshape(b, h, wd, c // 4, 2, 2).transpose(0, 1, 4, 2, 5, 3).reshape(b, 2 * h, 2 * wd, c // 4)
        y = y + _plane(p[f"{k}.top.plane"], p[f"{k}.top.bias"], *axes[_LEVELS])
        y = y.astype(mx.float32)  # the resize and `exp` of the outputs in float32
        mx.async_eval(y)
        outs.append(y)
    return outs


# ------------------------------------------------------------------------------------------------ resize
@functools.lru_cache(maxsize=64)
def _taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear (`align_corners=False`) taps of one axis: `(i0, i1, weight of i1)`, as torch computes them (fp32)."""
    scale = np.float32(n_in) / np.float32(n_out)
    src = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5), np.float32(0))
    i0 = np.minimum(np.floor(src).astype(np.int32), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


@functools.lru_cache(maxsize=64)
def _matrix(n_in: int, n_out: int) -> np.ndarray:
    """Dense linear-interpolation matrix `[n_out, n_in]` (float32) of one axis."""
    i0, i1, t = _taps(n_in, n_out)
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), 1 - t)
    np.add.at(m, (rows, i1), t)
    return m


def bilinear(x: mx.array, h: int, w: int) -> mx.array:
    """`F.interpolate(mode="bilinear", align_corners=False)` of `[B, H, W, C]` to `[B, h, w, C]`.

    The width by gathers (on the small rows), the height as a matmul.
    """
    b, h0, w0, c = x.shape
    if w != w0:
        i0, i1, t = _taps(w0, w)
        a = mx.take(x, mx.array(i0), axis=2)
        x = a + (mx.take(x, mx.array(i1), axis=2) - a) * mx.array(t.reshape(1, 1, w, 1)).astype(x.dtype)
    if h != h0:
        x = (mx.array(_matrix(h0, h)).astype(x.dtype) @ x.reshape(b, h0, w * c)).reshape(b, h, w, c)
    return x


def finish(depth: mx.array, mask: mx.array, size: tuple[int, int], *, exp: bool) -> tuple[mx.array, mx.array]:
    """The heads' maps `[B, H', W', 1]` -> depth (metres) and mask (`sigmoid > 0.5`) `[B, H, W]` at the input size."""
    y = bilinear(mx.concatenate([depth, mask], axis=-1), *size)
    return (mx.exp(y[..., 0]) if exp else y[..., 0]), y[..., 1] > 0


# ------------------------------------------------------------------------------------------------ engine
class Engine:
    """The MLX network of one loaded model: converted weights and the per-size tables."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Split the arrays of `prepare` (as the conversion cache stored them, `p32`, emptied) by dtype."""
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in _HOST}
        self.pos, self.cls, self.bias, self.dbias = (
            host[k] for k in ("pos.grid", "pos.cls", "patch.bias", "dpatch.bias")
        )
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)
        self.sizes: OrderedDict[tuple[int, int, float], tuple[mx.array, list[tuple[mx.array, mx.array]]]] = (
            OrderedDict()
        )

    def _size(self, rows: int, cols: int, aspect: float) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        """Of one input size: the patch positions `[rows * cols, C]` (float32) and the neck's five view-plane axes."""
        key = (rows, cols, aspect)
        if key not in self.sizes:
            grid_pos = dinov2_table(self.cls, self.pos, np.zeros_like(self.bias), rows, cols)[1:]
            axes = []
            for i in range(_LEVELS + 1):
                u, v = _axes(cols << i, rows << i, aspect)
                axes.append((mx.array(u).astype(self.dtype), mx.array(v).astype(self.dtype)))
            self.sizes[key] = (mx.array(grid_pos), axes)
            mx.eval(self.sizes[key])
            while len(self.sizes) > TABLES:
                self.sizes.popitem(last=False)
        self.sizes.move_to_end(key)
        return self.sizes[key]

    def _tokens(self, x: mx.array, cells: np.ndarray, idx: np.ndarray, pos: mx.array) -> mx.array:
        """Image `[1, 3, H, W]`, log-depth `cells` `[n, 196]`, patches `idx` with a token -> `[1, 1 + n + m, C]`."""
        dt = self.dtype
        img = patches(x.astype(dt), PATCH) @ self.p["patch.weight"]
        img = img[0].astype(mx.float32) + (pos + mx.array(self.bias + np.float32(1)))
        cls = mx.array(self.cls)
        if idx.size == 0:
            return mx.concatenate([cls, img])[None]
        dep = mx.array(cells[idx]).astype(dt) @ self.p["dpatch.weight"]
        dep = dep.astype(mx.float32) + (mx.take(pos, mx.array(idx), axis=0) + mx.array(self.dbias + np.float32(2)))
        return mx.concatenate([cls, img, dep])[None]

    def __call__(  # noqa: PLR0913, PLR0917 - the input's pieces
        self,
        x: mx.array,
        cells: np.ndarray,
        tok: np.ndarray,
        rows: int,
        cols: int,
        aspect: float,
        out_size: tuple[int, int],
        *,
        exp: bool,
    ) -> tuple[mx.array, mx.array]:
        """Normalised image `[B, 3, H', W']` and `depth_input`'s outputs -> depth, mask `[B, H, W]` (lazy)."""
        pos, axes = self._size(rows, cols, aspect)
        feats = []
        for i in range(x.shape[0]):  # each sample on its own token count
            t = self._tokens(x[i : i + 1], cells[i], np.flatnonzero(tok[i]), pos)
            feats.append(encode(self.p, t, rows * cols))
            mx.async_eval(feats[-1])
        feat = (feats[0] if len(feats) == 1 else mx.concatenate(feats)).reshape(x.shape[0], rows, cols, -1)
        depth, mask = decode(self.p, feat, axes)
        return finish(depth, mask, out_size, exp=exp)
