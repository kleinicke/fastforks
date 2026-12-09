"""nnFoundation's two encoders in MLX operations (Apple MLX), channels last, no exported graph.

`MlxResEnc`: the ResEnc-L encoder (`volume._nnunet.Encoder`: a stem convolution, six stages of residual basic blocks).

- NDHWC throughout. The 3x3x3 convolutions are `mx.conv3d`: the F(4,3) Winograd kernel of `volume.mlx_net` (the
  TotalSegmentator net) was tried and is 1.5x slower with 2x the peak (and 2x the fp16 error) on these 32-320 channel
  blocks; the one-channel stem is an im2col GEMM in depth bands.
- The convolution biases in front of an instance norm are left out (the norm subtracts them again). Every instance norm
  takes float32 statistics in one pass (`graph_mlx.channel_stats`); the scale and shift are rounded to the map's dtype
  and applied with the LeakyReLU (and the residual add of a block's second convolution) in one compiled elementwise
  kernel. The strided skip is the 2x2x2 average pool, then the 1x1x1 projection as a GEMM on the eighth of the voxels,
  then its norm.
- Each block is evaluated before the next starts, and each stage's map is copied to the host (float32, `[C, D, H, W]`,
  cropped to the input) in depth slabs as soon as it exists, so only the stage's own map (a 224^3 volume: 720 MB in
  float16 at stride 1) and its few neighbours live on the GPU: the host copy is the only full float32 one.

`MlxPrimus`: the Primus ViT (192^3 input, 8^3 patches, 13824 tokens, 40 EVA blocks of width 1056).

- The patch embedding is a GEMM on the 512-voxel patches; the residual stream is float32 (as under the original's
  autocast), every branch runs in the run dtype; the LayerNorms of the residual stream take the float32 stream.
- The interleaved rotary embedding (pairs `(2i, 2i+1)` of the 66-wide head) is applied in the half-split form: the
  q and k projection rows of each head are permuted to `[even | odd]` at conversion (the same permutation on both, so
  `q . k` is unchanged) and `[a, b] -> [a cos - b sin, b cos + a sin]` rotates the two halves. The rotation runs in
  float32 and rounds once to the run dtype, as the original.
- q, k and v are one GEMM (k's bias is zero); the SwiGLU's two input projections are one GEMM; LayerScale stays a
  float32 multiply (the gammas are not folded into the projections: fp16 rounding of a small gamma times the weights).
- Attention is `_core.mlx.attention` (head size 66 padded to 72 for MLX's fused kernel, which is exact). Blocks are
  evaluated one at a time (queueing one ahead is 2 % faster but keeps two blocks' transients alive: +170 MB).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import WeightsError
from fastforks._core.lazy import lazy
from fastforks._core.mlx import attention, mx, to_mx
from fastforks.kernels.graph_mlx import ops
from fastforks.kernels.graph_mlx.ops import auto_layer_norm

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import torch

    from fastforks.volume._plan import Plan
else:
    torch = lazy("torch")  # the converters only (a conversion-cache miss)

CNN_LAYOUT = "nnfoundation-cnn-v1"  # the CNN's parameter layout (the conversion cache's name)
VIT_LAYOUT = "nnfoundation-vit-v1"
SOURCES = (Path(__file__),)
_STEM_BYTES = 96 << 20  # the im2col columns of one stem band
_SLAB_BYTES = 128 << 20  # the float32 host copy of a map in slabs of this size
_EPS = 1e-5  # nn.LayerNorm's default (the ViT's norms)


# --------------------------------------------------------------------------- conversion


def _f32(t: torch.Tensor) -> mx.array:
    return to_mx(t.detach().float().contiguous())


def prepare_cnn(sd: Mapping[str, torch.Tensor], plan: Plan) -> dict[str, mx.array]:
    """The float32 parameters of the encoder (`encoder.`-stripped `sd`) in this module's layout.

    Convolutions OIDHW -> ODHWI (the stem `[27, Cout]`, the 1x1x1 skips `[Cin, Cout]`); norms `g` / `b`.
    """
    used: set[str] = set()
    out: dict[str, mx.array] = {}

    def take(key: str) -> torch.Tensor:
        used.add(key)
        return sd[key]

    def block(dst: str, src: str, *, taps: bool = False, skip: bool = False) -> None:
        w = take(f"{src}.conv.weight").detach().float()
        if taps:
            out[f"{dst}.w"] = to_mx(w.permute(2, 3, 4, 1, 0).reshape(-1, w.shape[0]).contiguous())  # [27, Cout]
        elif skip:
            out[f"{dst}.w"] = to_mx(w.reshape(w.shape[0], -1).T.contiguous())  # [Cin, Cout]
        else:
            out[f"{dst}.w"] = to_mx(w.permute(0, 2, 3, 4, 1).contiguous())
        out[f"{dst}.g"], out[f"{dst}.b"] = _f32(take(f"{src}.norm.weight")), _f32(take(f"{src}.norm.bias"))

    block("stem", "stem.convs.0", taps=True)
    cins = (plan.stem or plan.features[0], *plan.features[:-1])
    for i, n in enumerate(plan.n_conv_encoder):
        for j in range(n):
            base = f"stages.{i}.blocks.{j}"
            block(f"e{i}.{j}.c1", f"{base}.conv1")
            block(f"e{i}.{j}.c2", f"{base}.conv2")
            if j == 0 and cins[i] != plan.features[i]:  # the projection: after the pool of a strided block
                block(f"e{i}.{j}.sk", f"{base}.skip.{1 if any(s != 1 for s in plan.strides[i]) else 0}", skip=True)
    # left out on purpose: the convolution biases in front of an instance norm
    unread = {k for k in sd if k not in used and not k.endswith(".conv.bias")}
    if unread:
        msg = f"nnFoundation CNN checkpoint: parameters the MLX encoder does not read: {sorted(unread)[:5]}"
        raise WeightsError(msg)
    return out


def fp32_cnn(k: str) -> bool:
    """The instance norms' scale and shift stay float32 in a float16 run."""
    return k.endswith((".g", ".b"))


def _heads_permutation(heads: int, dim: int) -> torch.Tensor:
    """Row indices turning every head's `(x0, x1, x2, x3, ...)` into `(x0, x2, ..., x1, x3, ...)`."""
    per_head = torch.cat([torch.arange(0, dim, 2), torch.arange(1, dim, 2)])
    return (torch.arange(heads)[:, None] * dim + per_head[None]).reshape(-1)


def prepare_vit(
    sd: Mapping[str, torch.Tensor], rope: tuple[torch.Tensor, torch.Tensor], heads: int, depth: int
) -> dict[str, mx.array]:
    """The float32 parameters of Primus (`down_projection.*`, `eva.*`) in this module's layout.

    `rope`: the model's `(sin, cos)` tables `[N, 66]` (pairs repeated); the layout keeps one angle per pair `[N, 33]`.
    Linear weights are stored `[in, out]`; q, k, v and the SwiGLU's two projections are concatenated.
    """
    used: set[str] = set()

    def take(key: str) -> torch.Tensor:
        used.add(key)
        return sd[key].detach().float()

    def lin(key: str) -> torch.Tensor:
        return take(key).T.contiguous()

    w = take("down_projection.proj.weight")  # [dim, 1, p, p, p]
    out: dict[str, mx.array] = {
        "patch.w": to_mx(w.reshape(w.shape[0], -1).T.contiguous()),  # [p^3, dim]
        "patch.b": _f32(take("down_projection.proj.bias")),
        "pos": _f32(take("eva.pos_embed")[0]),
        "rope.sin": _f32(rope[0][:, ::2]),
        "rope.cos": _f32(rope[1][:, ::2]),
        "norm.w": _f32(take("eva.norm.weight")),
        "norm.b": _f32(take("eva.norm.bias")),
    }
    dim = w.shape[0]
    perm = _heads_permutation(heads, dim // heads)
    for i in range(depth):
        a, m = f"eva.blocks.{i}.attn.", f"eva.blocks.{i}.mlp."
        b = f"blocks.{i}."
        q, k, v = (take(f"{a}{n}_proj.weight") for n in "qkv")
        out[b + "qkv.w"] = to_mx(torch.cat([q[perm], k[perm], v]).T.contiguous())
        out[b + "qkv.b"] = _f32(torch.cat([take(f"{a}q_proj.bias")[perm], torch.zeros(dim), take(f"{a}v_proj.bias")]))
        out[b + "proj.w"], out[b + "proj.b"] = to_mx(lin(f"{a}proj.weight")), _f32(take(f"{a}proj.bias"))
        out[b + "fc1.w"] = to_mx(torch.cat([take(f"{m}fc1_g.weight"), take(f"{m}fc1_x.weight")]).T.contiguous())
        out[b + "fc1.b"] = _f32(torch.cat([take(f"{m}fc1_g.bias"), take(f"{m}fc1_x.bias")]))
        out[b + "fc2.w"], out[b + "fc2.b"] = to_mx(lin(f"{m}fc2.weight")), _f32(take(f"{m}fc2.bias"))
        for dst, src in (("n1", "norm1"), ("n2", "norm2")):  # the residual stream's norms (float32)
            out[f"{b}{dst}.w"], out[f"{b}{dst}.b"] = (
                _f32(take(f"eva.blocks.{i}.{src}.weight")),
                _f32(take(f"eva.blocks.{i}.{src}.bias")),
            )
        for dst, src in (("an", f"{a}norm"), ("mn", f"{m}norm")):  # the branches' inner norms (run dtype)
            out[f"{b}{dst}.w"], out[f"{b}{dst}.b"] = _f32(take(f"{src}.weight")), _f32(take(f"{src}.bias"))
        out[b + "g1"], out[b + "g2"] = _f32(take(f"eva.blocks.{i}.gamma_1")), _f32(take(f"eva.blocks.{i}.gamma_2"))
    unread = sorted(set(sd) - used)
    if unread:
        msg = f"nnFoundation ViT checkpoint: parameters the MLX Primus does not read: {unread[:5]}"
        raise WeightsError(msg)
    return out


def fp32_vit(k: str) -> bool:
    """Float32 whatever the run dtype: position table, rotary angles, residual stream norms, LayerScale."""
    return k.startswith(("pos", "rope.", "norm.")) or ".n1." in k or ".n2." in k or k.endswith((".g1", ".g2"))


# --------------------------------------------------------------------------- host copies


def _fetch(y: mx.array, shape: Sequence[int]) -> np.ndarray:
    """Float32 `[C, d, h, w]` host array of the first `shape` voxels of `y` `[1, D, H, W, C]`, in depth slabs."""
    c = y.shape[-1]
    cd, ch, cw = shape
    out = np.empty((c, cd, ch, cw), np.float32)
    band = max(1, _SLAB_BYTES // (ch * cw * c * 4))
    for a in range(0, cd, band):
        b = min(a + band, cd)
        slab = mx.contiguous(y[0, a:b, :ch, :cw].astype(mx.float32).transpose(3, 0, 1, 2))
        mx.eval(slab)
        out[:, a:b] = np.asarray(slab)
        del slab
    return out


def _crop(volume_shape: Sequence[int], stride: int) -> tuple[int, ...]:
    return tuple(-(-n // stride) for n in volume_shape)


# --------------------------------------------------------------------------- the CNN


class MlxResEnc:
    """The ResEnc encoder of `plan` on MLX in `dtype` (the name), from `prepare_cnn(...)`."""

    def __init__(self, p: Mapping[str, mx.array], plan: Plan, dtype: str) -> None:
        """Round the float32 parameters to `dtype`."""
        self.plan = plan
        self.dtype = dt = getattr(mx, dtype)
        self.eps, self.slope = plan.norm_eps, plan.slope
        self.strides = tuple(s[0] for s in plan.strides)
        self.n = len(plan.features)
        self.w = {k[:-2]: v.astype(dt) for k, v in p.items() if k.endswith(".w")}
        self.norm = {k[:-2]: (p[k[:-2] + ".g"], p[k[:-2] + ".b"]) for k in p if k.endswith(".g")}
        mx.eval(self.w, self.norm)
        slope = self.slope
        self._act = mx.compile(lambda y, s, t: mx.maximum(v := y * s + t, v * slope))
        self._add_act = mx.compile(lambda y, s, t, r: mx.maximum(v := y * s + t + r, v * slope))
        self._affine = mx.compile(lambda y, s, t: y * s + t)

    def _scale_shift(self, name: str, y: mx.array) -> tuple[mx.array, mx.array]:
        """The instance norm of `y` as one scale and shift per channel (float32 statistics, in the map's dtype)."""
        g, b = self.norm[name]
        mean, var = ops.channel_stats(y.reshape(-1, y.shape[-1]))
        scale = g * mx.rsqrt(var + self.eps)
        return scale.astype(y.dtype), (b - mean * scale).astype(y.dtype)

    def _stem(self, x: mx.array) -> mx.array:
        """The one-channel 3x3x3 convolution: the 27 taps of a depth band as columns, one GEMM."""
        n, d, h, w, _ = x.shape
        wk = self.w["stem"]
        xp = mx.pad(x, [(0, 0), (1, 1), (1, 1), (1, 1), (0, 0)])
        band = max(1, _STEM_BYTES // (n * h * w * 27 * x.dtype.size))
        outs = []
        for a in range(0, d, band):
            b = min(a + band, d)
            cols = [xp[:, a + i : b + i, j : j + h, k : k + w] for i in range(3) for j in range(3) for k in range(3)]
            outs.append(mx.concatenate(cols, axis=-1) @ wk)
            mx.eval(outs[-1])
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)

    def _conv(self, name: str, x: mx.array, stride: int) -> mx.array:
        return mx.conv3d(x, self.w[name], stride=stride, padding=1)

    def _skip(self, name: str, x: mx.array, stride: int) -> mx.array:
        """The residual path: the average pool of a strided block, the 1x1x1 projection and its norm where present."""
        if stride == 1 and f"{name}.sk" not in self.w:
            return x
        if stride == 2:  # noqa: PLR2004
            n, d, h, w, c = x.shape
            x = x.reshape(n, d // 2, 2, h // 2, 2, w // 2, 2, c).mean(axis=(2, 4, 6))
        if f"{name}.sk" in self.w:
            n, d, h, w, c = x.shape
            y = (x.reshape(-1, c) @ self.w[f"{name}.sk"]).reshape(n, d, h, w, -1)
            x = self._affine(y, *self._scale_shift(f"{name}.sk", y))
        return x

    def _block(self, i: int, j: int, x: mx.array) -> mx.array:
        """`BasicBlockD`: `leaky(norm(conv2(leaky(norm(conv1(x))))) + skip(x))`, evaluated."""
        name = f"e{i}.{j}"
        stride = self.strides[i] if j == 0 else 1
        res = self._skip(name, x, stride)
        y = self._conv(f"{name}.c1", x, stride)
        y = self._act(y, *self._scale_shift(f"{name}.c1", y))
        mx.eval(y)  # the raw convolution output is released before the second one is made
        y = self._conv(f"{name}.c2", y, 1)
        mx.eval(y)  # the first activation is released before the add: a stage-0 block holds three maps, not four
        y = self._add_act(y, *self._scale_shift(f"{name}.c2", y), res)
        mx.eval(y)
        return y

    def stages(self, x: mx.array) -> Iterator[mx.array]:
        """The output of every stage (NDHWC, run dtype) of the volume `x` `[1, D, H, W, 1]`, one at a time."""
        y = self._stem(x)
        y = self._act(y, *self._scale_shift("stem", y))
        mx.eval(y)
        del x
        for i, blocks in enumerate(self.plan.n_conv_encoder):
            for j in range(blocks):
                y = self._block(i, j, y)
            yield y

    def __call__(self, volume: np.ndarray, shape: Sequence[int] | None = None) -> list[np.ndarray]:
        """Float32 feature maps `[C, D / s, H / s, W / s]` (cropped to `shape`, a volume's spatial size, if given).

        `volume`: the normalised, padded float32 `[1, 1, D, H, W]` input.
        """
        d, h, w = volume.shape[2:]
        x = mx.array(volume).reshape(1, d, h, w, 1).astype(self.dtype)
        out = []
        for stride, y in zip(self.strides_total, self.stages(x), strict=True):
            out.append(_fetch(y, _crop(shape, stride) if shape is not None else y.shape[1:4]))
            del y
        return out

    @property
    def strides_total(self) -> tuple[int, ...]:
        """The downsampling factor of every stage's map."""
        return tuple(math.prod(s[0] for s in self.plan.strides[: i + 1]) for i in range(self.n))


# --------------------------------------------------------------------------- the ViT


def _rotate_fn(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Half-split rotation `[a, b] -> [a cos - b sin, b cos + a sin]` in float32, rounded once to `x`'s dtype."""
    half = x.shape[-1] // 2
    a, b = x[..., :half].astype(mx.float32), x[..., half:].astype(mx.float32)
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1).astype(x.dtype)


def _swiglu_fn(gu: mx.array) -> mx.array:
    g, u = mx.split(gu, 2, axis=-1)
    return g * mx.sigmoid(g) * u


_rotate = mx.compile(_rotate_fn)
_swiglu = mx.compile(_swiglu_fn)
_residual = mx.compile(lambda x, y, g: x + y.astype(mx.float32) * g)


class MlxPrimus:
    """Primus on MLX in `dtype` (the name), from `prepare_vit(...)`: a `size^3` volume -> the token map."""

    def __init__(  # noqa: PLR0913 - the architecture
        self,
        p: Mapping[str, mx.array],
        dtype: str,
        *,
        size: int = 192,
        patch: int = 8,
        heads: int = 16,
        depth: int = 40,
    ) -> None:
        """Round the parameters to `dtype` (the float32 islands stay) and group them by block."""
        self.dtype = getattr(mx, dtype)
        self.size, self.patch, self.heads, self.depth = size, patch, heads, depth
        self.grid = size // patch
        self.p = {k: v for k, v in p.items() if not k.startswith("blocks.")}
        self.blocks = [
            {k[len(f"blocks.{i}.") :]: v for k, v in p.items() if k.startswith(f"blocks.{i}.")} for i in range(depth)
        ]
        self.rope = (p["rope.cos"].astype(mx.float32), p["rope.sin"].astype(mx.float32))
        self.dim = p["patch.b"].shape[0]

    def _block(self, w: Mapping[str, mx.array], t: mx.array) -> mx.array:
        """One EVA block on the float32 residual stream `t` `[N, C]`."""
        dt, h, c = self.dtype, self.heads, self.dim
        n, hd = t.shape[0], c // self.heads
        cos, sin = self.rope
        x = auto_layer_norm(t, w["n1.w"], w["n1.b"], _EPS).astype(dt)
        qkv = mx.addmm(w["qkv.b"], x, w["qkv.w"]).reshape(n, 3, h, hd)
        q = _rotate(qkv[:, 0].transpose(1, 0, 2), cos, sin)
        k = _rotate(qkv[:, 1].transpose(1, 0, 2), cos, sin)
        v = qkv[:, 2].transpose(1, 0, 2)
        mx.eval(q, k, v)  # evaluation points keep the lazy graph from holding the stages' buffers together
        o = attention(q[None], k[None], v[None], scale=hd**-0.5)[0].transpose(1, 0, 2).reshape(n, c)
        mx.eval(o)
        o = auto_layer_norm(o, w["an.w"], w["an.b"], _EPS)
        t = _residual(t, mx.addmm(w["proj.b"], o, w["proj.w"]), w["g1"])
        x = auto_layer_norm(t, w["n2.w"], w["n2.b"], _EPS).astype(dt)
        x = _swiglu(mx.addmm(w["fc1.b"], x, w["fc1.w"]))
        mx.eval(x)
        x = auto_layer_norm(x, w["mn.w"], w["mn.b"], _EPS)
        return _residual(t, mx.addmm(w["fc2.b"], x, w["fc2.w"]), w["g2"])

    def tokens(self, x: mx.array) -> mx.array:
        """The final-norm tokens `[N, C]` (run dtype) of the volume `x` `[size, size, size]` (run dtype)."""
        g, ps = self.grid, self.patch
        patches = x.reshape(g, ps, g, ps, g, ps).transpose(0, 2, 4, 1, 3, 5).reshape(g**3, ps**3)
        t = mx.addmm(self.p["patch.b"], patches, self.p["patch.w"]).astype(mx.float32)
        t = t + self.p["pos"]
        mx.eval(t)
        for w in self.blocks:
            t = self._block(w, t)
            mx.eval(t)
        return auto_layer_norm(t, self.p["norm.w"], self.p["norm.b"], _EPS).astype(self.dtype)

    def __call__(self, volume: np.ndarray, shape: Sequence[int] | None = None) -> list[np.ndarray]:
        """The float32 token map `[C, D / 8, H / 8, W / 8]` (cropped to `shape`, a volume's spatial size, if given).

        `volume`: the normalised float32 `[1, 1, size, size, size]` input.
        """
        s, g = self.size, self.grid
        x = mx.array(volume).reshape(s, s, s).astype(self.dtype)
        t = self.tokens(x)
        crop = _crop(shape, self.patch) if shape is not None else (g, g, g)
        y = t.reshape(1, g, g, g, self.dim)
        return [_fetch(y, crop)]
