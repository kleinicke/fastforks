"""nnU-Net v2's `PlainConvUNet` and `ResidualEncoderUNet` (3D, 3x3x3 kernels) in `mlx.core` operations (Apple MLX).

Written out instead of replayed from an export (`shared/mlx_graph`), channels-last (NDHWC) throughout:

- the stride-1 3x3x3 convolutions are `conv_mlx.conv3d` (F(4,3) Winograd per depth slice, the three depth taps one
  GEMM) in depth bands of at most `_BAND_MB` of transforms (the band reads one slice beyond either end and drops
  the two halo outputs), in float16 only (in float32 the kernel ran a 128^3 window in 16-60 s against 0.5 s with
  `mx.conv3d`); the small deep maps and the stride-2 convolutions are `mx.conv3d`; the one-channel input
  layer is an im2col of the 27 taps and one GEMM (`mx.conv3d` is 4x slower there);
- the convolution biases in front of an instance norm are left out (the norm subtracts them again);
- every instance norm takes float32 statistics in one pass (`graph_mlx.channel_stats`); the float32 scale and shift
  are rounded to the activation dtype and applied with the LeakyReLU in one compiled elementwise kernel (`_norm_act`);
- the stride-2 transposed convolutions (kernel 2) are one GEMM to the eight output phases and an interleave;
- the residual encoder's `BasicBlockD`: the skip is the 2x2x2 mean (in float32) and a 1x1x1 GEMM with its norm;
- only the last segmentation head runs (no deep supervision), as a GEMM; the predictor applies it to a few depth
  planes at a time (`features` / `head`), so the logits of a window with 100+ heads are never held at once.

The window is one lazy graph, not compiled and not evaluated layer by layer. Its cost beyond the arithmetic is fresh
Metal allocations (zero-filled pages) for the transients; the runner asks for a 2 GB buffer cache (`volume._mlx`).
Dataset291, one 128^3 window, float16 (ms):

| buffer cache | lazy, band 512 MB | layer by layer | lazy, band 128 MB |
|---|---|---|---|
| 128 MB (the base) | 420 | 495 | |
| 2 GB | 350 | 460 | 360 |
| unlimited (about 6 GB held) | 255 | 256 | |

`mx.compile` of the whole forward ran 806 ms.

`MlxUNet.logits` is the window forward the predictor's MLX loop calls (`[1, D, H, W, C]` -> `[1, D, H, W, heads]` in the
run dtype; `features` and `head` are its two halves); `__call__` is the `UNet` call on torch tensors for `Predictor`'s
general path.
"""

from __future__ import annotations

import os
from functools import cache
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import WeightsError
from fastforks._core.mlx import mx, to_mx
from fastforks.kernels.conv_mlx import ops as conv_ops
from fastforks.kernels.graph_mlx import ops
from fastforks.shared.mlx_port import tap

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import torch

    from fastforks.volume._nnunet import Plan

LAYOUT = "unet-v1"  # the parameter layout of `params` (the conversion cache's name)
_BAND_MB = int(os.environ.get("FF_UNET_BAND_MB", "128"))  # Winograd transforms per depth band
_WINO_MIN = 16**3  # voxels per sample below which `mx.conv3d` wins (measured: 16^3 2.5x faster, 8^3 mixed)


def params(sd: Mapping[str, torch.Tensor], plan: Plan) -> dict[str, mx.array]:
    """The float32 parameters of a `UNet` state dict in this module's layout (OIDHW -> ODHWI, the heads as GEMMs)."""

    def ohwi(t: torch.Tensor) -> mx.array:
        return to_mx(t.detach().float().permute(0, 2, 3, 4, 1).contiguous())

    def f32(t: torch.Tensor) -> mx.array:
        return to_mx(t.detach().float().contiguous())

    out: dict[str, mx.array] = {}

    def block(dst: str, src: str) -> None:
        out[f"{dst}.w"] = ohwi(sd[f"{src}.conv.weight"])
        out[f"{dst}.g"], out[f"{dst}.b"] = f32(sd[f"{src}.norm.weight"]), f32(sd[f"{src}.norm.bias"])

    n = len(plan.features)
    if plan.network == "resenc":
        block("es", "encoder.stem.convs.0")
        for name, src, *_ in _res_blocks(plan):
            block(f"{name}a", f"{src}.conv1")
            block(f"{name}b", f"{src}.conv2")
        out.update(_skip_params(sd, plan))
    else:
        for name, src in ((f"e{i}.{j}", f"encoder.stages.{i}.0.convs.{j}") for i, j in _plain_blocks(plan)):
            block(name, src)
    for s in range(n - 1):
        w = sd[f"decoder.transpconvs.{s}.weight"].detach().float()  # [Cin, Cout, 2, 2, 2]
        out[f"t{s}.w"] = to_mx(w.permute(0, 2, 3, 4, 1).reshape(w.shape[0], -1).contiguous())  # [Cin, 8 * Cout]
        if f"decoder.transpconvs.{s}.bias" in sd:
            out[f"t{s}.b"] = f32(sd[f"decoder.transpconvs.{s}.bias"])
        for j in range(plan.n_conv_decoder[s]):
            block(f"d{s}.{j}", f"decoder.stages.{s}.convs.{j}")
    head = sd[f"decoder.seg_layers.{n - 2}.weight"].detach().float()  # [heads, C, 1, 1, 1]
    out["head.w"] = to_mx(head.reshape(head.shape[0], -1).T.contiguous())
    out["head.b"] = f32(sd[f"decoder.seg_layers.{n - 2}.bias"])
    _check_read(sd)
    return out


def _check_read(sd: Mapping[str, torch.Tensor]) -> None:
    """Raise `WeightsError` for a parameter `params` neither reads nor leaves out on purpose."""
    # read or left out on purpose: the biases in front of a norm, the deep-supervision heads
    unread = {k for k in sd if not k.endswith(".conv.bias") and not k.startswith("decoder.seg_layers.")}
    layers = ("encoder.stem.", "encoder.stages.", "decoder.stages.")
    unread -= {k for k in unread if k.startswith(layers) and (".norm." in k or k.endswith(".conv.weight"))}
    unread -= {k for k in unread if k.startswith("decoder.transpconvs.")}
    if unread:
        msg = f"nnU-Net checkpoint: parameters the MLX U-Net does not read: {sorted(unread)[:5]}"
        raise WeightsError(msg)


def _skip_params(sd: Mapping[str, torch.Tensor], plan: Plan) -> dict[str, mx.array]:
    """The residual encoder's projected skips: the 1x1x1 convolutions as GEMMs `[Cin, Cout]` and their norms."""
    out: dict[str, mx.array] = {}
    for name, src, cin, cout, stride in _res_blocks(plan):
        if cin != cout:
            at = f"{src}.skip.{int(stride != 1)}"  # behind the average pool of a stride-2 block
            w = sd[f"{at}.conv.weight"].detach().float()  # [Cout, Cin, 1, 1, 1]
            out[f"{name}k.w"] = to_mx(w.reshape(cout, cin).T.contiguous())
            for k, key in (("g", "weight"), ("b", "bias")):
                out[f"{name}k.{k}"] = to_mx(sd[f"{at}.norm.{key}"].detach().float().contiguous())
    return out


def supported(plan: Plan) -> bool:
    """Whether `MlxUNet` runs `plan`: a 3D U-Net (plain or residual encoder), 3x3x3 kernels, strides 1 then 2."""
    return (
        plan.dims == 3  # noqa: PLR2004
        and all(tuple(k) == (3, 3, 3) for k in plan.kernel_sizes)
        and tuple(plan.strides[0]) == (1, 1, 1)
        and all(tuple(s) == (2, 2, 2) for s in plan.strides[1:])
        and all(n % 2 ** (len(plan.features) - 1) == 0 for n in plan.patch_size)
    )


def _plain_blocks(plan: Plan) -> list[tuple[int, int]]:
    """`(stage, conv)` of the plain encoder's convolutions, in order."""
    return [(i, j) for i in range(len(plan.features)) for j in range(plan.n_conv_encoder[i])]


def _res_blocks(plan: Plan) -> Iterator[tuple[str, str, int, int, int]]:
    """`(name, state dict prefix, channels in, channels out, stride)` of the residual encoder's blocks, in order."""
    cin = plan.stem or plan.features[0]
    for i, cout in enumerate(plan.features):
        for j in range(plan.n_conv_encoder[i]):
            stride = plan.strides[i][0] if j == 0 else 1
            yield f"e{i}.{j}", f"encoder.stages.{i}.blocks.{j}", cin, cout, stride
            cin = cout


def _pool(x: mx.array) -> mx.array:
    """`AvgPool3d(2, 2)` of `[N, D, H, W, C]`, summed in float32."""
    n, d, h, w, c = x.shape
    y = x.astype(mx.float32).reshape(n, d // 2, 2, h // 2, 2, w // 2, 2, c)
    return y.mean(axis=(2, 4, 6)).astype(x.dtype)


def _band_conv(x: mx.array, u: mx.array) -> mx.array:
    """`conv_ops.conv3d(x, u)` in depth bands whose transforms stay under `_BAND_MB` (halo slices dropped).

    Every second band is submitted (`mx.async_eval`): in one lazy graph all bands' transforms were alive at once
    (1.8 GB over the inputs in a 112 x 112 x 128 window's last decoder convolution, float16).
    """
    n, d, h, w, c = x.shape
    per_slice = 36 * n * -(-h // 4) * -(-w // 4) * (3 * c + u.shape[2]) * x.dtype.size
    band = max(2, (_BAND_MB << 20) // per_slice)
    if band >= d:
        return conv_ops.conv3d(x, u)
    outs = []
    for a in range(0, d, band):
        b = min(a + band, d)
        lo, hi = max(a - 1, 0), min(b + 1, d)
        outs.append(conv_ops.conv3d(x[:, lo:hi], u)[:, a - lo : b - lo])
        if len(outs) % 2 == 0 and b < d:
            mx.async_eval(outs[-2:])
    return mx.concatenate(outs, axis=1)


def _im2col_conv(x: mx.array, wk: mx.array) -> mx.array:
    """3x3x3 stride-1 convolution (padding 1) of a one-channel `x` `[N, D, H, W, 1]` with taps `wk` `[27, Cout]`."""
    d, h, w = x.shape[1:4]
    xp = mx.pad(x, [(0, 0), (1, 1), (1, 1), (1, 1), (0, 0)])
    cols = [xp[:, a : a + d, b : b + h, c : c + w] for a in range(3) for b in range(3) for c in range(3)]
    return mx.concatenate(cols, axis=-1) @ wk


def fp32(k: str) -> bool:
    """`params`' arrays kept float32 in a float16 run (and so cached): the instance norms' scale and shift."""
    return k[0] in "ed" and k.endswith((".g", ".b"))


class MlxUNet:
    """A `UNet` of `plan` on MLX in `dtype` (the name), from `params(...)`."""

    def __init__(self, p: Mapping[str, mx.array], plan: Plan, dtype: str) -> None:
        """Round the float32 parameters to `dtype` and transform the stride-1 kernels for Winograd."""
        self.plan = plan
        self.dtype = dt = getattr(mx, dtype)
        self.eps, self.slope = plan.norm_eps, plan.slope
        self.n = n = len(plan.features)
        self._convs: dict[str, tuple[Callable[[mx.array], mx.array], mx.array, mx.array]] = {}
        size = plan.patch_size[0] * plan.patch_size[1] * plan.patch_size[2]
        self.residual = plan.network == "resenc"
        self._skips: dict[str, tuple[mx.array, mx.array, mx.array]] = {}
        if self.residual:
            self._block("es", p, 1, size)
            for name, _, cin, cout, stride in _res_blocks(plan):
                voxels = size // 8 ** int(name[1 : name.index(".")])
                self._block(f"{name}a", p, stride, voxels)
                self._block(f"{name}b", p, 1, voxels)
                if cin != cout:
                    self._skips[name] = (p[f"{name}k.w"].astype(dt), p[f"{name}k.g"], p[f"{name}k.b"])
        else:
            for i in range(n):
                for j in range(plan.n_conv_encoder[i]):
                    stride = 2 if i and j == 0 else 1
                    self._block(f"e{i}.{j}", p, stride, size // 8**i)
        for s in range(n - 1):
            for j in range(plan.n_conv_decoder[s]):
                self._block(f"d{s}.{j}", p, 1, size // 8 ** (n - 2 - s))
        self._up = [(p[f"t{s}.w"].astype(dt), p.get(f"t{s}.b")) for s in range(n - 1)]
        self._up = [(w, None if b is None else b.astype(dt)) for w, b in self._up]
        self._head = (p["head.w"].astype(dt), p["head.b"].astype(dt))
        mx.eval(self._convs, self._skips, self._up, self._head)
        slope = plan.slope
        self._norm_act = mx.compile(lambda y, scale, shift: mx.maximum(v := y * scale + shift, v * slope))
        self._affine = mx.compile(lambda y, scale, shift: y * scale + shift)
        self._add_act = mx.compile(lambda y, res: mx.maximum(v := y + res, v * slope))

    def _block(self, name: str, p: Mapping[str, mx.array], stride: int, voxels: int) -> None:
        dt = self.dtype
        w = p[f"{name}.w"]
        cout, cin = w.shape[0], w.shape[-1]
        norm = (p[f"{name}.g"], p[f"{name}.b"])
        if stride == 1 and cin == 1:
            wk = w.reshape(cout, 27).T.astype(dt)  # taps in (d, h, w) order, as the im2col below
            self._convs[name] = (lambda x, wk=wk: _im2col_conv(x, wk), *norm)
        elif dt == mx.float16 and stride == 1 and cin >= 16 and cin % 2 == 0 and cout % 2 == 0 and voxels >= _WINO_MIN:  # noqa: PLR2004
            u = conv_ops.weights3d(w.astype(dt), 4, dt)
            self._convs[name] = (lambda x, u=u: _band_conv(x, u), *norm)
        else:
            wd = w.astype(dt)
            self._convs[name] = (lambda x, wd=wd, s=stride: mx.conv3d(x, wd, stride=s, padding=1), *norm)

    def _conv_norm_act(self, name: str, x: mx.array, *, act: bool = True) -> mx.array:
        conv, g, b = self._convs[name]
        return self._norm(conv(x), g, b, self._norm_act if act else self._affine)

    def _norm(self, y: mx.array, g: mx.array, b: mx.array, apply: Callable[..., mx.array]) -> mx.array:
        """Instance norm of `y` with scale `g` and shift `b`, applied by the compiled `apply`."""
        n, c = y.shape[0], y.shape[-1]
        out = []
        for i in range(n):  # instance norm: statistics per sample
            mean, var = ops.channel_stats(y[i].reshape(-1, c))
            scale = g * mx.rsqrt(var + self.eps)
            shift = b - mean * scale
            out.append(apply(y[i], scale.astype(y.dtype), shift.astype(y.dtype)))
        return out[0][None] if n == 1 else mx.stack(out)

    def _upsample(self, s: int, x: mx.array) -> mx.array:
        w, b = self._up[s]
        n, d, h, wd, c = x.shape
        co = w.shape[1] // 8
        y = (x.reshape(-1, c) @ w).reshape(n, d, h, wd, 2, 2, 2, co)
        if b is not None:
            y = y + b
        return y.transpose(0, 1, 4, 2, 5, 3, 6, 7).reshape(n, 2 * d, 2 * h, 2 * wd, co)

    def _basic_block(self, name: str, x: mx.array, stride: int) -> mx.array:
        res = x if stride == 1 else _pool(x)
        if name in self._skips:
            w, g, b = self._skips[name]
            y = (res.reshape(-1, res.shape[-1]) @ w).reshape(*res.shape[:-1], w.shape[1])
            res = self._norm(y, g, b, self._affine)
        y = self._conv_norm_act(f"{name}b", self._conv_norm_act(f"{name}a", x), act=False)
        return self._add_act(y, res)

    def _encode(self, x: mx.array) -> list[mx.array]:
        plan, skips = self.plan, []
        if self.residual:
            x = tap("encoder.stem.convs.0", self._conv_norm_act("es", x))
            for name, src, _, _, stride in _res_blocks(plan):
                x = tap(src, self._basic_block(name, x, stride))
                if int(name.split(".")[1]) == plan.n_conv_encoder[len(skips)] - 1:
                    skips.append(x)
            return skips
        for i in range(self.n):
            for j in range(plan.n_conv_encoder[i]):
                x = tap(f"encoder.stages.{i}.0.convs.{j}", self._conv_norm_act(f"e{i}.{j}", x))
            skips.append(x)
        return skips

    def _decode(self, x: mx.array) -> mx.array:
        plan, skips = self.plan, self._encode(x)
        x = skips.pop()
        for s in range(self.n - 1):
            x = mx.concatenate([self._upsample(s, x), skips.pop()], axis=-1)
            for j in range(plan.n_conv_decoder[s]):
                x = tap(f"decoder.stages.{s}.convs.{j}", self._conv_norm_act(f"d{s}.{j}", x))
        return x

    def features(self, x: mx.array) -> mx.array:
        """The decoder's output `[N, D, H, W, features]` (run dtype) of windows `[N, D, H, W, C]` (any float)."""
        return self._decode(x.astype(self.dtype))

    def head(self, x: mx.array) -> mx.array:
        """Logits `[..., heads]` of `features(...)` `[..., features]`."""
        w, b = self._head
        return (x.reshape(-1, x.shape[-1]) @ w + b).reshape(*x.shape[:-1], w.shape[1])

    def logits(self, x: mx.array) -> mx.array:
        """Logits `[N, D, H, W, heads]` (run dtype) of windows `[N, D, H, W, C]` (any float dtype)."""
        return self.head(self.features(x))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """`UNet.forward` on torch tensors: float32 logits `[B, heads, *patch]` of `[B, C, *patch]`."""
        import torch  # noqa: PLC0415 - the torch `Predictor` path only: a host run never calls this

        y = self.logits(to_mx(x.float().permute(0, 2, 3, 4, 1).contiguous())).astype(mx.float32)
        return torch.from_numpy(np.array(y)).permute(0, 4, 1, 2, 3).to(x.device)


def linear_table(n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """PyTorch's linear interpolation (`align_corners=False`) from `n` to `m`: `[m, 2]` source indices, weights."""
    x = np.maximum(np.float32(n / m) * (np.arange(m, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5), 0)
    i0 = np.minimum(x.astype(np.int32), n - 1)
    return np.stack([i0, np.minimum(i0 + 1, n - 1)], 1).astype(np.int32), (x - i0).astype(np.float32)


_ARGMAX_SOURCE = """
const uint3 g = thread_position_in_grid;
const size_t H = src_shape[1], W = src_shape[2];
const int C = src_shape[3];
const float tz = zt[g.z], ty = yt[g.y], tx = xt[g.x];
const size_t z0 = size_t(zi[2 * g.z]) * H, z1 = size_t(zi[2 * g.z + 1]) * H;
const size_t y0 = yi[2 * g.y], y1 = yi[2 * g.y + 1];
const size_t x0 = xi[2 * g.x], x1 = xi[2 * g.x + 1];
const device half* p000 = src + ((z0 + y0) * W + x0) * C;
const device half* p001 = src + ((z0 + y0) * W + x1) * C;
const device half* p010 = src + ((z0 + y1) * W + x0) * C;
const device half* p011 = src + ((z0 + y1) * W + x1) * C;
const device half* p100 = src + ((z1 + y0) * W + x0) * C;
const device half* p101 = src + ((z1 + y0) * W + x1) * C;
const device half* p110 = src + ((z1 + y1) * W + x0) * C;
const device half* p111 = src + ((z1 + y1) * W + x1) * C;
const float w000 = (1 - tz) * (1 - ty) * (1 - tx), w001 = (1 - tz) * (1 - ty) * tx;
const float w010 = (1 - tz) * ty * (1 - tx), w011 = (1 - tz) * ty * tx;
const float w100 = tz * (1 - ty) * (1 - tx), w101 = tz * (1 - ty) * tx;
const float w110 = tz * ty * (1 - tx), w111 = tz * ty * tx;
float best = -MAXFLOAT;
int label = 0;
int c = 0;
#define HEADS4(p) float4(half4(*(const device packed_half4*)(p + c)))
for (; c + 4 <= C; c += 4) {
    const float4 v = w000 * HEADS4(p000) + w001 * HEADS4(p001) + w010 * HEADS4(p010) + w011 * HEADS4(p011) +
                     w100 * HEADS4(p100) + w101 * HEADS4(p101) + w110 * HEADS4(p110) + w111 * HEADS4(p111);
    if (any(v > best)) {
        for (int k = 0; k < 4; ++k) {
            if (v[k] > best) {
                best = v[k];
                label = c + k;
            }
        }
    }
}
for (; c < C; ++c) {
    const float v = w000 * float(p000[c]) + w001 * float(p001[c]) + w010 * float(p010[c]) + w011 * float(p011[c]) +
                    w100 * float(p100[c]) + w101 * float(p101[c]) + w110 * float(p110[c]) + w111 * float(p111[c]);
    if (v > best) {
        best = v;
        label = c;
    }
}
#undef HEADS4
out[(size_t(g.z) * yt_shape[0] + g.y) * xt_shape[0] + g.x] = ushort(label);
"""


@cache
def _argmax_kernel() -> Any:  # noqa: ANN401 - an `mx.fast` kernel
    return mx.fast.metal_kernel(
        name="vol_trilinear_argmax",
        input_names=["src", "zi", "zt", "yi", "yt", "xi", "xt"],
        output_names=["out"],
        header="",
        source=_ARGMAX_SOURCE,
    )


def trilinear_argmax(
    src: mx.array, z: tuple[np.ndarray, np.ndarray], y: tuple[np.ndarray, np.ndarray], x: tuple[np.ndarray, np.ndarray]
) -> mx.array:
    """Argmax over the heads of float16 `[D, H, W, heads]` logits interpolated at the axes' `linear_table`s.

    The labels `[len z, len y, len x]` (uint16; ties: the first head). One thread per output voxel reads its eight
    neighbours' heads, so no resampled logits are ever held.
    """
    tables = [mx.array(a) for pair in (z, y, x) for a in pair]
    shape = (len(z[1]), len(y[1]), len(x[1]))
    return _argmax_kernel()(
        inputs=[mx.contiguous(src), *tables],
        grid=(shape[2], shape[1], shape[0]),
        threadgroup=(32, 8, 1),
        output_shapes=[shape],
        output_dtypes=[mx.uint16],
    )[0]
