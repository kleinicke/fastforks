"""nnInteractive's `ResidualEncoderUNet` (ResEnc-L: stem, six residual stages, k=2 transposed convs) in `mlx.core`.

Written out instead of replayed from an exported graph (`shared/mlx_graph`), channels-last (NDHWC) throughout, one
192^3 patch of 8 channels at a time (`MlxResEnc.mask`: the argmax over the two heads, uint8):

- the stride-1 3x3x3 convolutions of float16 maps are `conv_mlx.conv3d` (F(4,3) Winograd) and those of float32 maps
  `mx.conv3d`, both in depth bands (halo slices dropped, written in place into one output) so that neither the
  transforms nor the library's workspace scale with the 192^3 volume; the stem (8 channels in), the stride-2
  convolutions and the small deep maps are plain `mx.conv3d`;
- a decoder conv takes its band of `concat([upsample(x), skip])` straight from the low-resolution map, so the
  full-resolution upsampled map and the concatenation are never held;
- the convolution biases in front of an instance norm are left out (the norm subtracts them again);
- every instance norm takes float32 statistics in one pass (`graph_mlx.channel_stats`); the scale and shift are
  rounded to the activation dtype and applied, with the LeakyReLU, in one compiled elementwise kernel;
- a residual block ends in one such kernel too: `leaky(conv2 * scale + shift + skip)`, the skip's own norm (the 1x1
  projection of the average-pooled input) folded in, so the projection's normalised map is never made;
- the stride-2 transposed convolutions (kernel 2) are one GEMM to the eight output phases and an interleave;
- only the last segmentation head runs (no deep supervision), as a GEMM.

The patch is one lazy graph (not compiled); evaluating it layer by layer lowers the peak no further.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from fastforks._core.errors import WeightsError
from fastforks._core.mlx import mx, to_mx
from fastforks.kernels.conv_mlx import ops as conv_ops
from fastforks.kernels.graph_mlx import ops
from fastforks.shared.mlx_port import tap

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import torch

    from fastforks.volume._nnunet import Plan

LAYOUT = "resenc-unet-v1"  # the parameter layout of `prepare` (the conversion cache's name)
SOURCES = (Path(__file__),)
_BAND_MB = 128  # Winograd transforms per depth band (measured: 64 is 4% slower, 256 holds 0.5 GB more)
_DIRECT_MB = 128  # the same for the library conv (float32, thin channels)
_WINO_MIN = 16**3  # voxels per sample below which `mx.conv3d` wins (measured on the plain U-Net: 16^3 2.5x faster)


def supported(plan: Plan) -> bool:
    """Whether `MlxResEnc` runs `plan`: a 3D `ResidualEncoderUNet`, 3x3x3 kernels, strides 1 (first stage) or 2."""
    return (
        plan.network == "resenc"
        and plan.dims == 3  # noqa: PLR2004
        and all(tuple(k) == (3, 3, 3) for k in plan.kernel_sizes)
        and tuple(plan.strides[0]) == (1, 1, 1)
        and all(tuple(s) == (2, 2, 2) for s in plan.strides[1:])
        and all(n == 1 for n in plan.n_conv_decoder)
        and all(n % 2 ** (len(plan.features) - 1) == 0 for n in plan.patch_size)
    )


def _ohwi(t: torch.Tensor) -> mx.array:
    return to_mx(t.detach().float().permute(0, 2, 3, 4, 1).contiguous())


def _f32(t: torch.Tensor) -> mx.array:
    return to_mx(t.detach().float().contiguous())


def _gemm(t: torch.Tensor) -> mx.array:  # [O, I, *k] (a 1x1x1 kernel) -> [I, O]
    return to_mx(t.detach().float().reshape(t.shape[0], -1).T.contiguous())


def prepare(sd: Mapping[str, torch.Tensor], plan: Plan) -> dict[str, mx.array]:
    """The float32 parameters of a `UNet` (ResEnc) state dict in this module's layout (OIDHW -> ODHWI, GEMM weights)."""
    out: dict[str, mx.array] = {}
    read: set[str] = set()

    def block(dst: str, src: str, *, one: bool = False) -> None:
        out[f"{dst}.w"] = _gemm(sd[f"{src}.conv.weight"]) if one else _ohwi(sd[f"{src}.conv.weight"])
        out[f"{dst}.gamma"], out[f"{dst}.beta"] = _f32(sd[f"{src}.norm.weight"]), _f32(sd[f"{src}.norm.bias"])
        read.update(f"{src}.{k}" for k in ("conv.weight", "conv.bias", "norm.weight", "norm.bias"))

    n = len(plan.features)
    block("stem", "encoder.stem.convs.0")
    for i in range(n):
        for j in range(plan.n_conv_encoder[i]):
            base = f"encoder.stages.{i}.blocks.{j}"
            block(f"e{i}.{j}.1", f"{base}.conv1")
            block(f"e{i}.{j}.2", f"{base}.conv2")
            for k in (0, 1):  # after the average pool, if any
                if f"{base}.skip.{k}.conv.weight" in sd:
                    block(f"e{i}.{j}.s", f"{base}.skip.{k}", one=True)
    for s in range(n - 1):
        w = sd[f"decoder.transpconvs.{s}.weight"].detach().float()  # [Cin, Cout, 2, 2, 2]
        out[f"t{s}.w"] = to_mx(w.permute(0, 2, 3, 4, 1).reshape(w.shape[0], -1).contiguous())  # [Cin, 8 * Cout]
        out[f"t{s}.b"] = _f32(sd[f"decoder.transpconvs.{s}.bias"])
        read.update(f"decoder.transpconvs.{s}.{k}" for k in ("weight", "bias"))
        block(f"d{s}", f"decoder.stages.{s}.convs.0")
    head = f"decoder.seg_layers.{n - 2}"
    out["head.w"], out["head.b"] = _gemm(sd[f"{head}.weight"]), _f32(sd[f"{head}.bias"])
    # left out on purpose: the deep-supervision heads
    unread = {k for k in sd if k not in read and not k.startswith("decoder.seg_layers.")}
    if unread:
        msg = f"nnInteractive checkpoint: parameters the MLX ResEnc U-Net does not read: {sorted(unread)[:5]}"
        raise WeightsError(msg)
    return out


def fp32(k: str) -> bool:
    """`prepare`'s arrays kept float32 in a float16 run (and so cached): the instance norms' scale and shift."""
    return k.endswith((".gamma", ".beta"))


def _bands(d: int, band: int) -> list[tuple[int, int, int, int]]:
    """Depth bands `(a, b, lo, hi)`: output slices `a:b` need input slices `lo:hi` (a one-slice halo each side)."""
    return [(a, min(a + band, d), max(a - 1, 0), min(a + band + 1, d)) for a in range(0, d, band)]


def _band_slices(h: int, w: int, channels: tuple[int, int], size: int, *, wino: bool) -> int:
    """Depth slices per band: the Winograd transforms (`_BAND_MB`) or the library conv's workspace (`_DIRECT_MB`)."""
    cin, cout = channels
    if wino:
        return max(2, (_BAND_MB << 20) // (36 * -(-h // 4) * -(-w // 4) * (3 * cin + cout) * size))
    return max(2, (_DIRECT_MB << 20) // (h * w * max(cin, cout) * size))


def _banded(
    f: Callable[[mx.array], mx.array],
    chunk: Callable[[int, int], mx.array],
    shape: tuple[int, int, int, int],
    band: int,
    dtype: mx.Dtype,
) -> mx.array:
    """`f` (a zero padded 3x3x3 conv) of the input depth slices `chunk(lo, hi)`, in bands of `band` output slices.

    The halo slices of each band are dropped and the bands are written in place into one output (a concatenate would
    hold a second copy of it); `shape` is the output's `(D, H, W, Cout)`.
    """
    d, h, w, cout = shape
    if band >= d:
        return f(chunk(0, d))
    out = mx.zeros((1, d, h, w, cout), dtype)
    for a, b, lo, hi in _bands(d, band):
        out[:, a:b] = f(chunk(lo, hi))[:, a - lo : b - lo]
    return out


def _avgpool(x: mx.array) -> mx.array:
    """`nn.AvgPool3d(2, 2)` of `[1, D, H, W, C]` (even sizes)."""
    n, d, h, w, c = x.shape
    return x.reshape(n, d // 2, 2, h // 2, 2, w // 2, 2, c).mean(axis=(2, 4, 6))


class MlxResEnc:
    """A ResEnc `UNet` of `plan` on MLX in `dtype` (the name), from `prepare(...)`."""

    def __init__(self, p: Mapping[str, mx.array], plan: Plan, dtype: str) -> None:
        """Round the float32 parameters to `dtype` and transform the stride-1 kernels for Winograd."""
        self.plan = plan
        self.dtype = dt = getattr(mx, dtype)
        self.eps = plan.norm_eps
        self.n = n = len(plan.features)
        self._conv: dict[str, Callable[[mx.array], mx.array]] = {}
        self._banded: dict[str, tuple[Callable[[mx.array], mx.array], bool, int]] = {}  # conv, Winograd, Cout
        self._held: list[mx.array] = []  # the converted kernels, evaluated once below
        self._norm: dict[str, tuple[mx.array, mx.array]] = {}
        size = plan.patch_size[0] * plan.patch_size[1] * plan.patch_size[2]
        self._add("stem", p, 1, size)
        for i in range(n):
            for j in range(plan.n_conv_encoder[i]):
                stride = 2 if i and j == 0 else 1
                self._add(f"e{i}.{j}.1", p, stride, size // 8**i)
                self._add(f"e{i}.{j}.2", p, 1, size // 8**i)
                if f"e{i}.{j}.s.w" in p:
                    self._add(f"e{i}.{j}.s", p, 1, 0)
        for s in range(n - 1):
            self._add(f"d{s}", p, 1, size // 8 ** (n - 2 - s))
        self._pool = {f"e{i}.0": i > 0 for i in range(n)}
        self._up = [(p[f"t{s}.w"].astype(dt), p[f"t{s}.b"].astype(dt)) for s in range(n - 1)]
        self._head = (p["head.w"].astype(dt), p["head.b"].astype(dt))
        mx.eval(self._held, self._up, self._head)
        slope = plan.slope

        def act(v: mx.array) -> mx.array:
            return mx.maximum(v, v * slope)

        self._norm_act = mx.compile(lambda y, s, b: act(y * s + b))
        self._res = mx.compile(lambda y, s, b, r: act(y * s + b + r))
        self._res_skip = mx.compile(lambda y, s, b, r, rs, rb: act(y * s + b + (r * rs + rb)))

    def _add(self, name: str, p: Mapping[str, mx.array], stride: int, voxels: int) -> None:
        dt = self.dtype
        w = p[f"{name}.w"]
        self._norm[name] = (p[f"{name}.gamma"], p[f"{name}.beta"])
        if name.endswith(".s"):  # the 1x1 projection of the skip: [Cin, Cout]
            wk = w.astype(dt)
            self._conv[name] = lambda x, wk=wk: (x.reshape(-1, wk.shape[0]) @ wk).reshape(*x.shape[:-1], wk.shape[1])
            self._held.append(wk)
            return
        cout, cin = w.shape[0], w.shape[-1]
        if dt == mx.float16 and stride == 1 and cin >= 16 and cin % 2 == 0 and cout % 2 == 0 and voxels >= _WINO_MIN:  # noqa: PLR2004
            u = conv_ops.weights3d(w.astype(dt), 4, dt)
            self._add_banded(name, lambda x, u=u: conv_ops.conv3d(x, u), wino=True, cout=cout)
            self._held.append(u)
        else:
            wd = w.astype(dt)
            if stride == 1 and voxels >= _WINO_MIN:
                self._add_banded(name, lambda x, wd=wd: mx.conv3d(x, wd, padding=1), wino=False, cout=cout)
            else:
                self._conv[name] = lambda x, wd=wd, s=stride: mx.conv3d(x, wd, stride=s, padding=1)
            self._held.append(wd)

    def _add_banded(self, name: str, f: Callable[[mx.array], mx.array], *, wino: bool, cout: int) -> None:
        self._banded[name] = (f, wino, cout)
        self._conv[name] = lambda x: self._run(name, lambda lo, hi: x[:, lo:hi], x.shape[1:4], x.shape[4])

    def _run(self, name: str, chunk: Callable[[int, int], mx.array], dhw: tuple[int, ...], cin: int) -> mx.array:
        f, wino, cout = self._banded[name]
        d, h, w = dhw
        band = _band_slices(h, w, (cin, cout), self.dtype.size, wino=wino)
        return _banded(f, chunk, (d, h, w, cout), band, self.dtype)

    def _scale_shift(self, y: mx.array, name: str) -> tuple[mx.array, mx.array]:
        """The instance norm of `y` `[1, D, H, W, C]` as a float32 scale and shift per channel, in `y`'s dtype."""
        g, b = self._norm[name]
        mean, var = ops.channel_stats(y.reshape(-1, y.shape[-1]))
        scale = g * mx.rsqrt(var + self.eps)
        shift = b - mean * scale
        return scale.astype(y.dtype), shift.astype(y.dtype)

    def _conv_norm_act(self, name: str, x: mx.array) -> mx.array:
        y = self._conv[name](x)
        return self._norm_act(y, *self._scale_shift(y, name))

    def _block(self, i: int, j: int, x: mx.array) -> mx.array:
        """`BasicBlockD`: `leaky(norm(conv2(leaky(norm(conv1(x))))) + skip(x))`."""
        name = f"e{i}.{j}"
        y = self._conv[f"{name}.2"](self._conv_norm_act(f"{name}.1", x))
        s2, b2 = self._scale_shift(y, f"{name}.2")
        r = _avgpool(x) if self._pool.get(name) else x
        if f"{name}.s" not in self._conv:
            return self._res(y, s2, b2, r)
        r = self._conv[f"{name}.s"](r)
        return self._res_skip(y, s2, b2, r, *self._scale_shift(r, f"{name}.s"))

    def _decode(self, s: int, x: mx.array, skip: mx.array) -> mx.array:
        """Decoder stage `s`: conv, norm, activation of `concat([upsample(x), skip])` (not held whole if banded)."""
        name = f"d{s}"

        def chunk(lo: int, hi: int) -> mx.array:  # the upsampled rows `lo:hi` (from the rows of `x` that cover them)
            l2, h2 = lo // 2, -(-hi // 2)
            return mx.concatenate(
                [self._upsample(s, x[:, l2:h2])[:, lo - 2 * l2 : hi - 2 * l2], skip[:, lo:hi]], axis=-1
            )

        if name in self._banded:
            y = self._run(name, chunk, skip.shape[1:4], self._up[s][0].shape[1] // 8 + skip.shape[-1])
        else:
            y = self._conv[name](chunk(0, skip.shape[1]))
        return self._norm_act(y, *self._scale_shift(y, name))

    def _upsample(self, s: int, x: mx.array) -> mx.array:
        w, b = self._up[s]
        n, d, h, wd, c = x.shape
        co = w.shape[1] // 8
        y = (x.reshape(-1, c) @ w).reshape(n, d, h, wd, 2, 2, 2, co)
        y = y + b
        return y.transpose(0, 1, 4, 2, 5, 3, 6, 7).reshape(n, 2 * d, 2 * h, 2 * wd, co)

    def _forward(self, x: mx.array) -> mx.array:
        """The head's logits `[1, D, H, W, heads]` of `[1, D, H, W, C]` (run dtype)."""
        plan, skips = self.plan, []
        x = tap("encoder.stem.convs.0", self._conv_norm_act("stem", x))
        for i in range(self.n):
            for j in range(plan.n_conv_encoder[i]):
                x = self._block(i, j, x)
            x = tap(f"encoder.stages.{i}", x)
            skips.append(x)
        x = skips.pop()
        for s in range(self.n - 1):
            x = self._decode(s, x, skips.pop())
            x = tap(f"decoder.stages.{s}.convs.0", x)
        w, b = self._head
        return (x.reshape(-1, x.shape[-1]) @ w + b).reshape(*x.shape[:-1], w.shape[1])

    def logits(self, x: mx.array) -> mx.array:
        """Logits `[1, D, H, W, heads]` (run dtype) of one patch `[1, D, H, W, C]` (any float dtype)."""
        return self._forward(x.astype(self.dtype))

    def mask(self, x: mx.array) -> mx.array:
        """The mask `[D, H, W]` (uint8: the argmax over the heads) of one patch `[1, D, H, W, C]`."""
        return mx.argmax(self.logits(x)[0], axis=-1).astype(mx.uint8)
