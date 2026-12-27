"""nnU-Net v2 inference on the GPU: plans, U-Nets, preprocessing, sliding window, labels.

Ported from nnunetv2 2.8.1 (`nnUNetPredictor`, `DefaultPreprocessor`, `LabelManager`, Apache-2.0) and
dynamic_network_architectures 0.4.4 (`PlainConvUNet`, `ResidualEncoderUNet`, Apache-2.0); the networks keep
upstream's state-dict keys. 2D configurations run as 3D networks with depth-1 kernels on one slice per window (the
same sums). The plans are read by `fastforks.volume._plan` (no torch); resampling and the nonzero mask are
`fastforks.volume._resample`. Differences, all on purpose:

* Everything runs on the model's device (upstream: numpy / scipy on the CPU between the network calls).
* The `[classes, D, H, W]` logits are never held in full when no resampling back is needed (3D): windows are
  accumulated per step along the first axis and every slab is decided as soon as no later window touches it
  (upstream: the full float16 logits on the device, then copied to the CPU). Same sums in the same order.
* Where the decoder features of all folds are fewer than the classes, they are accumulated instead, and the networks'
  last layers run once per finished plane (as nnunetv2 2.9 does).
* Folds are summed per window (upstream: per volume), without dividing by their number.
"""

from __future__ import annotations

import itertools
import math
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import InputError
from fastforks._core.tracing import exporting_for_mlx, in_onnx_export
from fastforks._core.upload import to_device
from fastforks.volume import _resample
from fastforks.volume._plan import _2D, MAX_RESAMPLED_VOXELS, Norm, Plan, depth_slices, read_plan, sliding_steps

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

__all__ = ["Encoder", "Norm", "Plan", "Predictor", "UNet", "gaussian", "read_plan", "sliding_steps"]

_TAPS_UP_ELEMENTS = 1 << 21  # fixed: below it the cuDNN transpose is as fast or faster (8^3 x 320: 0.072 vs 0.082 ms)
_HEAD_TILE_BYTES = 128 << 20  # fixed: scores of all classes held at once (`_scores`), as float16
# fixed: `_ConvNormAct.forward_` convolves depth slabs of about this size, for maps of at least four slabs (224^3, 32
# channels: 20 slices; nnFoundation-CNN at 200^3: 2 % slower, peak 2325 -> 2092 MiB)
_SLAB_BYTES = 64 << 20
_STATS_ELEMENTS = 8 << 20  # fixed: float64 z-score statistics over 32 MiB float32 slices (64 MiB float64 copies)


def conv3d(
    conv: nn.Conv3d, x: torch.Tensor, bias: torch.Tensor | None, padding: Sequence[int] | None = None
) -> torch.Tensor:
    """`conv`'s convolution of `x` with `bias` (`padding` replaces its own), as `F.conv3d`.

    A convolution the kernels runners mark `half_acc` (`fuse_blocks`) runs on `cudnn_hacc` in float16 inference.
    """
    pad = conv.padding if padding is None else padding
    if getattr(conv, "half_acc", False) and x.is_cuda and x.dtype == torch.float16 and not torch.is_grad_enabled():
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only

        return cudnn_hacc.conv_half_acc(x, conv.weight, bias, pad, conv.stride, conv.dilation)  # ty: ignore[invalid-argument-type]
    return F.conv3d(x, conv.weight, bias, conv.stride, pad, conv.dilation, conv.groups)


class _ConvNormAct(nn.Module):
    """`ConvDropoutNormReLU` without dropout: conv, InstanceNorm (affine), LeakyReLU (slope 1: none)."""

    def __init__(  # noqa: PLR0913 - the block's arguments
        self,
        cin: int,
        cout: int,
        k: tuple[int, ...],
        stride: tuple[int, ...],
        plan: Plan,
        *,
        act: bool = True,
        bias: bool | None = None,
    ) -> None:
        super().__init__()
        pad = tuple((i - 1) // 2 for i in k)
        b = plan.conv_bias if bias is None else bias
        self.conv = nn.Conv3d(cin, cout, k, stride, pad, bias=b)  # ty: ignore[invalid-argument-type]
        self.norm = nn.InstanceNorm3d(cout, eps=plan.norm_eps, affine=True)
        self.slope = plan.slope if act else 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv
        if conv.bias is not None and exporting_for_mlx():
            # The instance norm removes any per-channel constant: on MLX the bias is one more pass over the map.
            return self.norm_act(F.conv3d(x, conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups))
        return self.norm_act(conv3d(conv, x, conv.bias))

    def norm_act(self, y: torch.Tensor) -> torch.Tensor:
        """`leaky_relu(norm(y))` as one scale / shift per channel: `InstanceNorm3d` on `channels_last_3d` is slow."""
        var, mean = torch.var_mean(y, dim=(2, 3, 4), correction=0, keepdim=True)
        w, b = (t.view(1, -1, 1, 1, 1) for t in (self.norm.weight, self.norm.bias))
        scale = w.float() * torch.rsqrt(var.float() + self.norm.eps)
        shift = b.float() - mean.float() * scale
        scale, shift = scale.to(y.dtype), shift.to(y.dtype)
        if y.is_cuda and not (torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.jit.is_tracing()):
            # This input is the fresh convolution output. The broadcast affine reads each voxel once.
            torch.addcmul(shift, y, scale, out=y)
        else:
            y = torch.addcmul(shift, y, scale)
        return y if self.slope == 1.0 else F.leaky_relu_(y, self.slope)

    def forward_(self, y: torch.Tensor, depth: int) -> torch.Tensor:
        """`forward(y)` written over `y`, the convolution `depth` slices at a time (`slab_depth`)."""
        return self.norm_act(_conv_slabs_(self.conv, y, self.conv.bias, depth))


def slab_depth(conv: nn.Conv3d, y: torch.Tensor) -> int:
    """Depth slices per slab for `_ConvNormAct.forward_(y)`; 0 where it does not apply or `y` is under four slabs.

    It applies to an inference-mode CUDA map and a same-width, stride-1 convolution with a depth kernel of 3.
    """
    if (
        y.dim() != len(conv.kernel_size) + 2
        or not y.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return 0
    if torch.jit.is_tracing() or in_onnx_export() or exporting_for_mlx():
        return 0
    same = conv.in_channels == conv.out_channels and conv.groups == 1 and conv.padding_mode == "zeros"
    if (
        not same
        or any(s != 1 for s in (*conv.stride, *conv.dilation))
        or (conv.kernel_size[0], conv.padding[0]) != (3, 1)
    ):
        return 0
    depth = max(2, _SLAB_BYTES // (y[:, :, 0].numel() * y.element_size()))
    return depth if depth * 4 <= y.shape[2] else 0


def _conv_slabs_(conv: nn.Conv3d, y: torch.Tensor, bias: torch.Tensor | None, depth: int) -> torch.Tensor:
    """`F.conv3d(y, conv.weight, bias)` (`conv`'s padding) written over `y`, `depth` (`slab_depth`) slices at a time.

    A slab reads one slice beyond either end. Its output overwrites the slices no later slab reads; its last slice,
    which the next slab still reads, is written once that slab has run. Peak: `y` and about two slabs, not two maps.
    """
    d, pad = y.shape[2], tuple(int(p) for p in conv.padding)  # `slab_depth`: no string padding, stride 1
    inner = (0, *pad[1:])
    held: torch.Tensor | None = None
    for a in range(0, d, depth):
        b = min(a + depth, d)
        if a == 0:  # the volume's ends: zero padding, the slice past the slab dropped
            out = conv3d(conv, y[:, :, : b + 1], bias)[:, :, :b]
        elif b == d:
            out = conv3d(conv, y[:, :, a - 1 :], bias)[:, :, 1:]
        else:
            out = conv3d(conv, y[:, :, a - 1 : b + 1], bias, inner)
        if held is not None:
            y[:, :, a - 1].copy_(held)
        y[:, :, a : b - 1].copy_(out[:, :, :-1])
        held = out[:, :, -1].clone()
        del out
    if held is not None:
        y[:, :, d - 1].copy_(held)
    return y


class _Stacked(nn.Module):
    """`StackedConvBlocks`: `n` conv blocks, the first with the stride."""

    def __init__(  # noqa: PLR0913, PLR0917 - StackedConvBlocks' arguments
        self, n: int, cin: int, cout: int, k: tuple[int, ...], stride: tuple[int, ...], plan: Plan
    ) -> None:
        super().__init__()
        ones = (1,) * len(k)
        self.convs = nn.Sequential(
            _ConvNormAct(cin, cout, k, stride, plan), *(_ConvNormAct(cout, cout, k, ones, plan) for _ in range(n - 1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convs(x)


class _AvgPool(nn.Module):
    """`nn.AvgPool3d(stride, stride)` as a float32 sum of strided views that keeps `channels_last_3d`.

    avg_pool3d copies such inputs to contiguous and back (192^3, 32 channels: 20 ms vs 7 ms). CUDA float16: one mean
    over a split view of the same layout (224^3, 32 channels: 1.9 ms vs 10.4 ms; the sum order differs, 1 ulp in ~5e6).
    """

    def __init__(self, stride: tuple[int, ...]) -> None:
        super().__init__()
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = x.shape[2:]
        if x.is_cuda and x.dtype == torch.float16:
            v = x[(..., *(slice(0, s * (n // s)) for s, n in zip(self.stride, dims, strict=True)))].movedim(1, -1)
            split = [k for s, n in zip(self.stride, dims, strict=True) for k in (n // s, s)]
            v = v.reshape(x.shape[0], *split, x.shape[1])
            return v.mean(dim=tuple(range(2, 2 * len(dims) + 1, 2))).movedim(-1, 1)
        views = (
            x[(..., *(slice(o, o + s * (n // s), s) for o, s, n in zip(offs, self.stride, dims, strict=True)))]
            for offs in itertools.product(*(range(s) for s in self.stride))
        )
        out = next(views).to(torch.float32, copy=True)
        for v in views:
            out.add_(v)
        return out.mul_(1.0 / math.prod(self.stride)).to(x.dtype)


class _BasicBlock(nn.Module):
    """`BasicBlockD`: two conv blocks (the second without nonlinearity) + the (avg-pooled, projected) input."""

    def __init__(self, cin: int, cout: int, k: tuple[int, ...], stride: tuple[int, ...], plan: Plan) -> None:
        super().__init__()
        self.conv1 = _ConvNormAct(cin, cout, k, stride, plan)
        self.conv2 = _ConvNormAct(cout, cout, k, (1,) * len(k), plan, act=False)
        ops: list[nn.Module] = []
        if any(s != 1 for s in stride):
            ops.append(_AvgPool(stride))
        if cin != cout:
            ones = (1,) * len(k)
            ops.append(_ConvNormAct(cin, cout, ones, ones, plan, act=False, bias=False))
        self.skip = nn.Sequential(*ops) if ops else None
        self.slope = plan.slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x if self.skip is None else self.skip(x)
        y = self.conv1(x)
        depth = slab_depth(self.conv2.conv, y)  # conv2 over conv1's map: one map less at the peak
        y = self.conv2.forward_(y, depth) if depth else self.conv2(y)
        return F.leaky_relu_(y.add_(res), self.slope)


class _ResStage(nn.Module):
    """`StackedResidualBlocks`: `n` basic blocks, the first with the stride."""

    def __init__(  # noqa: PLR0913, PLR0917 - StackedResidualBlocks' arguments
        self, n: int, cin: int, cout: int, k: tuple[int, ...], stride: tuple[int, ...], plan: Plan
    ) -> None:
        super().__init__()
        ones = (1,) * len(k)
        self.blocks = nn.Sequential(
            _BasicBlock(cin, cout, k, stride, plan), *(_BasicBlock(cout, cout, k, ones, plan) for _ in range(n - 1))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class Encoder(nn.Module):
    """dynamic_network_architectures' `PlainConvEncoder` / `ResidualEncoder` (stem + stages), upstream's keys."""

    def __init__(self, plan: Plan, in_channels: int) -> None:
        super().__init__()
        if plan.network == "resenc":
            stem = plan.stem or plan.features[0]
            self.stem = _Stacked(1, in_channels, stem, plan.kernel_sizes[0], (1, 1, 1), plan)
            cins = (stem, *plan.features[:-1])
            self.stages = nn.ModuleList(
                _ResStage(n, ci, co, k, s, plan)
                for n, ci, co, k, s in zip(
                    plan.n_conv_encoder, cins, plan.features, plan.kernel_sizes, plan.strides, strict=True
                )
            )
        else:
            self.stem = None
            cins = (in_channels, *plan.features[:-1])
            self.stages = nn.ModuleList(
                nn.Sequential(_Stacked(n, ci, co, k, s, plan))
                for n, ci, co, k, s in zip(
                    plan.n_conv_encoder, cins, plan.features, plan.kernel_sizes, plan.strides, strict=True
                )
            )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The output of every stage (the skips; the last is the bottleneck)."""
        if self.stem is not None:
            x = self.stem(x)
        skips = []
        for stage in self.stages:
            x = stage(x)
            skips.append(x)
        return skips


class _Decoder(nn.Module):
    def __init__(self, plan: Plan) -> None:
        super().__init__()
        f, n = plan.features, len(plan.features)
        self.transpconvs = nn.ModuleList(
            nn.ConvTranspose3d(
                f[-(s + 1)],
                f[-(s + 2)],
                plan.strides[-(s + 1)],  # ty: ignore[invalid-argument-type]
                plan.strides[-(s + 1)],  # ty: ignore[invalid-argument-type]
                bias=plan.conv_bias,
            )
            for s in range(n - 1)
        )
        self.stages = nn.ModuleList(
            _Stacked(plan.n_conv_decoder[s], 2 * f[-(s + 2)], f[-(s + 2)], plan.kernel_sizes[-(s + 2)], (1, 1, 1), plan)
            for s in range(n - 1)
        )
        self.seg_layers = nn.ModuleList(nn.Conv3d(f[-(s + 2)], plan.n_outputs, 1) for s in range(n - 1))

    def features(self, skips: Sequence[torch.Tensor], *, consume: bool = False) -> torch.Tensor:
        owned = consume and isinstance(skips, list)
        pending = skips if owned else list(skips)
        x = pending.pop()
        for up, layer in zip(self.transpconvs, self.stages, strict=True):
            x = self.up_stage(cast("nn.ConvTranspose3d", up), cast("_Stacked", layer), x, pending, owned)
        return x

    def up_stage(
        self,
        up: nn.ConvTranspose3d,
        stage: _Stacked,
        x: torch.Tensor,
        pending: list[torch.Tensor],
        owned: bool,  # noqa: ARG002, FBT001 - the kernels write over a consumed skip
    ) -> torch.Tensor:
        """`stage(cat(up(x), skip))` with the last of the `pending` skips, taken off the list."""
        return stage(_cat_consuming(up, x, pending.pop()))

    def forward(self, skips: Sequence[torch.Tensor], *, consume: bool = False) -> torch.Tensor:
        return self.seg_layers[-1](self.features(skips, consume=consume))


def _cat_consuming(up: nn.Module, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """`torch.cat((up(x), skip), 1)`, the skip copied in (and, when consumed, freed) before `up(x)` is made.

    The skip, the upsampled map and their concatenation are never alive together: at the full-resolution stage of
    nnInteractive (192^3 patch, 32 + 32 channels, float16) peak 2429 -> 1997 MiB.
    """
    c = skip.shape[1]
    fmt = (
        torch.channels_last_3d if skip.is_contiguous(memory_format=torch.channels_last_3d) else torch.contiguous_format
    )
    out = torch.empty((skip.shape[0], 2 * c, *skip.shape[2:]), dtype=skip.dtype, device=skip.device, memory_format=fmt)
    out[:, c:].copy_(skip)
    del skip
    _upsample(cast("nn.ConvTranspose3d", up), x, out[:, :c])  # the transposed conv makes the skip's channel count
    return out


def _upsample(up: nn.ConvTranspose3d, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """`up(x)`, written into `out` when given.

    Inference on CUDA float16 with kernel = stride (no overlapping taps): a 1x1 convolution to `taps * cout` channels,
    its bias added while scattering the taps into place. cuDNN runs the transpose as a strided dgrad plus a separate
    bias pass (64^3 x 64 -> 128^3 x 32 into a concat slice: 2.96 -> 1.35 ms). A GEMM is as fast but allocates the
    cuBLAS workspace (+32 MiB peak in these cuDNN-only networks).
    """
    s = up.stride
    if (
        not x.is_cuda
        or x.dtype != torch.float16
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or in_onnx_export()
        or exporting_for_mlx()
        or up.kernel_size != s
        or any(up.padding)
        or any(up.output_padding)
        or any(d != 1 for d in up.dilation)
        or up.groups != 1
        or x.numel() < _TAPS_UP_ELEMENTS
    ):
        y = up(x)
        return y if out is None else out.copy_(y)
    n, cin, d, h, w = x.shape
    cout = up.out_channels
    # [cin, cout, sd, sh, sw] -> one output channel per (sd, sh, sw, cout)
    weight = up.weight.permute(2, 3, 4, 1, 0).reshape(-1, cin, 1, 1, 1)
    taps = F.conv3d(x, weight.contiguous(memory_format=torch.channels_last_3d))
    taps = taps.permute(0, 2, 3, 4, 1).reshape(n, d, h, w, *s, cout)
    if out is None:
        out = torch.empty(
            (n, cout, d * s[0], h * s[1], w * s[2]),
            dtype=x.dtype,
            device=x.device,
            memory_format=torch.channels_last_3d,
        )
    view = out.permute(0, 2, 3, 4, 1).unflatten(1, (d, s[0])).unflatten(3, (h, s[1])).unflatten(5, (w, s[2]))
    view = view.permute(0, 1, 3, 5, 2, 4, 6, 7)
    if up.bias is None:
        view.copy_(taps)
    else:
        torch.add(taps, up.bias, out=view)
    return out


class UNet(nn.Module):
    """dynamic_network_architectures' `PlainConvUNet` / `ResidualEncoderUNet` (no deep supervision), upstream's keys.

    3D throughout; a 2D plan has depth-1 kernels and strides (`state_dict_of` lifts the 2D weights).
    """

    def __init__(self, plan: Plan, in_channels: int) -> None:
        """Build the network of `plan` for `in_channels` input channels."""
        super().__init__()
        self.plan = plan
        self.encoder = Encoder(plan, in_channels)
        self.decoder = _Decoder(plan)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits `[B, heads, *patch]` of `[B, C, *patch]`."""
        return self.decoder(self.encoder(x), consume=True)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Decoded patch features before the pointwise segmentation projection."""
        return self.decoder.features(self.encoder(x), consume=True)

    @property
    def head(self) -> nn.Conv3d:
        """The segmentation projection: `forward` is `head(features(x))`."""
        return cast("nn.Conv3d", self.decoder.seg_layers[-1])

    @staticmethod
    def state_dict_of(weights: Mapping[str, torch.Tensor], dims: int = 3) -> dict[str, torch.Tensor]:
        """An nnU-Net checkpoint's `network_weights` without its aliases (`all_modules`, `decoder.encoder`).

        `dims=2`: the 2D conv weights `[O, I, k, k]` as depth-1 3D weights `[O, I, 1, k, k]`.
        """
        out = {}
        for k, v in weights.items():
            key = k.removeprefix("_orig_mod.")
            if ".all_modules." in key or key.startswith("decoder.encoder."):
                continue
            out[key] = v.unsqueeze(2) if dims == _2D and v.dim() == 4 else v  # noqa: PLR2004
        return out


def gaussian(
    patch: Sequence[int], device: torch.device, dtype: torch.dtype = torch.float16, *, cuda_kernels: bool = False
) -> torch.Tensor:
    """nnU-Net's importance map: a delta filtered by a Gaussian (sigma = patch / 8, truncated at 4 sigma), max 10."""
    axes = []
    for n in patch:
        sigma, c = n / 8, n // 2
        radius = int(4 * sigma + 0.5)
        x = torch.arange(n, dtype=torch.float64, device="cpu") - c
        w = torch.exp(-0.5 * (torch.arange(-radius, radius + 1, dtype=torch.float64, device="cpu") / sigma) ** 2)
        w /= w.sum()
        axes.append(torch.where(x.abs() <= radius, w[(x + radius).clamp(0, 2 * radius).long()], 0.0))
    if cuda_kernels and device.type == "cuda" and dtype == torch.float16:
        from fastforks.kernels import vol_norm  # noqa: PLC0415 - kernels mode only

        return vol_norm.gaussian(axes, device)
    g = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    g = (g / (g.max() / 10)).to(dtype)  # cast and zero fix on the CPU: on the device each was a host sync
    zero = g == 0
    if zero.any():
        g[zero] = g[~zero].min()
    return to_device(g, device)


def nonzero_extent(nz: torch.Tensor) -> list[tuple[int, int] | None]:
    """Per axis of a mask, `(first, last + 1)` of its nonzero entries (`None`: none), with one host sync."""
    rows = []
    for d in range(nz.dim()):
        hit = nz.any(dim=tuple(a for a in range(nz.dim()) if a != d)).to(torch.uint8)
        # whether there is a nonzero entry, the first and the last one (argmax gives the first maximum)
        rows.append(torch.stack((hit.amax().long(), hit.argmax(), hit.numel() - hit.flip(0).argmax())))
    return [(i, j) if any_ else None for any_, i, j in torch.stack(rows).tolist()]


def _bbox(nz: torch.Tensor) -> tuple[slice, ...]:
    """nnU-Net's `crop_to_nonzero` box of a nonzero mask (all of the volume if it is empty)."""
    return tuple(slice(*e) if e else slice(0, n) for e, n in zip(nonzero_extent(nz), nz.shape, strict=True))


def zscore_stats(v: torch.Tensor) -> tuple[torch.Tensor, float]:
    """float64 mean (returned as float32 on `v`'s device) and `max(population std, 1e-8)` of `v`.

    CUDA: two passes on the device over 32 MiB slices; else on the CPU (MPS has no float64).
    """
    if not v.is_cuda:
        d = v.cpu().double()
        return d.mean().float().to(v.device), max(float(d.std(correction=0)), 1e-8)
    flat, n = v.reshape(-1), v.numel()
    parts = [flat[i : i + _STATS_ELEMENTS] for i in range(0, n, _STATS_ELEMENTS)]
    mean = torch.stack([p.sum(dtype=torch.float64) for p in parts]).sum() / n
    var = torch.stack([(p.double() - mean).square_().sum() for p in parts]).sum() / n
    return mean.float(), max(float(var.sqrt()), 1e-8)


def _normalise(
    x: torch.Tensor,
    norms: Sequence[Norm],
    mask: torch.Tensor | None,
    *,
    dtype: torch.dtype = torch.float32,
    cuda_kernels: bool = False,
) -> torch.Tensor:
    """nnU-Net's normalisation schemes per channel, in float32 (`mask`: the hole-filled nonzero mask)."""
    out = torch.empty_like(x, dtype=dtype)
    for c, n in enumerate(norms):
        v = x[c].float()
        if n.scheme == "CTNormalization":
            std = max(n.std, 1e-8)
            if cuda_kernels and v.is_cuda and not (math.isnan(n.lower) or math.isnan(n.upper)):
                from fastforks.kernels import vol_norm  # noqa: PLC0415 - CUDA preprocessing only

                vol_norm.normalize_ct_(out[c], v, (n.lower, n.upper), mean=n.mean, std=std)
                continue
            v = v.clamp(n.lower, n.upper).sub_(n.mean).div_(std)
        elif n.scheme == "ZScoreNormalization":
            if n.use_mask and mask is not None:
                mean, std = zscore_stats(v[mask])
                v = torch.where(mask, (v - mean) / std, v)
            else:
                mean, std = zscore_stats(v)
                v = (v - mean) / std
        elif n.scheme == "RescaleTo01Normalization":
            v = (v - v.min()) / torch.clamp(v.max() - v.min(), min=1e-8)
        elif n.scheme == "RGBTo0_1Normalization":
            v = v / 255
        out[c] = v
    return out


def _pad(x: torch.Tensor, patch: Sequence[int]) -> tuple[torch.Tensor, tuple[slice, ...]]:
    """nnU-Net's `pad_nd_image` (constant 0, the odd voxel above) and the slices back."""
    pads, keep = [], []
    for n, k in zip(x.shape[1:], patch, strict=True):
        diff = max(k - n, 0)
        lo = diff // 2
        pads.append((lo, diff - lo))
        keep.append(slice(lo, lo + n))
    if any(p != (0, 0) for p in pads):
        x = F.pad(x, [v for p in reversed(pads) for v in p])
    return x, tuple(keep)


def _labels_dtype(n: int) -> torch.dtype:
    return torch.uint8 if n <= 256 else torch.int16  # noqa: PLR2004


@dataclass
class Predictor:
    """nnU-Net v2's `predict_single_npy_array` for one configuration and a list of fold networks.

    Attributes:
        plan: The configuration.
        nets: The fold networks (their logits are averaged).
        step: Window step as a fraction of the patch (nnU-Net: 0.5; TotalSegmentator: 0.8 for its big tasks).
        mirror_axes: Test-time mirroring axes (0..2 of the 3D window; a 2D plan's axes + 1; empty: none).
        batch: Windows per network call.
        channels_last: Windows in `channels_last_3d` memory format.
        dtype: Cast the windows to this dtype (the networks'), or `None`.
        forward: Replaces `net(x)` (kernels runners); gets `(net, x)`.
        cuda_kernels: Use the fused accumulation and label-resampling kernels (FP16 networks on CUDA, `channels_last`).
    """

    plan: Plan
    nets: Sequence[nn.Module]
    step: float = 0.5
    mirror_axes: tuple[int, ...] = ()
    batch: int = 1
    channels_last: bool = False
    dtype: torch.dtype | None = None
    forward: Callable[[Callable[[torch.Tensor], torch.Tensor], torch.Tensor], torch.Tensor] | None = None
    cuda_kernels: bool = False
    _gauss: torch.Tensor = field(default_factory=lambda: torch.ones(()), init=False, repr=False)

    def _net(self, net: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
        return net(x) if self.forward is None else self.forward(net, x)

    def _windows(self, runs: Sequence[Callable[[torch.Tensor], torch.Tensor]], x: torch.Tensor) -> torch.Tensor:
        """The sum of `runs`, networks' scores or features `[B, channels, *patch]`, averaged over the mirrorings."""

        def once(x: torch.Tensor) -> torch.Tensor:
            y = self._net(runs[0], x)
            for run in runs[1:]:
                y += self._net(run, x)
            return y

        combos = [c for i in range(len(self.mirror_axes)) for c in itertools.combinations(self.mirror_axes, i + 1)]
        y = once(x)
        for axes in combos:
            dims = [a + 2 for a in axes]
            y += torch.flip(once(torch.flip(x, dims)), dims)
        if combos:
            y /= len(combos) + 1
        return y.contiguous(memory_format=torch.channels_last_3d) if self.cuda_kernels else y

    def target_spacing(self, spacing: Sequence[float]) -> tuple[float, ...]:
        """The plan's spacing in nnU-Net axis order (2D: the first axis keeps `spacing`'s)."""
        return tuple(s if t is None else t for s, t in zip(spacing, self.plan.spacing, strict=True))

    def preprocess(
        self, volume: torch.Tensor, spacing: Sequence[float]
    ) -> tuple[torch.Tensor, tuple[slice, ...], tuple[int, ...]]:
        """`(normalised, resampled data, crop box, cropped shape)` of a `[C, D, H, W]` volume in nnU-Net axis order."""
        p = self.plan
        x = volume.permute(0, *(t + 1 for t in p.transpose_forward))
        sp = [spacing[t] for t in p.transpose_forward]
        nz = (x != 0).any(0)
        box = _bbox(nz)
        x = x[(slice(None), *box)]
        mask = _resample.fill_holes(nz[box]) if any(n.use_mask for n in p.norms) else None
        shape = tuple(x.shape[1:])
        target = self.target_spacing(sp)
        new = _resample.new_shape(shape, sp, target)
        voxels = math.prod(new) * x.shape[0]
        if min(new) < 1 or voxels > MAX_RESAMPLED_VOXELS:
            msg = (
                f"resampling the {tuple(volume.shape[1:])} volume from {tuple(spacing)} mm to the model's "
                f"{tuple(self.target_spacing(sp))} mm gives {tuple(new)} voxels"
                f"{'' if min(new) < 1 else f' ({voxels * 4 / 2**30:.0f} GiB as float32)'}: is the spacing in mm "
                "and in (D, H, W) order? Crop the volume or pass a coarser grid if it is right"
            )
            raise InputError(msg)
        fn, kw = p.resample_data
        dtype = (self.dtype or torch.float32) if self.cuda_kernels else torch.float32
        same_grid = tuple(new) == shape or fn == "no_resampling_hack"
        x = _normalise(x, p.norms, mask, dtype=dtype if same_grid else torch.float32, cuda_kernels=self.cuda_kernels)
        x = _resample.resample(x, new, sp, target, fn, kw)
        return x.to(dtype), box, shape

    def __call__(self, volume: torch.Tensor, spacing: Sequence[float]) -> torch.Tensor:
        """Labels `[D, H, W]` (uint8, int16 above 256 labels) of `volume` `[C, D, H, W]` with `spacing` (mm)."""
        p = self.plan
        full = volume.shape[1:]
        x, box, cropped = self.preprocess(volume, spacing)
        resample = tuple(x.shape[1:]) != cropped
        x, keep = _pad(x, p.patch_size)
        sp = [spacing[t] for t in p.transpose_forward]
        current = self.target_spacing(sp)
        fn, kwargs = p.resample_logits
        if (
            resample
            and self._kernel_labels
            and p.dims != _2D
            and (
                fn == "resample_torch_fornnunet" or (fn == "resample_data_or_seg_to_shape" and kwargs.get("order") == 1)
            )
            and not kwargs.get("is_seg")
            and _resample.lowres_axis(current, sp, kwargs.get("force_separate_z")) is None
        ):
            seg = self._stream_resampled(x, keep, cropped)
        else:
            seg = self._segment(x, keep, cropped, current, sp, full=resample or p.dims == _2D)
        out = torch.zeros(tuple(full[t] for t in p.transpose_forward), dtype=_labels_dtype(p.n_labels), device=x.device)
        out[box] = seg.to(out.dtype)
        return out.permute(*p.transpose_backward)

    def _segment(  # noqa: PLR0913 - `__call__`'s geometry
        self,
        x: torch.Tensor,
        keep: Sequence[slice],
        shape: Sequence[int],
        current: Sequence[float],
        new: Sequence[float],
        *,
        full: bool,
    ) -> torch.Tensor:
        """Labels of the preprocessed, padded `x`, cut to `keep`; `full`: through the scores resampled to `shape`."""
        if not full:
            return self._accumulate(x)[tuple(keep)]
        _, maps, n = next(self._slabs(x, whole=True))
        maps, n = maps[(slice(None), *keep)], n[tuple(keep)]
        if self._head is None:
            maps.div_(n)
            n = None  # its memory is free for the resampling
        return self._decide_resampled(maps, n, shape, current, new)

    def decide(self, logits: torch.Tensor, c0: int = 0, seg: torch.Tensor | None = None) -> torch.Tensor:
        """Labels of logits `[heads, ...]` (argmax; regions: sigmoid > 0.5 in class order, later wins)."""
        regions = self.plan.regions
        if regions is None:
            return logits.argmax(0).to(_labels_dtype(self.plan.n_labels))
        if seg is None:
            seg = torch.zeros(logits.shape[1:], dtype=_labels_dtype(self.plan.n_labels), device=logits.device)
        for i in range(logits.shape[0]):
            seg[logits[i] > 0] = regions[c0 + i]
        return seg

    def _decide_resampled(  # noqa: PLR0913, PLR0917 - the resampling's geometry
        self,
        maps: torch.Tensor,
        n: torch.Tensor | None,
        shape: Sequence[int],
        current: Sequence[float],
        new: Sequence[float],
        chunk: int = 8,
    ) -> torch.Tensor:
        """Labels of the scores resampled (`resampling_fn_probabilities`) to `shape`, a few classes at a time.

        `maps`: the scores, or the sums `_head` takes and with them `n`, those of the windows' weights.
        """
        fn, kw = self.plan.resample_logits

        step = chunk * max(1, _HEAD_TILE_BYTES // (2 * chunk * math.prod(maps.shape[1:])))  # classes per `_project`
        projected = maps

        def part(c0: int) -> torch.Tensor:
            nonlocal projected
            if self._head is None or n is None:
                scores = maps[c0 : c0 + chunk].float()
            else:
                if c0 % step == 0:
                    del projected  # before the next one
                    projected = self._project(maps, slice(c0, c0 + step))
                bias = self._head[1][c0 : c0 + chunk]
                scores = projected[c0 % step :][:chunk].float().div_(n).add_(bias.view(-1, 1, 1, 1))
            return _resample.resample(scores, shape, current, new, fn, kw)

        if self.plan.regions is not None:
            seg = None
            for c0 in range(0, self.plan.n_outputs, chunk):
                seg = self.decide(part(c0), c0, seg)
            assert seg is not None  # noqa: S101 - at least one head
            return seg
        best, idx = part(0).max(0)
        labels = idx.to(_labels_dtype(self.plan.n_labels))
        del idx
        for c0 in range(chunk, self.plan.n_outputs, chunk):
            values, idx = part(c0).max(0)
            better = values > best
            torch.where(better, values, best, out=best)
            torch.where(better, idx.add_(c0).to(labels.dtype), labels, out=labels)
            del values, idx, better
        return labels

    def _stream_resampled(self, x: torch.Tensor, keep: Sequence[slice], shape: Sequence[int]) -> torch.Tensor:
        """Finalize each target slice once both of its contributing score planes are complete."""
        from fastforks.kernels import vol_norm  # noqa: PLC0415 - kernels mode only

        depth = shape[0]
        src_depth = keep[0].stop - keep[0].start
        # Compute the higher source index for every target slice with the kernel's FP32 fused multiply-add.
        scale = torch.tensor(src_depth / depth, dtype=torch.float32, device="cpu").item()
        z = torch.arange(depth, dtype=torch.float64, device="cpu")
        coords = ((z + 0.5) * scale - 0.5).float().clamp_min_(0)
        right = (coords.long() + 1).clamp_max_(src_depth - 1).tolist()
        out = torch.empty(tuple(shape), dtype=torch.uint8, device=x.device)
        previous = previous_norm = None
        bias = None if self._head is None else self._head[1]
        next_row = 0
        for padded_start, scores, norm in self._scores(x):
            start = max(padded_start, keep[0].start)
            end = min(padded_start + scores.shape[1], keep[0].stop)
            if end <= start:
                continue
            window = slice(start - padded_start, end - padded_start), keep[1], keep[2]
            current, weights = scores[(slice(None), *window)], norm[window]
            source_start, source_end = start - keep[0].start, end - keep[0].start
            available = bisect_right(right, source_end - 1, lo=next_row)
            if available != next_row:
                vol_norm.resize_labels_(
                    out[next_row:available],
                    current,
                    previous,
                    weights,
                    previous_norm,
                    bias=bias,
                    first_src_z=source_start,
                    first_out_z=next_row,
                    src_depth=src_depth,
                    dst_depth=depth,
                )
            next_row = available
            if next_row == depth:
                break
            # The next target slab may still interpolate from the last plane before the ring buffer reuses it.
            previous = current[:, -1].permute(1, 2, 0).clone(memory_format=torch.contiguous_format)
            previous_norm = weights[-1].clone(memory_format=torch.contiguous_format)
        if next_row != depth:
            msg = f"Volume resampling finished {next_row} of {depth} target slices"
            raise RuntimeError(msg)
        return out

    def _window_batch(self, x: torch.Tensor, starts: Sequence[tuple[int, int, int]]) -> torch.Tensor:
        """Stack windows and prepare the batch in the network's layout and dtype."""
        d, h, w = self.plan.patch_size
        if self.cuda_kernels:
            batch = torch.empty(
                (len(starts), x.shape[0], d, h, w),
                dtype=self.dtype or x.dtype,
                device=x.device,
                memory_format=torch.channels_last_3d,
            )
            for i, (a, b, c) in enumerate(starts):
                batch[i].copy_(x[:, a : a + d, b : b + h, c : c + w])
            return batch
        batch = torch.stack([x[:, a : a + d, b : b + h, c : c + w] for a, b, c in starts])
        return batch.to(
            dtype=self.dtype or x.dtype,
            memory_format=torch.channels_last_3d if self.channels_last else torch.preserve_format,
        )

    @property
    def _kernel_labels(self) -> bool:
        """Whether `vol_norm.resize_labels_` picks the classes: the argmax of at most 256 on CUDA."""
        return self.cuda_kernels and self.plan.regions is None and _labels_dtype(self.plan.n_labels) == torch.uint8

    @cached_property
    def _head(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Weight `[classes, channels]` and float32 bias of the layer still to run on the sums over the windows.

        The networks end in a linear layer, so it can as well run once per voxel on the summed decoder features of all
        folds, side by side in the channels (nnU-Net 2.9's feature ring). `None`: not fewer features than classes, the
        sums are the scores.
        """
        heads = [net.head for net in self.nets if isinstance(net, UNet)]
        if len(heads) < max(1, len(self.nets)) or sum(h.in_channels for h in heads) >= self.plan.n_outputs:
            return None
        bias = torch.stack([cast("torch.Tensor", h.bias).float() for h in heads]).sum(0)
        return torch.cat([h.weight.flatten(1) for h in heads], 1), bias

    def _project(self, maps: torch.Tensor, classes: slice = slice(None), n: torch.Tensor | None = None) -> torch.Tensor:
        """`_head`'s scores of the sums `maps` `[channels, depth, H, W]`, rounded once.

        Without the bias, or with the weights `n` the scores are still to be divided by: a feature with the bias as its
        weight. A matrix product: `conv3d` takes 3 to 8 times as long, with up to 290 MiB of workspace for a tile.
        """
        assert self._head is not None  # noqa: S101 - the callers' branch
        weight, maps = self._head[0][classes], maps.movedim(0, -1)
        if n is not None:
            weight = torch.cat([weight, self._head[1][classes, None].to(weight.dtype)], 1)
            maps = torch.cat([maps, n[..., None]], -1)
        return (maps.to(weight.dtype) @ weight.T).movedim(-1, 0)

    def _accumulate(self, x: torch.Tensor) -> torch.Tensor:
        """Labels `[D, H, W]` of the padded data.

        The rounding is nnU-Net's: float16 sums and weights, also on the CPU (a volume's corners have weights near
        float16's smallest). The scores are the sum over the folds: no label changes with their scale.
        """
        labels = torch.empty(x.shape[1:], dtype=_labels_dtype(self.plan.n_labels), device=x.device)
        bias = None if self._head is None else self._head[1]
        for start, scores, n in self._scores(x):
            depth = scores.shape[1]
            out = labels[start : start + depth]
            if self._kernel_labels:
                from fastforks.kernels import vol_norm  # noqa: PLC0415 - kernels mode only

                vol_norm.resize_labels_(
                    out,
                    scores,
                    None,
                    None if bias is None else n,
                    bias=bias,
                    first_src_z=0,
                    first_out_z=0,
                    src_depth=depth,
                    dst_depth=depth,
                )
            else:
                out.copy_(self.decide(scores))
        return labels

    def _scores(self, x: torch.Tensor) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
        """Yield the start, the scores of finished planes and the weights they are still to be divided by.

        `_kernel_labels`: without `_head`'s bias, which the kernel adds in float32.
        """
        if self._head is None:
            yield from self._slabs(x)
            return
        planes = math.ceil(_HEAD_TILE_BYTES / (2 * self.plan.n_outputs * math.prod(x.shape[2:])))
        for start, maps, n in self._slabs(x):
            for k in range(0, maps.shape[1], planes):
                tile = slice(k, k + planes)
                scores = self._project(maps[:, tile], n=None if self._kernel_labels else n[tile])
                yield start + k, scores, n[tile]

    def _slabs(self, x: torch.Tensor, *, whole: bool = False) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
        """Yield the start, the weighted sums over the windows and the sums of the weights of finished planes.

        The sums `[C, depth, H, W]` are a view of a ring of one window depth: used before the next slab. `whole`: one
        slab, the volume.
        """
        p = self.plan
        d, h, w = x.shape[1:]
        self._gauss = gaussian(p.patch_size, x.device, cuda_kernels=self.cuda_kernels)
        steps = sliding_steps((d, h, w), p.patch_size, self.step)
        rows = [[(a, b, c) for b in steps[1] for c in steps[2]] for a in steps[0]]
        depth = p.patch_size[0]
        if whole:
            rows, depth = [list(itertools.chain(*rows))], d
        channels = p.n_outputs if self._head is None else self._head[0].shape[1]
        # The windows' layout: adding them reads and writes adjacent channels together.
        layout = torch.channels_last_3d if self.channels_last else torch.contiguous_format
        size, dtype = (1, channels, depth, h, w), self._gauss.dtype
        acc = torch.empty(size, dtype=dtype, device=x.device, memory_format=layout).zero_()[0]
        n = torch.zeros((depth, h, w), dtype=dtype, device=x.device)
        for row, end in zip(rows, [*(r[0][0] for r in rows[1:]), d], strict=True):
            self._sweep(x, acc, n, row)
            start = row[0][0]
            for physical, local in depth_slices(start, end - start, depth):
                yield start + local.start, acc[:, physical], n[physical]
                if end < d:
                    acc[:, physical].zero_()
                    n[physical].zero_()

    def _sweep(
        self, x: torch.Tensor, acc: torch.Tensor, n: torch.Tensor, starts: Sequence[tuple[int, int, int]]
    ) -> None:
        """Add the weighted windows at `starts` of all folds to `acc` and the weights to `n`, both rings along depth."""
        k0, k1, k2 = self.plan.patch_size
        jobs = self._jobs(acc)
        for j in range(0, len(starts), self.batch):
            chunk = starts[j : j + self.batch]
            windows = self._window_batch(x, chunk)
            spans = [
                (i, physical, local, slice(b, b + k1), slice(c, c + k2))
                for i, (a, b, c) in enumerate(chunk)
                for physical, local in depth_slices(a, k0, acc.shape[1])
            ]
            for runs, add, out in jobs:
                y = self._windows(runs, windows)
                for i, physical, local, ys, xs in spans:
                    add(out[:, physical, ys, xs], y[i, :, local], self._gauss[local])
                del y  # before the next network call
            for _, physical, local, ys, xs in spans:
                n[physical, ys, xs] += self._gauss[local]

    def _jobs(
        self, acc: torch.Tensor
    ) -> list[tuple[Sequence[Callable[[torch.Tensor], torch.Tensor]], Callable[..., None], torch.Tensor]]:
        """What to run on the windows, what adds the sum of that to `acc` (`add(out, y, weights)`), and where to."""
        add = _add_weighted
        if self.cuda_kernels:
            from fastforks.kernels import vol_norm  # noqa: PLC0415 - kernels mode only

            add, net = vol_norm.accumulate_, self.nets[0]
            if (
                self._head is None
                and len(self.nets) == 1
                and isinstance(net, UNet)
                and vol_norm.head_supported(net.head)
            ):
                head = net.head  # adds its scores without a tensor of them
                return [([net.features], lambda out, y, weights: vol_norm.head_accumulate_(out, y, head, weights), acc)]
        if self._head is None:
            return [(self.nets, add, acc)]  # the folds' sum first: every addition to the large sums rounds
        size = acc.shape[0] // len(self.nets)
        nets = cast("Sequence[UNet]", self.nets)
        return [([net.features], add, acc[i * size : (i + 1) * size]) for i, net in enumerate(nets)]


def _add_weighted(out: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> None:
    """`out += y * weights`, the product (written over `y`) rounded to its dtype first."""
    out += y.mul_(weights)
