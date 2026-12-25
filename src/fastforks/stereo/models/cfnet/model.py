"""CFNet runners: weights -> network and the portable / kernels forward passes.

Inference follows our stereo-zoo fork (`zoo_fast.py`, branch cuda-kernels): the 1/16 and 1/32 cost-volume filters
(`FP32_MODULES`) stay float32 and the three fused cost volumes are built from float32 features (Mish features reach
~2e4: their products and the 3D conv sums overflow float16; the volumes are tiny); the two refinement stages run in row
strips with halos (same values, bounded memory at Middlebury-F); softmax and regression in float32.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.mlx_cast import float32_call, to_float32, to_run_dtype
from fastforks._core.patch import is_base, override
from fastforks._core.tracing import in_onnx_export
from fastforks.kernels import cfnet_volume, cudnn_hacc
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fuse_conv_bn
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.stereo._runner import Forward, Runner

from .net.cfnet import cfnet, hourglass, hourglassup
from .net.submodule import (
    BasicBlock,
    build_concat_volume,
    build_gwc_volume,
    disparity_regression,
    disparity_variance,
    disparity_variance_confidence,
)
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.stereo._runner import Context

    Features = dict[str, torch.Tensor]

    class _Hourglass(Protocol):
        """`hourglass` / `hourglassup` (vendored, untyped): the stages `_hourglass_forward` runs."""

        conv1: nn.Module
        conv2: nn.Module
        conv3: nn.Module
        conv4: nn.Module
        conv5: nn.Module
        conv6: nn.Module
        conv8: nn.Module
        conv9: nn.Module
        combine1: nn.Module
        combine2: nn.Module
        redir1: nn.Module
        redir2: nn.Module

    class _AddsInput(nn.Module):
        _adds_input: bool  # `_plus_input`


BATCHNORMS = (nn.BatchNorm2d, nn.BatchNorm3d)
FP32_MODULES = ("dres0_5", "dres1_5", "dres0_6", "dres1_6")
STRIP, HALO = 256, 64  # stage rows per strip / halo rows (> the 3D stack's receptive field; multiples of 8)
_CUDA_HALO = 32  # fixed: eager-CUDA strip halo (> the 30-row receptive field below, rounded up for stride alignment)
_CUDA_HALO_MAX_INPUT = (1024, 1536)


def _net(ctx: Context) -> cfnet:
    net = cfnet(ctx.params.max_disp, use_concat_volume=True)
    net.load_state_dict(ctx.state_dict(key="model"))
    return net.eval().to(ctx.device)


def fold_batchnorms(module: nn.Module) -> int:
    """Fold every BatchNorm that directly follows a convolution in an `nn.Sequential` into the convolution's weights.

    float16 needs it: the deep 2D features reach ~1e3 before their BatchNorm, whose running mean nearly cancels them;
    in float16 that subtraction loses the result (our kernels fold the same way). Plain PyTorch, exportable.
    Returns the number of folded layers.
    """
    n = 0
    for seq in module.modules():
        if not isinstance(seq, nn.Sequential):
            continue
        for i in range(len(seq) - 1):
            conv, bn = seq[i], seq[i + 1]
            if isinstance(conv, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose3d)) and isinstance(bn, BATCHNORMS):
                seq[i] = fuse_conv_bn(conv, bn)
                seq[i + 1] = nn.Identity()
                n += 1
    return n


def _volume(
    fl: dict[str, torch.Tensor], fr: dict[str, torch.Tensor], level: int, disps: int, groups: int
) -> torch.Tensor:
    """Upstream's group-wise correlation + concatenation volume of feature level `level`, from float32 features."""
    gl, gr, cl, cr = (to_float32(f[k]) for k in (f"gw{level}", f"concat_feature{level}") for f in (fl, fr))
    return torch.cat((build_gwc_volume(gl, gr, disps, groups), build_concat_volume(cl, cr, disps)), 1)


def _search_range(
    net: cfnet, pred: torch.Tensor, std: torch.Tensor, stage: str, size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream: `pred -/+ ((gamma + 1) * std + beta)`, x2 and bilinearly upsampled to the next stage."""
    g, b = to_float32(getattr(net, f"gamma_{stage}")) + 1, to_float32(getattr(net, f"beta_{stage}"))
    lo, hi = (pred - g * std - b) * 2, (pred + g * std + b) * 2
    return (
        F.interpolate(lo, size, mode="bilinear", align_corners=True),
        F.interpolate(hi, size, mode="bilinear", align_corners=True),
    )


class StageVolume(Protocol):
    """Builds a refinement stage's volume; `stage_volume` is upstream's."""

    def __call__(  # noqa: PLR0913 - the stage's inputs
        self, net: cfnet, feats: tuple[Features, Features], ds: torch.Tensor, *, level: int, a: int, groups: int
    ) -> torch.Tensor:
        """The volume of rows `[a, a + ds.shape[2])` (see `stage_volume`)."""
        ...


def _warp_features(right: torch.Tensor, index: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Gather right-view features with one integer index per pixel and disparity."""
    source = right.unsqueeze(2).expand(-1, -1, index.shape[2], -1, -1)
    return (mask * source.gather(-1, index.expand_as(source))).add_(0)


def _eager_cuda(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and not (torch.compiler.is_compiling() or torch.compiler.is_exporting() or in_onnx_export())


def _packed_stage_volume(  # noqa: PLR0913 - source features from two branches
    flg: torch.Tensor,
    frg: torch.Tensor,
    flc: torch.Tensor,
    frc: torch.Tensor,
    ds: torch.Tensor,
    *,
    groups: int,
) -> torch.Tensor:
    """Share the warp coordinates and write each result directly into the stage dtype."""
    batch, disparities, height, width = ds.shape
    channels = flc.shape[1]
    x = torch.arange(0.0, width, device=ds.device) - ds.float()
    index = x.clamp(0, width - 1).long().unsqueeze(1)
    mask = 1 - ((x < 0) | (x > width - 1)).float().unsqueeze(1)
    del x

    warped = _warp_features(frg, index, mask)
    correlations = warped.mul_(flg.unsqueeze(2)).unflatten(1, (groups, -1)).mean(dim=2)
    del warped
    out = flg.new_empty((batch, groups + 2 * channels + 1, disparities, height, width))
    out[:, :groups].copy_(correlations)
    del correlations
    out[:, groups : groups + channels].copy_(flc.unsqueeze(2))
    out[:, groups + channels : -1].copy_(_warp_features(frc, index, mask))
    out[:, -1:].copy_(ds.unsqueeze(1))
    return out


def stage_volume(  # noqa: PLR0913 - the stage's inputs
    net: cfnet, feats: tuple[Features, Features], ds: torch.Tensor, *, level: int, a: int, groups: int
) -> torch.Tensor:
    """Upstream's warped volume of feature level `level`, rows `[a, a + h)`, at disparity samples `ds`.

    `ds`: `[B, D, h, W]` float32. Channels: group-wise correlation (`groups`), concatenation, the samples; returns
    `[B, G + 2 Cc + 1, D, h, W]` in the features' dtype.
    """
    fl, fr = feats
    b = a + ds.shape[2]
    flc, frc = fl[f"concat_feature{level}"][:, :, a:b], fr[f"concat_feature{level}"][:, :, a:b]
    flg, frg = fl[f"gw{level}"][:, :, a:b], fr[f"gw{level}"][:, :, a:b]
    if _eager_cuda(flg):
        return _packed_stage_volume(flg, frg, flc, frc, ds, groups=groups)
    vc, _ = net.cost_volume_generator(flc, frc, ds, "concat")
    vg, ds = net.cost_volume_generator(flg, frg, ds, "gwc", groups)
    # the warp's float32 mask promotes the volumes (as upstream: the correlation runs in float32)
    return to_run_dtype(torch.cat((vg, vc, ds), dim=1), flg.dtype)


def _stage(  # noqa: PLR0913 - one refinement stage of upstream's forward
    net: cfnet,
    stage: str,
    feats: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]],
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    with_std: bool,
    volume: StageVolume,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Refinement stage `stage` (`s3` at 1/4, `s2` at 1/2): disparity samples -> warped volume -> 3D stack -> softmax.

    All ops are row-local (horizontal warps; the 3D convs see +-HALO rows), so the stage runs in row strips with
    halos; strip starts are multiples of 8, keeping the stride-2 grids of the hourglasses. Returns the disparity and
    its standard deviation (only with `with_std`, else empty), float32 `[B, 1, h, w]`.
    """
    level, scale, count, groups = {
        "s3": (3, 2, net.sample_count_s3, net.num_groups),
        "s2": (2, 1, net.sample_count_s2, net.num_groups // 2),
    }[stage]
    c0, c1, c2, c3, classif = (
        getattr(net, f"{n}_{stage}")
        for n in ("confidence0", "confidence1", "confidence2", "confidence3", "confidence_classif1")
    )
    lo, hi = net.generate_search_range(count + 1, lo, hi, scale=scale)
    rows = lo.shape[2]
    out = torch.empty_like(lo)
    std = torch.empty_like(lo) if with_std else lo.new_empty(0)
    # Each hourglass reaches 12 rows in either direction. The first four and last two convolutions make 30.
    # Round up for stride alignment. Keep the existing convolution shapes above the standard profile for parity.
    halo = HALO
    stride = 2 ** (level - 1)
    max_h, max_w = _CUDA_HALO_MAX_INPUT
    if _eager_cuda(lo) and rows * stride <= max_h and lo.shape[-1] * stride <= max_w:
        halo = _CUDA_HALO
    for r0 in range(0, rows, STRIP):
        r1 = min(rows, r0 + STRIP)
        a, b = max(0, r0 - halo), min(rows, r1 + halo)
        ds = to_float32(net.generate_disparity_samples(lo[:, :, a:b], hi[:, :, a:b], count))
        cost = c0(volume(net, feats, ds, level=level, a=a, groups=groups))
        cost = _plus_input(c1, cost)
        cost = classif(c3(c2(cost)))
        p = F.softmax(to_float32(cost.squeeze(1)), dim=1)
        pred = torch.sum(p * ds, dim=1, keepdim=True)
        out[:, :, r0:r1] = pred[:, :, r0 - a : r1 - a]
        if with_std:
            std[:, :, r0:r1] = disparity_variance_confidence(p, ds, pred).sqrt()[:, :, r0 - a : r1 - a]
    return out, std


def forward(
    net: cfnet,
    left: torch.Tensor,
    right: torch.Tensor,
    volume: StageVolume = stage_volume,
    coarse: Callable[[Features, Features, int, int, int], torch.Tensor] = _volume,
) -> torch.Tensor:
    """Upstream's test forward (`[pred1_s2]`), fused volumes in float32; disparity `[B, H, W]` float32.

    Inputs are cast to the feature network's dtype (channels-last on CUDA); `volume` builds the refinement stages'
    volumes.
    """
    p = next(net.feature_extraction.parameters())
    dt = p.dtype
    fmt = torch.channels_last if p.is_cuda else torch.contiguous_format
    left, right = (x.to(dt).contiguous(memory_format=fmt) for x in (left, right))
    fl, fr = net.feature_extraction(left), net.feature_extraction(right)
    md, g = net.maxdisp, net.num_groups
    c4 = net.dres0(to_run_dtype(coarse(fl, fr, 4, md // 8, g), dt))
    c4 = _plus_input(net.dres1, c4)
    c5 = float32_call(net.dres0_5, coarse(fl, fr, 5, md // 16, g))
    c5 = float32_call(net.dres1_5, c5) + c5
    c6 = float32_call(net.dres0_6, coarse(fl, fr, 6, md // 32, g))
    c6 = float32_call(net.dres1_6, c6) + c6
    cost = net.classif2(net.dres3(net.combine1(c4, to_run_dtype(c5, dt), to_run_dtype(c6, dt))))
    del c4, c5, c6
    prob = F.softmax(to_float32(cost.squeeze(1)), dim=1)
    pred = disparity_regression(prob, md // 8).unsqueeze(1)
    std = disparity_variance(prob, md // 8, pred).sqrt()
    del prob, cost
    h, w = left.shape[2:]
    lo, hi = _search_range(net, pred, std, "s3", (h // 4, w // 4))
    pred, std = _stage(net, "s3", (fl, fr), lo, hi, with_std=True, volume=volume)
    lo, hi = _search_range(net, pred, std, "s2", (h // 2, w // 2))
    pred, _ = _stage(net, "s2", (fl, fr), lo, hi, with_std=False, volume=volume)
    return F.interpolate(pred * 2, [h, w], mode="bilinear", align_corners=True)[:, 0]


class Portable(Runner):
    """Plain PyTorch, BatchNorms folded: float32 (CPU) or fp16 (1/16 and 1/32 volume filters float32), NHWC (CUDA)."""

    deterministic_cudnn = True

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        fold_batchnorms(self.net)
        self.net.to(ctx.torch_dtype)
        for name in FP32_MODULES:
            getattr(self.net, name).float()
        if ctx.device.type == "cuda":  # NHWC for the 2D feature network (the 3D cost-volume convs stay NCDHW)
            self.net.feature_extraction.to(memory_format=torch.channels_last)

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        return {"disparity": forward(self.net, left, right)}

    def module(self) -> torch.nn.Module:
        """The network; returns the disparity."""
        return Forward(self.net, forward)


def _plus_input(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`m(x) + x`; kernels (`_adds_input`): `m` adds its input in its last conv epilogue."""
    return m(x) if getattr(m, "_adds_input", False) else m(x) + x


def _adds_input_forward(m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    from fastforks.shared.cnn_kernels import conv_residual  # noqa: PLC0415 - kernels only

    return conv_residual(m, x, x)


def _hourglass_forward(hg: _Hourglass, x: torch.Tensor, *up_feats: torch.Tensor) -> torch.Tensor:
    """`hourglass` / `hourglassup` with both skip adds in the upsampling convs' BatchNorm epilogues, Mish in place."""
    from fastforks.shared.cnn_kernels import conv_residual  # noqa: PLC0415 - kernels only

    if up_feats:  # hourglassup: the 1/8 and 1/16 volumes join after each stride-2 conv
        low = hg.conv2(hg.combine1(torch.cat((hg.conv1(x), up_feats[0]), dim=1)))
        mid = hg.conv4(hg.combine2(torch.cat((hg.conv3(low), up_feats[1]), dim=1)))
        up5, up6 = hg.conv8, hg.conv9
    else:
        low = hg.conv2(hg.conv1(x))
        mid = hg.conv4(hg.conv3(low))
        up5, up6 = hg.conv5, hg.conv6
    up = F.mish(conv_residual(up5, mid, hg.redir2(low)), inplace=True)
    del low, mid
    return F.mish(conv_residual(up6, up, hg.redir1(x)), inplace=True)


def _cuda_coarse(fl: Features, fr: Features, level: int, disps: int, groups: int) -> torch.Tensor:
    feats = (fl[f"gw{level}"], fr[f"gw{level}"], fl[f"concat_feature{level}"], fr[f"concat_feature{level}"])
    if level == 4:  # noqa: PLR2004 - 1/8 resolution
        return cfnet_volume.volume(feats, groups, disps, torch.float16)
    # The two coarsest volume filters stay FP32 to preserve their dynamic range, and NCDHW.
    return cfnet_volume.volume(feats, groups, disps, torch.float32).contiguous()


def _cuda_stage(  # noqa: PLR0913 - matches StageVolume
    net: cfnet, feats: tuple[Features, Features], ds: torch.Tensor, *, level: int, a: int, groups: int
) -> torch.Tensor:
    del net
    rows = slice(a, a + ds.shape[2])
    left, right = feats
    gw, concat = f"gw{level}", f"concat_feature{level}"
    planes = (left[gw][:, :, rows], right[gw][:, :, rows], left[concat][:, :, rows], right[concat][:, :, rows])
    return cfnet_volume.volume(planes, groups, ds.shape[1], torch.float16, ds, align=8)  # Kernels: c0 takes 8k channels


class Kernels(Runner):
    """Our kernels: conv + BatchNorm in one kernel, fp16 (`FP32_MODULES`: fp32)."""

    deterministic_cudnn = True  # as Portable: the default transposed 3D convs fall back to a slow atomic fp32 engine
    Params = Params
    _GRAPH_PIXELS = 256 * 384  # fixed: cap the pool where replay pays off

    def __init__(self, ctx: Context) -> None:
        """Build the network and the kernel state."""
        super().__init__(ctx)
        from fastforks.shared.cnn_kernels import basic_block, prepare_generic, up_deconv  # noqa: PLC0415 - kernel libraries

        self.net = _net(ctx)
        keep = {name: getattr(self.net, name) for name in FP32_MODULES}
        for name in keep:
            setattr(self.net, name, nn.Identity())
        fe = self.net.feature_extraction
        for seq in (fe.upconv6, fe.upconv5, fe.upconv4, fe.upconv3):  # nearest 2x + 3x3 conv as one transposed conv
            up = cast("nn.Sequential", seq[1])
            seq[0], up[0] = nn.Identity(), up_deconv(cast("nn.Conv2d", up[0]))
        if not prepare_generic(self.net, ctx.device):
            msg = "kernels: no conv + BatchNorm run was fused (the module tree changed)"
            raise RuntimeError(msg)
        for c0 in (self.net.confidence0_s3, self.net.confidence0_s2):  # zero inputs for the padded stage volumes
            conv = next(m for m in c0.modules() if is_base(m, nn.Conv3d))
            w = conv.weight.data
            conv.weight.data = F.pad(w, (0, 0, 0, 0, 0, 0, 0, -w.shape[1] % 8)).contiguous(
                memory_format=torch.channels_last_3d
            )
        for m in self.net.modules():  # residual adds in the conv epilogues (one fp16 rounding instead of two)
            if isinstance(m, (hourglass, hourglassup)):
                override(m, _hourglass_forward)
            elif isinstance(m, BasicBlock):
                override(m, basic_block)
        for m in (self.net.dres1, self.net.confidence1_s3, self.net.confidence1_s2):
            override(m, _adds_input_forward)
            cast("_AddsInput", m)._adds_input = True  # noqa: SLF001
        for name, m in keep.items():
            setattr(self.net, name, m)
        self._graphs = SmallShapeGraphs(
            self._disparity,
            pixels=self._GRAPH_PIXELS,
            enabled=ctx.params.cuda_graphs,
            capture_after=cudnn_hacc.capture_after(),
            one_shape=True,
        )

    def _disparity(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return forward(self.net, left, right, _cuda_stage, _cuda_coarse)

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded pair."""
        return {"disparity": self._graphs(left, right)}

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        self._graphs.release()


class MetalKernels(Portable):
    """Apple MPS: the portable network with the refinement stages' warped volumes built by one Metal kernel."""

    module = Runner.module  # the Metal kernel is not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the network and the Metal stage volume."""
        super().__init__(ctx)
        from fastforks._core import mps  # noqa: PLC0415 - MPS only
        from fastforks.kernels import stereo_metal  # noqa: PLC0415 - needs the kernel library
        from fastforks.kernels.stereo_metal.modules import WarpVolume  # noqa: PLC0415

        self.volume = WarpVolume(stereo_metal.load(ctx.device))
        mps.adapt(self.net)

    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Disparity of a padded batch."""
        return {"disparity": forward(self.net, left, right, self.volume)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "kernels_mps": MetalKernels,
}
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, whole="disparity")}
