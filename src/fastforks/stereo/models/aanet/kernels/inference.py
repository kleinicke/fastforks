"""Kernels inference path for AANet / AANet+ (general: any input size, no per-size compilation / tuning).

Port of our AANet fork's `cuda-kernels` branch (`zoo_fast.py` + `zoo_fastgen/wrap.py` @ f774b57): the generic fp16
path of the CNN stereo zoo (`fastforks.shared.cnn_kernels.prepare_generic`: conv -> BatchNorm -> activation runs as one
conv with an fp32 affine epilogue, fp16-accumulate cuDNN convs, CUTLASS fused convs for >= 128 output channels) plus
the AANet specifics:

- the grouped offset convolution of every deformable convolution (groups = deformable groups) is one dense conv with
  block-diagonal weights: twice the MACs, but tensor-core friendly (the grouped fp16 conv at full resolution hit a
  slow cuDNN layout-transform path)
- every deformable convolution is one `deform_conv` kernel: bilinear sampling (float32) + sigmoid mask + conv in one
  pass, no column buffer
- the aggregation's bottlenecks run every BatchNorm, ReLU and the residual add in a conv epilogue (the deformable
  conv's BatchNorm + ReLU in the `deform_conv` kernel)
- the probability volume / disparity regression runs in float32, and so does the refinement's image warp (an fp16
  sampling grid cannot address pixels beyond x = 1024); upstream's fork fed fp16 there
- `leaky_blocks` (the card lists `hitnet_conv`): the StereoDRNet refinement's full-resolution dilated residual blocks
  run each conv + BatchNorm + LeakyReLU(0.2) (+ the residual add) as one `hitnet_conv` launch, the BatchNorm folded
  into fp16 weights and bias, instead of a conv and up to three element-wise passes
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.patch import is_base, override
from fastforks.kernels import deform_conv as deform_kernels
from fastforks.kernels import hitnet_conv
from fastforks.kernels.hitnet_conv import FusedConv
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import CL

from ..net.aanet import AANet
from ..net.aggregation import AdaptiveAggregationModule
from ..net.deform import DeformBottleneck, DeformConv2d, DeformSimpleBottleneck, SimpleBottleneck
from ..net.estimation import DisparityEstimation
from ..net.feature import BasicBlock, BasicConv, FeaturePyramidNetwork
from ..net.refinement import HourglassRefinement, StereoDRNetRefinement
from ..net.resnet import Bottleneck
from ..net.warp import normalize_coords


def _dense(conv: nn.Conv2d) -> nn.Conv2d:
    """A grouped conv as the same conv with block-diagonal dense weights (zeros elsewhere)."""
    g = conv.groups
    w = conv.weight.data
    o, i = w.shape[0] // g, w.shape[1]
    geometry: dict[str, Any] = {
        "kernel_size": conv.kernel_size,
        "stride": conv.stride,
        "padding": conv.padding,
        "dilation": conv.dilation,
    }
    dense = nn.Conv2d(i * g, w.shape[0], bias=conv.bias is not None, **geometry).to(w.device, w.dtype)
    dense.weight.data.zero_()
    for k in range(g):
        dense.weight.data[k * o : (k + 1) * o, k * i : (k + 1) * i] = w[k * o : (k + 1) * o]
    if conv.bias is not None and dense.bias is not None:
        dense.bias.data.copy_(conv.bias.data)
    return dense


def _pad_out8(conv: nn.Conv2d) -> nn.Conv2d:
    """`conv` with zero output channels up to a multiple of 8 (groups 1).

    The deformable kernel reads the offsets and masks it needs at the output's pixel stride, so the zero channels are
    never read. cuDNN runs 54-channel offset convs on a slow indexed kernel (Orin 497 x 741, 32 -> 54: 2.96 ms; -> 56:
    1.63 ms).
    """
    k = -(-conv.out_channels // 8) * 8
    if k == conv.out_channels or conv.groups != 1:
        return conv
    w = conv.weight.data
    geometry: dict[str, Any] = {
        "kernel_size": conv.kernel_size,
        "stride": conv.stride,
        "padding": conv.padding,
        "dilation": conv.dilation,
    }
    padded = nn.Conv2d(conv.in_channels, k, bias=conv.bias is not None, **geometry).to(w.device, w.dtype)
    padded.weight.data.zero_()
    padded.weight.data[: conv.out_channels] = w
    if conv.bias is not None and padded.bias is not None:
        padded.bias.data.zero_()
        padded.bias.data[: conv.out_channels] = conv.bias.data
    return padded


def _pair(v: int | tuple[int, int]) -> tuple[int, int]:
    return (v, v) if isinstance(v, int) else (int(v[0]), int(v[1]))


def _prepare_deform(m: cnn_kernels.Patched) -> None:
    """Pack the weights of `m` for the `deform_conv` kernel (call while the model is fp32).

    Raises:
        BackendUnavailableError: The kernel does not support the layer's channels / groups.
    """
    dc = m.deform_conv
    c = dc.weight.shape[1]
    reason = "groups > 1" if dc.groups != 1 else deform_kernels.fit_reason(c, m.deformable_groups)
    if reason:
        msg = f"AANet kernels: deformable conv {tuple(dc.weight.shape)}: {reason}"
        raise BackendUnavailableError(msg)
    m._w = deform_kernels.pack_weight(dc.weight)
    m._s, m._t, m._act = None, None, deform_kernels.ACT_NONE
    if getattr(dc, "bias", None) is not None:
        m._t = dc.bias.float().contiguous()
    m._mscale = (2.0 if m.double_mask else 1.0) if m.modulation else None
    override(m, _deform_forward)


def _deform_forward(self: cnn_kernels.Patched, x: torch.Tensor) -> torch.Tensor:
    """Offset conv, then sampling + mask + conv (+ the fused epilogue) as one kernel."""
    x = x.contiguous(memory_format=CL)
    om = self.offset_conv(x).contiguous(memory_format=CL)
    dc = self.deform_conv
    return deform_kernels.deform_conv(
        x, om, self._w, dc.weight.shape[0], _pair(dc.kernel_size), _pair(dc.stride), _pair(dc.padding),
        _pair(dc.dilation), self.deformable_groups, self._mscale, self._s, self._t, self._act,
    )  # fmt: skip


def _prepare_bottleneck(m: cnn_kernels.Patched) -> None:
    """Fold the BatchNorms of a (deformable) bottleneck into conv epilogues (call while the model is fp32).

    Also the feature ResNet's bottlenecks (Orin 994x1482: their BatchNorm, ReLU and residual passes took ~60 ms).
    """
    m._a1 = cnn_kernels.bn_affine(m.bn1, m.conv1)
    m._a3 = cnn_kernels.bn_affine(m.bn3, m.conv3)
    if isinstance(m, (DeformSimpleBottleneck, DeformBottleneck)):  # bn2 + ReLU in the deform_conv epilogue
        m._a2 = None
        m.conv2._s, m.conv2._t = cnn_kernels.bn_affine(m.bn2, m.conv2.deform_conv)
        m.conv2._act = deform_kernels.ACT_RELU
    else:
        m._a2 = cnn_kernels.bn_affine(m.bn2, m.conv2)
    override(m, _bottleneck_forward)


def _bottleneck_forward(self: cnn_kernels.Patched, x: torch.Tensor) -> torch.Tensor:
    """Upstream's forward with every BatchNorm, ReLU and the residual add in a conv epilogue (fp32)."""
    relu = cnn_kernels.ACT["relu"]
    out = cnn_kernels.conv_ep(self.conv1, x, *self._a1, relu)
    out = self.conv2(out) if self._a2 is None else cnn_kernels.conv_ep(self.conv2, out, *self._a2, relu)
    identity = x if self.downsample is None else self.downsample(x)
    return cnn_kernels.conv_ep(self.conv3, out, *self._a3, relu, r=identity)


def _prepare_leaky_block(m: cnn_kernels.Patched, lib: hitnet_conv.HitnetConv) -> None:
    """Fold the BatchNorms of a LeakyReLU(0.2) residual block into two `hitnet_conv` convs (call while fp32)."""
    cnn_kernels.fold_bn(m.conv1, m.bn1)
    cnn_kernels.fold_bn(m.conv2, m.bn2)
    m._c1, m._c2 = FusedConv(m.conv1, lib), FusedConv(m.conv2, lib)
    override(m, _leaky_block_forward)


def _leaky_block_forward(self: cnn_kernels.Patched, x: torch.Tensor) -> torch.Tensor:
    """`lrelu(bn2(conv2(lrelu(bn1(conv1(x))))) + x)` in two launches."""
    return self._c2(self._c1(x), res=x)


def _leaky_block_ok(m: nn.Module) -> bool:
    """A stride-1 `BasicBlock` with LeakyReLU(0.2), no downsample and 8 | channels: what `hitnet_conv` takes."""
    return (
        isinstance(m, BasicBlock)
        and m.downsample is None
        and isinstance(m.relu, nn.LeakyReLU)
        and m.relu.negative_slope == 0.2
        and m.conv1.stride == (1, 1)
        and m.conv1.in_channels % 8 == 0
        and m.conv1.out_channels % 8 == 0
    )


def _estimation_forward(self: DisparityEstimation, cost_volume: torch.Tensor) -> torch.Tensor:
    """Upstream's soft-argmin in float32 (fp16 would quantize disparities to 0.06-0.125 px at 64-192 px)."""
    cost = cost_volume.float()
    prob = F.softmax(cost if self.match_similarity else -cost, dim=1)
    candidates = torch.arange(prob.size(1), device=prob.device, dtype=prob.dtype).view(1, -1, 1, 1)
    return torch.sum(prob * candidates, 1)


def _disp_warp(img: torch.Tensor, disp: torch.Tensor) -> torch.Tensor:
    """`net.warp.disp_warp(img, disp)[0]` (the warped image, float32 inside) with the pixel grid made on the device.

    The same numbers: upstream's `meshgrid` builds the grid with a CPU `arange`, a host-to-device copy that a CUDA
    graph cannot capture; the unused validity mask is left out.
    """
    dtype, img, disp = img.dtype, img.float(), disp.float()
    b, _, h, w = img.shape
    x_range = torch.arange(w, device=img.device, dtype=img.dtype).view(1, 1, w).expand(1, h, w)
    y_range = torch.arange(h, device=img.device, dtype=img.dtype).view(1, h, 1).expand(1, h, w)
    grid = torch.cat((x_range, y_range), dim=0).unsqueeze(0).expand(b, 2, h, w)  # [B, 2, H, W] in image scale
    offset = torch.cat((-disp, torch.zeros_like(disp)), dim=1)
    sample_grid = normalize_coords(grid + offset)  # [B, H, W, 2] in [-1, 1]
    warped = F.grid_sample(img, sample_grid, mode="bilinear", padding_mode="border", align_corners=False)
    return warped.to(dtype)


def _refine(
    self: StereoDRNetRefinement | HourglassRefinement, low_disp: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared head of both refinements: upsampled disparity and the (error, left) / disparity feature input in fp16.

    `left` / `right` are the float32 images; returns the float32 disparity `[B, 1, H, W]` and the first features.
    """
    disp = low_disp.unsqueeze(1)
    scale = left.size(-1) / disp.size(-1)
    if scale != 1.0:
        disp = F.interpolate(disp, size=left.size()[-2:], mode="bilinear", align_corners=False) * scale
    warped = _disp_warp(right, disp)
    concat = torch.cat((warped - left, left), dim=1).half().contiguous(memory_format=CL)
    feat = torch.cat((self.conv1(concat), self.conv2(disp.half().contiguous(memory_format=CL))), dim=1)
    return disp, feat


def _drnet_forward(
    self: StereoDRNetRefinement, low_disp: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    disp, feat = _refine(self, low_disp, left, right)
    residual = self.final_conv(self.dilated_blocks(feat))
    return F.relu(disp + residual.float()).squeeze(1)


def _hourglass_forward(
    self: HourglassRefinement, low_disp: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    disp, x = _refine(self, low_disp, left, right)
    x = self.conv_start(x)
    rem0 = x
    x = self.conv1a(x)
    rem1 = x
    x = self.conv2a(x)
    rem2 = x
    x = self.conv3a(x)
    rem3 = x
    x = self.conv4a(x)
    rem4 = x
    x = self.deconv4a(x, rem3)
    rem3 = x
    x = self.deconv3a(x, rem2)
    rem2 = x
    x = self.deconv2a(x, rem1)
    rem1 = x
    x = self.deconv1a(x, rem0)
    rem0 = x
    x = self.conv1b(x, rem1)
    rem1 = x
    x = self.conv2b(x, rem2)
    rem2 = x
    x = self.conv3b(x, rem3)
    rem3 = x
    x = self.conv4b(x, rem4)
    x = self.deconv4b(x, rem3)
    x = self.deconv3b(x, rem2)
    x = self.deconv2b(x, rem1)
    x = self.deconv1b(x, rem0)
    return F.relu(disp + self.final_conv(x).float()).squeeze(1)


def _aggregation_forward(self: AdaptiveAggregationModule, x: list[torch.Tensor]) -> list[torch.Tensor]:
    """Upstream's forward; each output scale's bilinear upsamples, sums and LeakyReLU as one `upsum_act` pass.

    Upstream adds the exchanges one fp16 pass at a time (with an fp16 resize each, then a LeakyReLU pass): five
    full-size passes at the finest scale. The fused pass sums in float32 in the same order and rounds once.
    """
    for i, branch in enumerate(self.branches):
        x[i] = branch(x[i])
    if self.num_scales == 1:
        return x
    out = []
    for fuse in self.fuse_layers:
        base = fuse[0](x[0])
        terms = [fuse[j](x[j]) for j in range(1, len(self.branches))]
        if deform_kernels.upsum_fits(base, terms):
            out.append(deform_kernels.upsum_act(base, terms, deform_kernels.ACT_LEAKY, self.relu.negative_slope))
            continue
        for t in terms:  # upstream's passes (a shape or layout the kernel does not take)
            if t.shape[2:] != base.shape[2:]:
                t = F.interpolate(t, size=base.shape[2:], mode="bilinear", align_corners=False)
            base = base + t
        out.append(self.relu(base))
    return out


def _fpn_forward(self: FeaturePyramidNetwork, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
    """Upstream's forward; the top-down nearest x2 upsample + add as one broadcast add into the finer lateral.

    Each fine pixel `(2y + a, 2x + b)` takes the coarse value at `(y, x)`: the same sums as upstream's resize then
    add, without the full-size resized copy (channels-last nearest resize: Orin 994x1482, 17 ms of 438).
    """
    laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs, strict=True)]
    for i in range(len(laterals) - 1, 0, -1):
        fine, coarse = laterals[i - 1], laterals[i]
        n, c, h, w = coarse.shape
        if fine.shape[2:] == (2 * h, 2 * w):
            fine.unflatten(3, (w, 2)).unflatten(2, (h, 2)).add_(coarse[:, :, :, None, :, None])
        else:
            fine += F.interpolate(coarse, scale_factor=2, mode="nearest")
    return [conv(x) for conv, x in zip(self.fpn_convs, laterals, strict=True)]


def prepare_kernels(net: AANet, device: torch.device, *, leaky_blocks: bool = False) -> None:
    """Turn a float32 eval `net` on `device` into the kernels network (`leaky_blocks`: see the module docstring).

    Raises:
        KernelUnavailableError: A kernel library has no usable binary (no silent fallback).
        BackendUnavailableError: A deformable convolution does not fit the `deform_conv` kernel.
    """
    deform_kernels.load(device)
    if leaky_blocks:
        lib = hitnet_conv.load(device)
        for m in net.modules():
            if isinstance(m, StereoDRNetRefinement):
                for b in m.dilated_blocks:
                    if _leaky_block_ok(b):
                        _prepare_leaky_block(b, lib)
    for m in net.modules():
        if isinstance(m, DeformConv2d):
            if m.offset_conv.groups > 1:
                m.offset_conv = _dense(m.offset_conv)
            m.offset_conv = _pad_out8(m.offset_conv)
            _prepare_deform(m)
    for m in net.modules():
        if isinstance(m, (SimpleBottleneck, DeformSimpleBottleneck, Bottleneck, DeformBottleneck)) and is_base(
            m.relu, nn.ReLU
        ):
            _prepare_bottleneck(m)
        elif isinstance(m, DisparityEstimation):
            override(m, _estimation_forward)
        elif isinstance(m, FeaturePyramidNetwork):
            override(m, _fpn_forward)
        elif isinstance(m, StereoDRNetRefinement):
            override(m, _drnet_forward)
        elif isinstance(m, HourglassRefinement):
            override(m, _hourglass_forward)
        elif isinstance(m, AdaptiveAggregationModule) and is_base(m.relu, nn.LeakyReLU):
            override(m, _aggregation_forward)
        elif isinstance(m, BasicConv) and m.use_bn and isinstance(m.conv, (nn.Conv2d, nn.ConvTranspose2d)):
            # the hourglass refinement's conv -> BN -> functional ReLU: one conv with the affine + ReLU epilogue
            # (else the BN folds into the conv but the ReLU is a pass of its own; Orin 994x1482: 6 full-resolution
            # 32-channel passes, 13 ms)
            fused = cnn_kernels.FusedConvBN(
                m.conv, m.bn, cnn_kernels.ACT["relu"] if m.relu else cnn_kernels.ACT["none"]
            )
            m.fused = fused
            m.forward = fused.forward  # ty: ignore[invalid-assignment]  # per-instance override
    cnn_kernels.prepare_generic(net, device)


def forward_kernels(net: AANet, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Disparity `[B, H, W]` float32 of a padded, normalized pair."""
    lh, rh = (x.half().contiguous(memory_format=CL) for x in (left, right))
    cost = net.cost_volume_construction(net.feature_extraction(lh), net.feature_extraction(rh))
    pyramid = net.disparity_computation(net.aggregation(cost))
    pyramid += net.disparity_refinement(left, right, pyramid[-1])
    disp = pyramid[-1]
    if disp.shape[-1] < left.shape[-1]:
        disp = F.interpolate(disp[:, None], left.shape[-2:], mode="bilinear")[:, 0] * (left.shape[-1] / disp.shape[-1])
    return disp
