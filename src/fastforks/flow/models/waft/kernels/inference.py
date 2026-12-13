"""Kernels inference path for WAFT (flow; general: any input size, no per-size compilation / tuning).

Same recipe as WAFT-Stereo's: `prepare_kernels(net, device)`, then `forward_kernels(net, image1, image2, iters)`
(images `[B, 3, H, W]`, 0..255):
  - Depth Anything's DINOv2 as the fp16 `fastbb` ViT (flash kernel, fp16-accumulate GEMMs, `use_fast_vit`)
  - the refinement ViT's attention through the same `fastbb` flash kernel (q, k, v read as views of the packed
    qkv; SDPA's cuDNN kernel took 2.7 ms per block at 1080p); its linears as `dpt_fused` GEMMs with bias / GELU /
    residual in the epilogues
  - pure fp16 weights and NHWC activations; every conv through `cnn_kernels.conv_ep` (fp16-accumulate cuDNN graphs, or
    CUTLASS with the epilogue fused for >= 128 output channels)
  - the two DPT heads' bilinear resizes through `dpt_fused`'s NHWC kernel (bit-identical, 4x PyTorch's NHWC one)
  - the pre-activation `resconv` blocks as GELU + (conv + bias + GELU) + (conv + bias + residual)
  - flow state, warp coordinates, grid sampling and the softmax upsampling in fp32; only the last iteration is
    upsampled (the earlier ones are training outputs)
"""

from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import override
from fastforks._core.sampling import grid_sample
from fastforks.flow._runner import encoded_pairs
from fastforks.kernels import dpt_fused
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, CL, conv_ep, fold_bn
from fastforks.shared.depth_anything_v2 import fused_bilinear, use_fast_vit, use_fused_bilinear
from fastforks.shared.depth_anything_v2.net.util.blocks import ResidualConvUnit
from fastforks.shared.timm_blocks import BasicBlock
from fastforks.shared.timm_blocks.flash import use_flash_attention

from ..net.utils import Padder, coords_grid
from ..net.waft_a1 import resconv

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from ..net import ViTWarpV8

PAD_MULTIPLE = 112  # fixed: the combined patch-size constraint of the two ViTs


def graph_pixels(image: torch.Tensor, _other: torch.Tensor) -> int:
    """Padded work of one pair batch, including Padder's extra margin on each axis."""
    padder = Padder(image.shape, factor=PAD_MULTIPLE)
    left, right, top, bottom = padder._pad
    b, _, h, w = image.shape
    return b * (h + top + bottom) * (w + left + right)


def _resconv_forward(self: nn.Module, x: torch.Tensor, *, consume_input: bool = False) -> torch.Tensor:
    """GELU -> conv -> GELU -> conv, + skip (conv or identity)."""
    _, c0, _, c1 = self.conv
    skip = x if isinstance(self.skip_conv, nn.Identity) else conv_ep(self.skip_conv, x)
    activated = torch.ops.aten.gelu_(x) if consume_input else F.gelu(x)
    y = conv_ep(c0, activated, act=ACT["gelu"])
    return conv_ep(c1, y, r=skip.contiguous(memory_format=CL))


def _stem_resconv_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The feature encoder owns its concatenated depth and RGB input; the skip projection reads it first."""
    return _resconv_forward(self, x, consume_input=True)


def _rcu_forward(self: ResidualConvUnit, x: torch.Tensor) -> torch.Tensor:
    """The DPT fusion blocks' ReLU -> conv -> ReLU -> conv, + x; the inner ReLU and the residual in the epilogues."""
    y = conv_ep(self.conv1, F.relu(x), act=ACT["relu"])
    return conv_ep(self.conv2, y, r=x.contiguous(memory_format=CL))


def _basic_block_forward(self: BasicBlock, x: torch.Tensor) -> torch.Tensor:
    """conv + BN + ReLU, conv + BN + shortcut + ReLU; the BatchNorms folded into the convs, the rest in the epilogues."""
    shortcut = x if self.downsample is None else self.downsample(x)
    y = conv_ep(self.conv1, x, act=ACT["relu"])
    return conv_ep(self.conv2, y, act=ACT["relu"], r=shortcut.contiguous(memory_format=CL))


def _features(net: ViTWarpV8, x: list[torch.Tensor]) -> torch.Tensor:
    """`net.fnet(x.pop())[0]`; the input freed after the stem, the coarse levels after use, the up-convolutions add
    their skip in the epilogue."""
    f = net.fnet
    out_1 = f.ds1(x.pop())
    out_1 = f.conv1(out_1)
    out_2 = f.conv2(out_1)
    out_3 = f.conv3(out_2)
    out_3 = f.proj_3(conv_ep(f.up_4, f.conv4(out_3), r=out_3))
    out_2 = f.proj_2(conv_ep(f.up_3, out_3, r=out_2))
    del out_3
    return f.proj_1(conv_ep(f.up_2, out_2, r=out_1))


def prepare_kernels(net: ViTWarpV8, device: torch.device) -> None:
    """Switch `net` (fp32, eval, on `device`) to the kernels path in place.

    Raises:
        KernelUnavailableError: A kernel library is unusable on `device`.
    """
    net.eval()
    fused = dpt_fused.load(device)
    use_fast_vit(net.da_feature.depth_anything.pretrained, fused=fused)
    use_fused_bilinear(net, fused)  # both DPT heads' channels-last resizes (PyTorch's NHWC bilinear is 4x slower)
    for m in net.modules():
        if isinstance(m, resconv):
            override(m, _stem_resconv_forward if m is net.fnet.ds1 else _resconv_forward)
        elif isinstance(m, ResidualConvUnit) and not m.bn and m.groups == 1 and isinstance(m.activation, nn.ReLU):
            override(m, _rcu_forward)
        elif isinstance(m, BasicBlock):
            fold_bn(m.conv1, m.bn1)
            fold_bn(m.conv2, m.bn2)
            override(m, _basic_block_forward)
    use_flash_attention(net.refine_net, fused=fused)  # its blocks' GEMMs on dpt_fused, epilogues fused
    # The inputs written part by part get zero channels (and the convs reading them zero weights) up to a multiple of
    # 8: 16-byte pixels, so the writes are vectorized copies (the warp's 3 C + 2 channel input at 1080p: 194 channels,
    # 3.6 ms of copies per iteration) and cuDNN does not pad the stem's C + 3 channel input (3.2 ms per conv at 1080p).
    for conv in (net.warp_linear, net.fnet.ds1.conv[1], net.fnet.ds1.skip_conv):
        if pad := -conv.in_channels % 8:
            conv.weight = nn.Parameter(F.pad(conv.weight.data, (0, 0, 0, 0, 0, pad)), requires_grad=False)
            conv.in_channels += pad
    # The Depth Anything features get the stem's 3 + pad input channels as zero outputs: the stem input is written
    # into them (no concatenated copy held next to the features; 1080p peak -43 MiB).
    out_conv = net.da_feature.depth_anything.depth_head.scratch.output_conv1
    extra = net.fnet.ds1.skip_conv.in_channels - out_conv.out_channels
    out_conv.weight = nn.Parameter(F.pad(out_conv.weight.data, (0, 0, 0, 0, 0, 0, 0, extra)), requires_grad=False)
    out_conv.bias = nn.Parameter(F.pad(out_conv.bias.data, (0, extra)), requires_grad=False)
    out_conv.out_channels += extra
    cnn_kernels.prepare_generic(net, device)
    cnn_kernels.fuse_narrow(net, 48)  # 64 / 96-channel convs: the bias in the CUTLASS epilogue (1080p -1.5 %)


def _upsample(net: ViTWarpV8, flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Convex 2x upsampling of the flow (the info channels are not needed at inference)."""
    n, _, h, w = flow.shape
    mask = torch.softmax(mask.float().view(n, 1, 9, 2, 2, h, w), dim=2)
    up = F.unfold(2 * flow, [3, 3], padding=1).view(n, 2, 9, 1, 1, h, w)
    up = torch.sum(mask * up, dim=2).permute(0, 1, 4, 2, 5, 3)
    return up.reshape(n, 2, 2 * h, 2 * w)


def _warp(features: torch.Tensor, coords: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Normalize the temporary grid in place, using WAFT's original float32 arithmetic."""
    h, w = features.shape[-2:]
    grid = (coords + flow).permute(0, 2, 3, 1).mul_(2)
    x, y = grid.unbind(dim=-1)
    x.div_(w - 1)
    y.div_(h - 1)
    return grid_sample(features, grid.sub_(1), align_corners=True)


@torch.no_grad()
def forward_kernels(net: ViTWarpV8, image1: torch.Tensor, image2: torch.Tensor, iters: int) -> torch.Tensor:
    """Flow `[B, 2, H, W]` of a pair in 0..255; the same math as `ViTWarpV8.forward` (last iteration)."""
    padder = Padder(image1.shape, factor=PAD_MULTIPLE)
    return _decode(net, *_encode(net, image1, image2, padder), padder, iters)


def adjacent(net: ViTWarpV8, iters: int, frames: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
    """Reuse the DINO and CNN image maps. Compute joint recurrent states from scratch."""
    remaining = iter(frames)
    first = next(remaining)
    padder = Padder(first.shape, factor=PAD_MULTIPLE)

    def encode(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _encode(net, a, b, padder)

    # The two maps share their allocation. Save only the second across the next DINO pass.
    inputs = chain((first,), remaining)
    del first
    for left, right in encoded_pairs(inputs, encode, torch.clone):
        yield _decode(net, left, right, padder, iters)[0]
        del left, right


def _encode(
    net: ViTWarpV8, image1: torch.Tensor, image2: torch.Tensor, padder: Padder
) -> tuple[torch.Tensor, torch.Tensor]:
    image1, image2 = net.normalize_image(image1), net.normalize_image(image2)
    image1, image2 = padder.pad(image1), padder.pad(image2)
    n, _, h, w = image1.shape
    device = image1.device
    both = torch.cat([image1, image2], dim=0).half().contiguous(memory_format=CL)
    del image1, image2
    # The features, then `prepare_kernels`' zero channels: the stem input once the image is written into them.
    feature_inputs = net.da_feature(both)["out"]
    c = net.da_feature.depth_anything.depth_head.scratch.output_conv2[0].in_channels
    fused = dpt_fused.load(device)
    da_2x = fused_bilinear(fused, feature_inputs, (h // 2, w // 2), align_corners=True)[:, :c].contiguous(
        memory_format=CL
    )
    feature_inputs[:, c : c + 3] = both
    del both
    inputs = [feature_inputs]
    del feature_inputs
    features = _features(net, inputs)
    fmap1, fmap2 = net.fmap_conv(torch.cat([features, da_2x], dim=1).contiguous(memory_format=CL)).split(n)
    del features, da_2x
    return fmap1, fmap2


def _decode(net: ViTWarpV8, fmap1: torch.Tensor, fmap2: torch.Tensor, padder: Padder, iters: int) -> torch.Tensor:
    n, _, hh, ww = fmap1.shape
    h, w = 2 * hh, 2 * ww
    device = fmap1.device
    hidden = net.hidden_conv(torch.cat([fmap1, fmap2], dim=1).contiguous(memory_format=CL))
    fmap2_f32 = fmap2.float()
    flow = torch.zeros(n, 2, h // 2, w // 2, device=device)
    coords0 = coords_grid(n, h // 2, w // 2, device=device).contiguous(memory_format=CL)
    # The two 1 x 1 convs' channels-last inputs are written part by part (upstream: two cats, each copied again to
    # channels last). warp_in keeps fmap1 across iterations; refine_in is rebuilt each time so it is not held during
    # refine_net (kept, the peak grew 135 MiB at 1080p; as is, 31 MiB).
    c = fmap1.shape[1]
    shape = (n, net.warp_linear.in_channels, h // 2, w // 2)
    warp_in = torch.empty(shape, dtype=fmap1.dtype, device=fmap1.device, memory_format=CL)
    warp_in[:, :c] = fmap1
    del fmap1, fmap2
    warp_in[:, 3 * c + 2 :] = 0  # `prepare_kernels`' zero-weight channels
    for _ in range(iters):
        warp_in[:, c : 2 * c] = _warp(fmap2_f32, coords0, flow)
        warp_in[:, 2 * c : 3 * c] = hidden
        warp_in[:, 3 * c : 3 * c + 2] = flow
        out = net.refine_net(net.warp_linear(warp_in))["out"]
        refine_in = torch.empty(
            (n, out.shape[1] + c, *out.shape[2:]), dtype=out.dtype, device=out.device, memory_format=CL
        )
        refine_in[:, : out.shape[1]] = out
        refine_in[:, out.shape[1] :] = hidden
        del out
        hidden = net.refine_transform(refine_in)
        del refine_in
        flow = flow + net.flow_head(hidden)[:, :2].float()
    del warp_in, fmap2_f32, coords0
    mask = 0.25 * net.upsample_weight(hidden).float()
    return padder.unpad(_upsample(net, flow, mask))
