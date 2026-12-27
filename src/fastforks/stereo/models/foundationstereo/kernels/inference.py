"""Kernels inference path for FoundationStereo (general: any input size, no per-size compile / autotune).

Port of our FoundationStereo fork's `cuda-kernels` branch (core/inference_cuda.py @ 683f110) in its only validated
configuration (fp16, hacc, kernels, fused GRU and 3-D convs); batch 1.

prepare_kernels(model, device), then forward_kernels(model, left, right, iters) (images [1, 3, H, W], 0..255, padded to /32):
  - pure fp16 weights / activations (no autocast re-casts each iteration); disparity state and the softmax /
    regression / final upsampling stay fp32; BatchNorm folded into the (fp32) conv weights before the fp16 cast
  - channels_last(_3d) everywhere; the cost volumes are (B, C, H, W, D) (3-D convs on the (h, w, d) axes)
  - cost volume built, filtered (corr_stem, hourglass full-resolution tail, classifier) in H-strips with halos:
    exact (zero padding only at true borders), peak memory ~ one full-resolution 28-ch volume
  - geometry volume = hourglass output itself (NDHWC, fp16), level 1 pooled on the fly; all-pairs correlation fp16;
    lookup = one kernel (`fs` geo_lookup), no host sync (upstream asserts torch.unique(...) per lookup)
  - conv + bias + activation (+ residual) in one kernel (`cudnn_hacc`), 2-D and full-resolution 3-D; the GRU loop
    without concatenations (`shared.foundation_update`)
  - memory (12 MP fits in 16 GB): full volumes allocated channels-last directly, the corr_stem volume freed before the
    hourglass mid section, buffers released between phases, geometry lookup + convc1 in row bands
"""

import math
from collections.abc import Iterator, Sequence
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fastforks._core.kernels import linear
from fastforks._core.patch import base_type, override
from fastforks._optimize import conv_ops
from fastforks._optimize.conv_ops import lin
from fastforks.kernels import cudnn_hacc, dpt_fused, fs, stereo_ops
from fastforks.kernels.cudnn_hacc import conv_half_acc
from fastforks.shared.bn_fold import fold_conv_bn
from fastforks.shared.depth_anything_v2 import use_fast_vit
from fastforks.shared.foundation_update import GeoLookup, UpdateBlock, UpdateLoop
from fastforks.shared.row_strips import row_strips

from ..net.core import extractor, submodule
from ..net.core.extractor import get_resize_keep_aspect_ratio
from ..net.inference import normalize_image

STRIP_MB = 192.0  # H-strip size of the full-resolution volume work (MB per 28-ch fp16 strip)
_DT = torch.float16


# ------------------------------------------------------------------------------------------------ preparation
def _fold(conv: nn.Module, bn: nn.Module) -> None:
    """BN(conv(x)) -> conv'(x), in fp32 (one fp16 rounding of the folded weight later)."""
    conv.weight.data, b = fold_conv_bn(
        conv.weight.data, None if conv.bias is None else conv.bias.data, bn.weight.detach(), bn.bias.detach(),
        bn.running_mean, bn.running_var, bn.eps, transposed=isinstance(conv, (nn.ConvTranspose2d, nn.ConvTranspose3d)),
        groups=conv.groups,
    )  # fmt: skip
    conv.bias = nn.Parameter(b)


_BN = (nn.BatchNorm2d, nn.BatchNorm3d)
_CONV = (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)


def fold_batchnorms(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, nn.Sequential):
            ch = list(mod._modules.items())
            for (k0, a), (k1, b) in zip(ch, ch[1:]):
                if isinstance(a, _CONV) and isinstance(b, _BN):
                    _fold(a, b)
                    mod._modules[k1] = nn.Identity()
        for cname, bname in (
            ("conv", "bn"),
            ("conv1", "bn1"),
            ("conv2", "bn2"),
            ("conv1", "norm1"),
            ("conv2", "norm2"),
        ):
            c, b = getattr(mod, cname, None), getattr(mod, bname, None)
            if isinstance(c, _CONV) and isinstance(b, _BN):
                _fold(c, b)
                setattr(mod, bname, nn.Identity())
    # ResidualBlock(norm_fn='batch').norm3 lives in .downsample (already folded via the Sequential rule)
    for mod in model.modules():
        if isinstance(mod, extractor.ResidualBlock) and isinstance(getattr(mod, "norm3", None), _BN):
            mod.norm3 = nn.Identity()


def _instance_norm_nhwc(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    # == F.instance_norm (affine=False, no running stats), statistics in fp32, keeps the memory layout
    dims = tuple(range(2, x.dim()))
    var, mean = torch.var_mean(x.float(), dim=dims, keepdim=True, unbiased=False)
    return ((x.float() - mean) * torch.rsqrt(var + self.eps)).to(x.dtype)


def prepare_kernels(model: nn.Module, device: torch.device) -> None:
    """Load the kernel libraries for `device` and patch `model` (on `device`, eval, fp32) for `forward_kernels`."""
    fs.load(device)  # raises if a library is unusable: no silent fallback
    stereo_ops.load(device)
    model.eval()
    fold_batchnorms(model)
    for m in model.modules():
        if isinstance(m, (nn.InstanceNorm2d, nn.InstanceNorm3d)) and not m.affine:
            override(m, _instance_norm_nhwc)
    dino = model.feature.dino
    # fp16 DINOv2 with `dpt_fused` GEMMs and the flash kernel; no cached position tables (as upstream on the fp16 model: no persistent allocations made during the first call)
    use_fast_vit(dino.depth_anything.pretrained, cache_pos=False, fused=dpt_fused.load(device))
    update_block = UpdateBlock(model.update_block, device)
    model.half()
    for m in model.modules():
        if isinstance(m, _CONV) and m.weight.dim() in (4, 5):
            m.weight.data = m.weight.data.contiguous(
                memory_format=torch.channels_last if m.weight.dim() == 4 else torch.channels_last_3d
            )
    # convs for `cudnn_hacc`: the 2-D ones and the 3-D ones that the fused conv takes
    for m in model.modules():
        if (
            base_type(m) in (nn.Conv2d, nn.Conv3d)
            and m.groups == 1
            and all(d == 1 for d in m.dilation)
            and (
                m.weight.dim() == 4
                or cudnn_hacc.fits_fused(m.weight.shape, m.dilation, m.padding, m.stride)
                or cudnn_hacc.pads_to_fused(m.weight.shape, m.padding, more=True)
            )
            and m.padding_mode == "zeros"
            and not isinstance(m.padding, str)
        ):
            cast("Any", m)._hacc = True
    update_block.prepare()
    cast("Any", model)._packed = update_block  # not on the block: it would keep itself alive
    _to_hwd(model)
    up = model.cost_agg.conv1_up.conv  # its output channels zero-padded to 32 (C3 input)
    pad = C3.CP - up.weight.shape[1]
    up.weight.data, up.bias.data = F.pad(up.weight.data, (0, 0) * 3 + (0, pad)), F.pad(up.bias.data, (0, pad))
    patch_kernels(model)
    cudnn_hacc.route_convs(dino.depth_anything.depth_head.modules())
    skip = {id(x) for x in dino.modules()}
    for m in model.modules():  # remaining plain convs
        if base_type(m) in _CONV and id(m) not in skip:
            if isinstance(m, nn.Conv2d) and cudnn_hacc.fuse_depthwise(m):
                override(m, cudnn_hacc.module_depthwise)
                continue
            if isinstance(m, (nn.ConvTranspose2d, nn.ConvTranspose3d)):
                cudnn_hacc.fuse_deconv(m)
            override(m, _conv_ep_forward)


# ------------------------------------------------------------------------------------------------ fused epilogues
RELU, LEAKY = 1, 8  # activation codes of `conv_ops` (LeakyReLU 0.01)


def _canon(x: torch.Tensor) -> torch.Tensor:
    """Batch-1 channels-last tensors may carry a degenerate batch stride (e.g. 28 from a view): cuDNN then falls back to a
    generic kernel (8x slower 3D convs). Re-stride (no copy) to the canonical channels-last strides."""
    if x.shape[0] == 1 and x.dim() >= 4 and x.is_contiguous(memory_format=_mf(x)) and x.stride(0) != x.numel():
        st = list(x.stride())
        st[0] = x.numel()
        x = x.as_strided(x.shape, st)
    return x


def _conv_ep_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return conv_ep(self, x)


def conv_ep(
    m: nn.Module, x: torch.Tensor, act: int = 0, r: torch.Tensor | None = None, *, after: bool = False
) -> torch.Tensor:
    """act(conv(x) + b (+ r)) of a conv module; `after`: relu(act(conv(x) + b) + r)."""
    x = _canon(x)
    if hasattr(m, "_deconv"):
        return m._deconv(x, m.bias, r, act, after=after)
    if getattr(m, "_hacc", False):
        return conv_half_acc(x, m.weight, m.bias, m.padding, m.stride, m.dilation, res=r, act=act, after=after)
    if (
        isinstance(m, nn.Conv3d)
        and m.kernel_size[:2] == (1, 1)
        and m.stride == (1, 1, 1)
        and m.groups == 1
        and m.kernel_size[2] > 1
    ):
        # (1,1,k) along the innermost (D) axis as a 2D (1,k) conv on the (B, C, H*W, D) view: 9.6 vs 42 ms at Midd-H
        B, C, H, W, D = x.shape
        x = x.contiguous(memory_format=torch.channels_last_3d)
        w2 = getattr(m, "_w2d", None)
        if w2 is None:
            w2 = m._w2d = (
                m.weight.detach()
                .view(m.out_channels, C, 1, m.kernel_size[2])
                .contiguous(memory_format=torch.channels_last)
            )
        y = F.conv2d(x.view(B, C, H * W, D), w2, None, 1, (0, m.padding[2])).view(B, m.out_channels, H, W, D)
    else:
        f = F.conv2d if x.dim() == 4 else F.conv3d
        y = f(x, m.weight, None, m.stride, m.padding, m.dilation, m.groups)
    y = y.contiguous(memory_format=_mf(y))
    if m.bias is not None or act or r is not None:
        y = conv_ops.epilogue(y, m.bias, r, act, after=after, out=y)
    return y


def _basic_conv_fwd(
    self: nn.Module, x: torch.Tensor
) -> torch.Tensor:  # BasicConv with folded BN: conv -> LeakyReLU(0.01)
    if isinstance(self.bn, nn.Identity):
        return conv_ep(self.conv, x, LEAKY if self.relu else 0)
    y = conv_ep(self.conv, x)  # InstanceNorm variant
    var, mean = torch.var_mean(y.float(), dim=tuple(range(2, y.dim())), keepdim=True, unbiased=False)
    rstd = torch.rsqrt(var + self.bn.eps)
    act, scale, shift = LEAKY if self.relu else 0, rstd.view(-1), (-mean * rstd).view(-1)
    return conv_ops.epilogue(y, act=act, scale=scale.contiguous(), shift=shift.contiguous(), out=y)


def _reduced_fwd(self: nn.Module, x: torch.Tensor) -> torch.Tensor:  # Conv3dNormActReduced with folded BN
    return conv_ep(self.conv2[0], conv_ep(self.conv1[0], x, RELU), RELU)


def _resblock3d_fwd(
    self: nn.Module, x: torch.Tensor
) -> torch.Tensor:  # ResnetBasicBlock(3D) with folded BN, no downsample
    return conv_ep(self.conv2, conv_ep(self.conv1, x, RELU), RELU, r=x)


def _resblock_fwd(
    self: nn.Module, x: torch.Tensor
) -> torch.Tensor:  # extractor.ResidualBlock with folded BN: relu(x' + relu(bn2(conv2(relu(bn1(conv1 x))))))
    y = conv_ep(self.conv1, x, RELU)
    if self.downsample is not None:
        x = conv_ep(self.downsample[0], x)
    return conv_ep(self.conv2, y, RELU, x, after=True)


def _feature_att_fwd(
    self: nn.Module, cv: torch.Tensor, feat: torch.Tensor
) -> torch.Tensor:  # in place on the (fresh) cost-volume activation
    return cv.mul_(torch.sigmoid(self.feat_att(feat)).unsqueeze(-1))


def _to_hwd(model: nn.Module) -> None:
    """3D convs for (B, C, H, W, D) volumes: kernel / stride / padding axes (d, h, w) -> (h, w, d)."""
    rot = lambda t: (t[1], t[2], t[0]) if isinstance(t, tuple) and len(t) == 3 else t
    for m in model.modules():
        if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
            m.weight.data = m.weight.data.permute(0, 1, 3, 4, 2).contiguous(memory_format=torch.channels_last_3d)
            for a in ("kernel_size", "stride", "padding", "dilation", "output_padding"):
                if hasattr(m, a):
                    setattr(m, a, rot(getattr(m, a)))


def patch_kernels(model: nn.Module) -> None:
    for m in model.cost_agg.modules():
        if isinstance(m, submodule.FeatureAtt):
            override(m, _feature_att_fwd)
    for m in model.modules():
        if isinstance(m, submodule.BasicConv):
            override(m, _basic_conv_fwd)
        elif (
            isinstance(m, extractor.ResidualBlock)
            and isinstance(m.norm1, nn.Identity)
            and isinstance(m.norm2, nn.Identity)
            and (m.downsample is None or (len(m.downsample) == 2 and isinstance(m.downsample[1], nn.Identity)))
        ):
            override(m, _resblock_fwd)
        elif isinstance(m, submodule.Conv3dNormActReduced) and isinstance(m.conv1[1], nn.Identity):
            override(m, _reduced_fwd)
        elif (
            isinstance(m, (submodule.ResnetBasicBlock3D, submodule.ResnetBasicBlock))
            and m.downsample is None
            and isinstance(getattr(m, "bn1", None), nn.Identity)
            and isinstance(getattr(m, "bn2", None), nn.Identity)
        ):
            override(m, _resblock3d_fwd)


# ------------------------------------------------------------------------------------------------ helpers
def _mf(x: torch.Tensor) -> torch.Tensor:
    return torch.channels_last if x.dim() == 4 else torch.channels_last_3d


class _Ctx:
    """Layout helpers: the cost volumes are (B, C, H, W, D)."""

    dt = _DT

    @staticmethod
    def vshape(B: int, C: int, D: int, H: int, W: int) -> tuple[int, int, int, int, int]:
        return (B, C, H, W, D)

    @staticmethod
    def dims(
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:  # -> B, C, D, H, W
        B, C, H, W, D = v.shape
        return B, C, D, H, W

    @staticmethod
    def rows(v: torch.Tensor, a: int, b: torch.Tensor) -> torch.Tensor:  # H-slice of a volume
        return v[:, :, a:b]

    @staticmethod
    def act(x: torch.Tensor) -> torch.Tensor:  # input activation layout/dtype
        x = x.to(_DT)
        return x.contiguous(memory_format=_mf(x))


def _strips(H: int, rows: tuple[int, int] | None) -> Iterator[tuple[int, int]]:
    h0 = 0
    while h0 < H:
        yield h0, min(H, h0 + rows)
        h0 += rows


def _rows_for(B: int, D: int, W: int, C: int = 28) -> int:
    return max(8, int(STRIP_MB * 2**20 // (B * C * D * W * 2)))


# ------------------------------------------------------------------------------------------------ features
def feature_fast(ft: nn.Module, x: torch.Tensor, ctx: Sequence[Any]) -> tuple[list[torch.Tensor], torch.Tensor]:
    """== Feature.forward for a batch of images (fp32 normalized input)."""
    B, C, H, W = x.shape
    divider = math.lcm(ft.patch_size, 16)
    Hr, Wr = get_resize_keep_aspect_ratio(H, W, divider=divider, max_H=1344, max_W=1344)
    xin = F.interpolate(x, size=(Hr, Wr), mode="bicubic", align_corners=False)
    vit = dino_fast(ft.dino, xin.to(ctx.dt), (H // 4, W // 4))
    x = ctx.act(x)
    x = ft.stem(x)
    x4 = ft.stages[0](x)
    x8 = ft.stages[1](x4)
    x16 = ft.stages[2](x8)
    x32 = ft.stages[3](x16)
    x16 = ft.deconv32_16(x32, x16)
    x8 = ft.deconv16_8(x16, x8)
    x4 = ft.deconv8_4(x8, x4)
    x4 = torch.cat([x4, ctx.act(vit)], dim=1)
    x4 = ft.conv4(x4)
    return [x4, x8, x16, x32], vit


def dino_fast(da: torch.Tensor, x: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """== DepthAnythingFeature.forward(x)['out'] resized to out_hw (bilinear, align_corners=True), batch 1, without the
    unused depth branch (output_conv2 + disparity normalization at ViT input resolution) and without materializing the
    ViT-resolution 128-ch map: both bilinear resizes in one kernel (bilerp2_nhwc, fp16 intermediate rounding kept)."""
    pre, head = da.depth_anything.pretrained, da.depth_anything.depth_head
    h, w = x.shape[-2:]
    feats = pre.get_intermediate_layers(x, da.intermediate_layer_idx[da.encoder], return_class_token=True)
    ps = pre.patch_size
    ph_, pw_ = h // ps, w // ps
    out = []
    for i, f in enumerate(feats):
        if head.use_clstoken:
            t, cls = f[0], f[1]
            t = head.readout_projects[i](torch.cat((t, cls.unsqueeze(1).expand_as(t)), -1))
        else:
            t = f[0]
        t = t.permute(0, 2, 1).reshape((t.shape[0], t.shape[-1], ph_, pw_))
        out.append(head.resize_layers[i](head.projects[i](t)))
    sc = head.scratch
    l1, l2, l3, l4 = sc.layer1_rn(out[0]), sc.layer2_rn(out[1]), sc.layer3_rn(out[2]), sc.layer4_rn(out[3])
    del out
    p4 = sc.refinenet4(l4, size=l3.shape[2:])
    p3 = sc.refinenet3(p4, l3, size=l2.shape[2:])
    p2 = sc.refinenet2(p3, l2, size=l1.shape[2:])
    p1 = sc.refinenet1(p2, l1)
    y = sc.output_conv1(p1).contiguous(memory_format=torch.channels_last)
    B, C, Hs, Ws = y.shape
    Hd, Wd = out_hw
    o = torch.empty((B, C, Hd, Wd), device=y.device, dtype=y.dtype, memory_format=torch.channels_last)
    k = fs.load(y.device)
    k.launch("bilerp2_nhwc", *linear(Hd * Wd * C // 8), y, Hs, Ws, ph_ * ps, pw_ * ps, o, Hd, Wd, C)
    return o


def cnet_fast(cn: nn.Module, x: torch.Tensor, vit: torch.Tensor) -> tuple[list, list, list]:
    """== ContextNetDino.forward; the full-resolution stem (conv1 7x7 s1 + layer1, 64 ch) and layer2 (s2) run in
    H-strips (halo 16 input rows): never materializes a full-resolution 64-ch activation."""

    def stem(t: torch.Tensor) -> torch.Tensor:
        return cn.layer2(cn.layer1(cn.relu1(cn.norm1(cn.conv1(t)))))

    rows = 2 * max(16, int(STRIP_MB * 2**20 // (x.shape[3] * 64 * 2 * 2 * 2)))
    x = cn.layer3(row_strips(stem, [x], rows, 16, 2))
    x = cn.conv2(torch.cat([x, vit], dim=1))
    outputs04 = [f(x) for f in cn.outputs04]
    y = cn.layer4(x)
    outputs08 = [f(y) for f in cn.outputs08]
    z = cn.layer5(y)
    outputs16 = [f(z) for f in cn.outputs16]
    return (outputs04, outputs08, outputs16)


# ------------------------------------------------------------------------------------------------ cost volume
def _build_volume_strip(
    model: nn.Module,
    fl: torch.Tensor,
    fr: torch.Tensor,
    l12: torch.Tensor,
    r12: torch.Tensor,
    a: int,
    b: int,
    D: int,
    ctx: Sequence[Any],
) -> torch.Tensor:
    """gwc (8) + concat (12+12) volume for rows [a, b): (B, 32, D, b-a, W), == build_gwc_volume / build_concat_volume.
    gwc: per row and group all-pairs products by one fp32 GEMM against the W-flipped right features; disparity d of
    pixel w is then element (w, W-1-w+d) = a strided (diagonal) view; entries with w < d are zero (as upstream)."""
    G = model.cv_group
    B, C, _, W = fl.shape
    vol = torch.empty(
        ctx.vshape(B, 32, D, b - a, W), device=fl.device, dtype=ctx.dt, memory_format=torch.channels_last_3d
    )
    if not (B == 1 and G == 8):
        raise RuntimeError(f"FoundationStereo kernels: volume needs batch 1 and 8 groups, got B={B} G={G}")
    l12c = l12.contiguous(memory_format=torch.channels_last)
    r12c = r12.contiguous(memory_format=torch.channels_last)
    k = fs.load(fl.device)
    sub = 16
    for r0 in range(a, b, sub):
        r1 = min(b, r0 + sub)
        h = r1 - r0
        f1 = F.normalize(fl[:, :, r0:r1].float().reshape(B, G, C // G, h, W), dim=2)
        f2 = F.normalize(fr[:, :, r0:r1].float().reshape(B, G, C // G, h, W), dim=2)
        f1 = f1.permute(0, 1, 3, 4, 2).reshape(B * G * h, W, C // G)
        f2 = f2.flip(-1).permute(0, 1, 3, 2, 4).reshape(B * G * h, C // G, W)
        M = torch.bmm(f1, f2)  # (BGh, W, W) [w1, W-1-w2]
        # one kernel writes all 32 channels of these rows (gwc gather + the two projections)
        k.launch(
            "build_vol_hwd",
            *linear(h * W * D),
            M,
            G,
            h,
            W,
            D,
            l12c[:, :, r0:r1],
            r12c[:, :, r0:r1],
            vol[:, :, r0 - a : r1 - a],
        )
        del M
    return vol


class C3:
    """A Conv3d (hwd layout, folded BN, stride 1) on NDHWC buffers with 32 zero-padded channels: the fused conv, weights and
    bias zero-padded to 32 in / out channels; padded output channels stay exactly 0."""

    CP = 32

    def __init__(self, m: nn.Module) -> None:
        w = m.weight.detach()
        K, C = w.shape[:2]
        if m.groups != 1 or tuple(m.stride) != (1, 1, 1) or max(K, C) > self.CP:
            raise RuntimeError(f"C3: needs groups 1, stride 1, <= {self.CP} channels, got {m}")
        self.w = w.new_zeros((self.CP, self.CP, *w.shape[2:])).contiguous(memory_format=torch.channels_last_3d)
        self.w[:K, :C] = w
        self.b = w.new_zeros(self.CP)
        if m.bias is not None:
            self.b[:K] = m.bias.detach()
        self.pad = tuple(m.padding)

    def __call__(
        self, x: torch.Tensor, out: torch.Tensor, act: int = 0, res: torch.Tensor | None = None
    ) -> torch.Tensor:
        return conv_ops.conv_fused(x, self.w, self.b, res, self.pad, (1, 1, 1), act, out=out)


def _cat_1x1(bc: nn.Module, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """BasicConv(1x1x1 Conv3d, folded BN, LeakyReLU) of torch.cat((a, b), 1) as two GEMMs on the channels-last
    (P, C) views (no concatenated copy), bias + activation in one epilogue pass."""
    m = bc.conv
    B, Ca, H, W, D = a.shape
    if not hasattr(m, "_wa"):
        w = m.weight.detach().view(m.out_channels, -1)
        m._wa, m._wb = w[:, :Ca].contiguous(), w[:, Ca:].contiguous()
    a2 = a.contiguous(memory_format=torch.channels_last_3d).permute(0, 2, 3, 4, 1).reshape(-1, Ca)
    b2 = b.contiguous(memory_format=torch.channels_last_3d).permute(0, 2, 3, 4, 1).reshape(-1, b.shape[1])
    y = lin(b2, m._wb, res=lin(a2, m._wa))
    y = y.view(B, H, W, D, -1).permute(0, 4, 1, 2, 3)
    return conv_ops.epilogue(y, m.bias, act=LEAKY if bc.relu else 0, out=y)


def _stem_c3(model: nn.Module) -> torch.Tensor:
    cs = model.corr_stem
    if not hasattr(model, "_stem_c3"):
        model._stem_c3 = [C3(cs[0]), C3(cs[1].conv), C3(cs[2].conv1), C3(cs[2].conv2), C3(cs[3].conv1), C3(cs[3].conv2)]
    return model._stem_c3


def corr_stem_c3(model: nn.Module, v: torch.Tensor) -> torch.Tensor:
    """corr_stem on a 32-ch volume strip: 1x1 conv, BasicConv (LeakyReLU), 2 x ResnetBasicBlock3D; 3 rotating buffers."""
    c0, c1, r1a, r1b, r2a, r2b = _stem_c3(model)
    bufs = [torch.empty_like(v, memory_format=torch.channels_last_3d) for _ in range(2)]
    a = c0(v, bufs[0])
    b = c1(a, v, LEAKY)  # v is free now
    t = r1a(b, bufs[0], RELU)
    a = r1b(t, bufs[1], RELU, res=b)
    t = r2a(a, b, RELU)
    return r2b(t, bufs[0], RELU, res=a)


def corr_stem_strips(model: nn.Module, fl: torch.Tensor, fr: torch.Tensor, D: int, ctx: Sequence[Any]) -> torch.Tensor:
    """comb = corr_feature_att(corr_stem(volume), fl), strip by strip (corr_stem receptive radius 5 rows)."""
    l12 = model.proj_cmb(fl)
    r12 = model.proj_cmb(fr)
    att = torch.sigmoid(model.corr_feature_att.feat_att(fl)).unsqueeze(-1)
    B, _, H, W = fl.shape
    out = torch.empty(
        ctx.vshape(B, 28, D, H, W),
        device=fl.device,
        dtype=ctx.dt,  # (no full-volume .contiguous copy)
        memory_format=torch.channels_last_3d,
    )
    halo = 5
    for h0, h1 in _strips(H, _rows_for(B, D, W)):
        a, b = max(0, h0 - halo), min(H, h1 + halo)
        v = _build_volume_strip(model, fl, fr, l12, r12, a, b, D, ctx)
        v = corr_stem_c3(model, v)[:, :28]
        ctx.rows(out, h0, h1)[...] = ctx.rows(v, h0 - a, h1 - a) * ctx.rows(att, h0, h1)
        del v
    return out


def hourglass_fast(
    hg: nn.Module, xs: list[torch.Tensor], features: list[torch.Tensor], model: nn.Module, ctx: Sequence[Any]
) -> torch.Tensor:
    """== hourglass.forward; xs = [x] (consumed: freed after its last use). Full-resolution tail in strips."""
    x = xs.pop()
    # first stride-2 conv over the full-resolution volume in H-strips: `cudnn_hacc` copies its 28-ch input into a
    # channel-padded (32) buffer, i.e. a full-volume transient (+2.5 GB at Midd-F) if run in one call
    B, C, D, H, W = ctx.dims(x)
    # Leave space for the skip volumes while the strip convolutions run.
    rows = max(8, _rows_for(B, D, W) * 2 // 3)
    c1 = row_strips(hg.conv1[0], [x], rows // 2 * 2, 2, 2)
    # conv_patch is the last use of the full-resolution input volume: run it now so that the volume is freed before the
    # H/8..H/32 section (-1 full volume at that phase's peak; independent computations, same results)
    xp = _patch_conv(hg.conv_patch[0], x)
    del x
    conv1 = hg.conv1[1](c1)
    del c1
    conv1 = hg.feature_att_8(conv1, features[1])
    conv2 = hg.conv2(conv1)
    conv2 = hg.feature_att_16(conv2, features[2])
    conv3 = hg.conv3(conv2)
    conv3 = hg.feature_att_32(conv3, features[3])
    conv3_up = hg.conv3_up(conv3)
    del conv3
    conv2 = hg.agg_0[2](hg.agg_0[1](_cat_1x1(hg.agg_0[0], conv3_up, conv2)))
    del conv3_up
    conv2 = hg.feature_att_up_16(conv2, features[2])
    conv2_up = hg.conv2_up(conv2)
    del conv2
    conv1 = hg.agg_1[2](hg.agg_1[1](_cat_1x1(hg.agg_1[0], conv2_up, conv1)))
    del conv2_up
    conv1 = hg.feature_att_up_8(conv1, features[1])
    xp = transformer_fast(hg.atts["4"], xp, ctx)
    out = torch.empty(
        ctx.vshape(B, C, D, H, W), device=conv1.device, dtype=conv1.dtype, memory_format=torch.channels_last_3d
    )
    halo = 2  # conv_out: 2 x (1,3,3)
    H8, H16 = ctx.dims(conv1)[3], ctx.dims(xp)[3]
    for h0, h1 in _strips(H, rows):
        r0, r1 = max(0, h0 - halo), min(H, h1 + halo)
        # transposed conv (k4 s2 p1): rows [r0, r1) need conv1 rows [r0//2 - 1, (r1+1)//2 + 1)
        a, b = max(0, r0 // 2 - 1), min(H8, (r1 + 1) // 2 + 1)
        # conv1_up with 32 (zero-padded) output channels -> conv_out as C3 convs on dense 32-ch strips
        y = ctx.rows(hg.conv1_up(ctx.rows(conv1, a, b)), r0 - 2 * a, r1 - 2 * a)
        # trilinear x4 (align_corners=False): rows [r0, r1) need xp rows [r0//4 - 1, (r1-1)//4 + 2)
        a, b = max(0, r0 // 4 - 1), min(H16, (r1 - 1) // 4 + 2)
        if B == 1 and C % 4 == 0 and xp.is_contiguous(memory_format=torch.channels_last_3d):
            y = _canon(y)  # trilinear x4 of xp added in place by one kernel (global coordinates)
            _, _, Hx, Wx, Dx = xp.shape
            fs.load(y.device).launch(
                "trilerp4_add", *linear((r1 - r0) * W * D * C // 4), xp, Hx, Wx, Dx, C, y, y.shape[1], r0, r1 - r0, W, D
            )
        else:
            up = F.interpolate(ctx.rows(xp, a, b), scale_factor=4, mode="trilinear", align_corners=False)
            y[:, :C].add_(ctx.rows(up, r0 - 4 * a, r1 - 4 * a))  # in place: keeps y's channels-last layout
            del up
        y = _canon(y)
        if not hasattr(hg, "_out_c3"):
            hg._out_c3 = [C3(m) for blk in hg.conv_out for m in (blk.conv1[0], blk.conv2[0])]
        t = torch.empty_like(y, memory_format=torch.channels_last_3d)
        for i, cv in enumerate(hg._out_c3):
            src, dst = (y, t) if i % 2 == 0 else (t, y)
            cv(src, dst, RELU)
        y = y[:, :C]
        del t
        ctx.rows(out, h0, h1)[...] = ctx.rows(y, h0 - r0, h1 - r0)
        del y
    return out


def _patch_conv(conv: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Depthwise Conv3d with kernel == stride (non-overlapping patches) as a sum over the k^3 strided taps with fp32
    accumulation (cuDNN runs it with a generic kernel: 28 ms at Midd-H)."""
    k = conv.kernel_size
    if conv.groups != conv.in_channels or tuple(conv.stride) != tuple(k) or conv.padding != (0, 0, 0):
        raise RuntimeError(f"_patch_conv: needs a depthwise conv with stride == kernel {k} and no padding")
    B, C, S0, S1, S2 = x.shape
    o = [S0 // k[0], S1 // k[1], S2 // k[2]]
    if B == 1 and C % 4 == 0 and x.dtype == torch.float16 and x.is_contiguous(memory_format=torch.channels_last_3d):
        if not hasattr(conv, "_wdw"):
            conv._wdw = conv.weight.detach().float().reshape(C, -1).contiguous()
            conv._bdw = conv.bias.detach().float().contiguous() if conv.bias is not None else None
        y = torch.empty((B, C, *o), device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d)
        fs.load(x.device).launch(
            "patch_dw",
            *linear(o[0] * o[1] * o[2] * C // 4),
            _canon(x),
            S1,
            S2,
            C,
            conv._wdw,
            0 if conv._bdw is None else conv._bdw,
            y,
            o[0],
            o[1],
            o[2],
            k[0],
            k[1],
            k[2],
        )
        return y
    xc = x[:, :, : o[0] * k[0], : o[1] * k[1], : o[2] * k[2]]
    acc = torch.zeros((B, C, *o), device=x.device, dtype=torch.float32).contiguous(memory_format=torch.channels_last_3d)
    w = conv.weight.float()
    for i in range(k[0]):
        for j in range(k[1]):
            for l in range(k[2]):
                acc.add_(xc[:, :, i :: k[0], j :: k[1], l :: k[2]] * w[:, 0, i, j, l].view(1, C, 1, 1, 1))
    if conv.bias is not None:
        acc.add_(conv.bias.float().view(1, C, 1, 1, 1))
    return acc.to(x.dtype)


def transformer_fast(att: torch.Tensor, cv: torch.Tensor, ctx: Sequence[Any]) -> torch.Tensor:
    """== CostVolumeDisparityAttention.forward (+ optional attention fix)."""
    B, C, D, H, W = ctx.dims(cv)
    x = cv.permute(0, 2, 3, 4, 1).reshape(B * H * W, D, C)
    x = x + att.pos_embed0.pe.to(x.device, x.dtype)[:, :D]
    for layer in att.sa:
        a = layer.self_attn
        q, k, v = a.q_proj(x), a.k_proj(x), a.v_proj(x)
        q, k, v = [t.view(t.shape[0], t.shape[1], a.num_heads, a.head_dim) for t in (q, k, v)]
        # upstream since 06/2025: SDPA on (B, L, H, D) = attention over the 4 heads
        # (sequence length 4, head dim 7: the math backend is 4x faster than flash here, 1.9 vs 8.2 ms)
        with sdpa_kernel(SDPBackend.MATH):
            o = F.scaled_dot_product_attention(q, k, v)
        o = a.out_proj(o.reshape(x.shape))
        x = layer.norm1(x + o)
        x = layer.norm2(x + layer.linear2(layer.act(layer.linear1(x))))
    x = x.reshape(B, H, W, D, C)
    return x.permute(0, 4, 1, 2, 3)


def classifier_strips(model: nn.Module, comb: torch.Tensor, ctx: Sequence[Any]) -> torch.Tensor:
    """init_disp = regression(softmax(classifier(comb))) strip by strip (classifier radius 6 rows)."""
    B, _, D, _, W = ctx.dims(comb)
    dv = torch.arange(D, device=comb.device, dtype=torch.float32)

    def regress(v: torch.Tensor) -> torch.Tensor:
        c = _conv_k7_to1(model, model.classifier[2], model.classifier[1](model.classifier[0](ctx.act(v))))
        return (F.softmax(c, dim=-1) * dv).sum(-1)[:, None]  # c: (B, h, W, D)

    return row_strips(regress, [comb], _rows_for(B, D, W), 6)


def _conv_k7_to1(model: nn.Module, conv: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Conv3d(C->1, k=7, pad 3) as Conv2d (7x7) over the batch of the first spatial axis (D, or H in the HWD layout)
    with output channel = tap of that axis (padded to 8), then shift-add along it in fp32. cuDNN runs the 3D
    1-output-channel conv at ~0.3 TFLOPS (294 ms at Midd-H). Returns (B, S0, S1, S2) of the input's spatial axes."""
    w2 = getattr(conv, "_w2", None)
    k = conv.kernel_size[0]
    if w2 is None:
        w = conv.weight.detach()  # (1, C, kd, kh, kw)
        w2 = torch.zeros((8, w.shape[1], k, k), device=w.device, dtype=w.dtype)
        w2[:k] = w[0].permute(1, 0, 2, 3)
        conv._w2 = w2 = w2.contiguous(memory_format=torch.channels_last)
    B, C, D, H, W = x.shape  # (generic spatial axes S0, S1, S2)
    out = conv.bias.float().view(1, 1, 1, 1).expand(B, D, H, W).contiguous()
    for bi in range(B):
        xb = x[bi].permute(1, 0, 2, 3)  # (D, C, H, W)
        y = conv_half_acc(xb, w2, None, [k // 2, k // 2], [1, 1])
        for kd in range(k):  # out[d] += y[d + kd - 3, kd]
            sft = kd - k // 2
            lo, hi = max(0, -sft), min(D, D - sft)
            out[bi, lo:hi] += y[lo + sft : hi + sft, kd].float()
    return out


# ------------------------------------------------------------------------------------------------ geometry
def geo_lookup(fl: torch.Tensor, fr: torch.Tensor, comb: torch.Tensor, levels: int, radius: int) -> GeoLookup:
    """Geometry-volume + correlation lookup: the volume is the NDHWC hourglass output (B, C, H, W, D), not a copy."""
    if levels != 2 or not comb.is_contiguous(memory_format=torch.channels_last_3d):
        raise RuntimeError(f"geo_lookup: needs 2 levels and a channels-last-3d volume, got {levels} levels")
    f1, f2 = (F.normalize(f.float(), dim=1).to(_DT).permute(0, 2, 3, 1).flatten(0, 1) for f in (fl, fr))
    return GeoLookup(comb.permute(0, 2, 3, 4, 1), torch.bmm(f1, f2.transpose(1, 2)), radius)


def upsample_fast(model: nn.Module, disp: torch.Tensor, net0: torch.Tensor, stem_2x: torch.Tensor) -> torch.Tensor:
    mask = 0.25 * model.update_block.mask(net0)
    xspx = model.spx_2_gru(mask, stem_2x)
    return stereo_ops.convex_upsample(disp, model.spx_gru(xspx))


# ------------------------------------------------------------------------------------------------ forward
@torch.no_grad()
def forward_kernels(model: nn.Module, image1: torch.Tensor, image2: torch.Tensor, iters: int = 32) -> torch.Tensor:
    """Disparity `[1, 1, H, W]` fp32 of a padded pair (`[1, 3, H, W]`, 0..255)."""
    if image1.shape[0] != 1:
        raise RuntimeError(f"the FoundationStereo kernels path runs one pair at a time, got batch {image1.shape[0]}")
    return _forward(model, image1, image2, iters)


def _forward(model: nn.Module, image1: torch.Tensor, image2: torch.Tensor, iters: int) -> float:
    ctx = _Ctx()
    i1, i2 = normalize_image(image1), normalize_image(image2)
    fl, vit = feature_fast(model.feature, i1, ctx)
    fr = feature_fast(model.feature, i2, ctx)[0]  # (its ViT map unused: not kept alive)
    del i2
    stem_2x = model.stem_2(ctx.act(i1))
    D = model.args.max_disp // 4
    comb = corr_stem_strips(model, fl[0], fr[0], D, ctx)
    hold = [comb]
    del comb  # hourglass_fast frees the corr_stem volume after its last use
    comb = hourglass_fast(model.cost_agg, hold, fl, model, ctx)
    disp = classifier_strips(model, comb, ctx)
    cnet = cnet_fast(model.cnet, ctx.act(i1), ctx.act(vit))
    del i1, vit, image1, image2  # (the caller's input tensors stay alive in the caller)
    net = [torch.tanh(x[0]) for x in cnet]
    inp = [torch.relu(x[1]) for x in cnet]
    inp = [model.cam(x) * x for x in inp]
    att = [model.sam(x) for x in inp]
    geo = geo_lookup(fl[0], fr[0], comb, model.args.corr_levels, model.args.corr_radius)
    del comb, fl, fr, cnet
    loop = UpdateLoop(model._packed, net, inp, att)
    del net, inp
    for _ in range(iters):
        disp = disp + loop.step(geo, disp).float()
    net0 = loop.state
    del loop
    geo = att = None  # geometry volume / correlation / GRU buffers before the full-resolution upsampling
    up = upsample_fast(model, disp, net0, stem_2x)
    return up.float()
