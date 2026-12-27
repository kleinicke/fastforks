"""RoMa v1 runners: weights -> network and the portable forward pass.

Upstream `RegressionMatcher.match` of `roma_outdoor` (one direction, the first image's half of upstream's symmetric
call): both images are resized (bicubic, antialiased) to a `coarse_size` square and normalised with the ImageNet mean
/ std for the DINOv2 + VGG19-BN encoder, the Gaussian-process match, the transformer classifier and the refiners at
strides 16 to 1, then to a `fine_size` square for the second refinement pass at strides 8 to 1 (`fine_size = 0`:
none). The certainty is upstream's: sigmoid of the refined logit minus half the negative part of the coarse logit
(`attenuate_cert`), 0 where the warp leaves the second image. Warp and certainty are resized (bilinear) to the first
image's input size; the warp goes from normalised coordinates to pixels of the second image (pixel centres at
integers). Upstream resizes PIL images with torchvision's bicubic `Resize`; this runner resizes the float tensors.

On CUDA the validated dtype is float16 as upstream (`amp_dtype=torch.float16`): DINOv2 in fp16 weights, the VGG, the
projections, the transformer classifier and the refiner blocks under fp16 autocast (upstream's
`get_autocast_params` enables autocast on CUDA for every region); the Gaussian process, the refiners' output convs
and the warps stay float32, the classifier's soft-argmax runs in fp16 outside autocast (as upstream). float32 is
upstream with every autocast off. On CUDA the eval BatchNorms are folded into their convs, the VGG and refiner
activations are channels-last and the conv / linear weights of the fp16 regions are stored in fp16.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, cast
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import check_fits
from fastforks._core.patch import override
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks.kernels import cudnn_hacc, dpt_fused, romav2
from fastforks.matching._pairs import with_features
from fastforks.matching._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fuse_conv_bn
from fastforks.shared.depth_anything_v2 import sdpa_attention, use_fast_vit, vit_large
from fastforks.shared.depth_anything_v2.net.dinov2 import DinoVisionTransformer

from .net.roma import ConvRefiner, RoMa, TransformerDecoder, imagenet
from .params import FINE_MULTIPLE, PATCH, Params

if TYPE_CHECKING:
    from fastforks.matching._pairs import PairCache
    from fastforks.matching._runner import Context


def resize(img: torch.Tensor, size: int) -> torch.Tensor:
    """Bicubic, antialiased resize to a `size` square, then the ImageNet normalisation (upstream's test transform)."""
    out = F.interpolate(img, (size, size), mode="bicubic", align_corners=False, antialias=True)
    return imagenet(out)


def forward(net: RoMa, image1: torch.Tensor, image2: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
    """`{"warp": [B, 2, H1, W1], "certainty": [B, H1, W1]}` of `[0, 1]` RGB `[B, 3, H1, W1]`, `[B, 3, H2, W2]`."""
    a, b = resize(image1, params.coarse_size), resize(image2, params.coarse_size)
    return _match(net, image1, image2, params, (a, b))


def _match(
    net: RoMa, image1: torch.Tensor, image2: torch.Tensor, params: Params, described: tuple[torch.Tensor, torch.Tensor]
) -> dict[str, torch.Tensor]:
    a, b = described
    fine = params.fine_size > 0
    a_hi = resize(image1, params.fine_size) if fine else None
    b_hi = resize(image2, params.fine_size) if fine else None
    warp, certainty = net(a, b, a_hi, b_hi)
    warp, certainty = warp.float(), certainty.float()
    (h1, w1), (h2, w2) = image1.shape[-2:], image2.shape[-2:]
    if warp.shape[-2:] != (h1, w1):
        warp = F.interpolate(warp, (h1, w1), mode="bilinear", align_corners=False)
        certainty = F.interpolate(certainty[:, None], (h1, w1), mode="bilinear", align_corners=False)[:, 0]
    size = device_tensor((w2, h2), dtype=warp.dtype, device=warp.device).view(1, 2, 1, 1)
    return {"warp": (warp + 1) * (size / 2) - 0.5, "certainty": certainty}


def dinov2() -> nn.Module:
    """Upstream's DINOv2 ViT-L/14 (img 518, LayerScale, MLP FFN) with SDPA attention, no weights yet."""
    with mock.patch.object(DinoVisionTransformer, "init_weights", return_value=None):  # every tensor is assigned
        vit = vit_large(img_size=518, patch_size=PATCH, init_values=1.0, ffn_layer="mlp", block_chunks=0)
    sdpa_attention(vit)  # upstream's dinov2 attention is `scaled_dot_product_attention`
    return vit


def _fold(seq: nn.Sequential | nn.ModuleList) -> None:
    for i, (conv, bn) in enumerate(itertools.pairwise(seq)):
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            seq[i], seq[i + 1] = fuse_conv_bn(conv, bn), nn.Identity()


def fold_batch_norms(net: RoMa) -> None:
    """Eval BatchNorms into the preceding conv: the VGG layers, the projections and the refiner blocks."""
    _fold(net.encoder.cnn.layers)
    for m in net.modules():
        if isinstance(m, nn.Sequential):
            _fold(m)


def cast_autocast_weights(net: RoMa, dtype: torch.dtype) -> None:
    """Conv / linear weights inside the autocast regions in `dtype` (autocast casts them on every call anyway).

    The VGG, the projections, the transformer classifier and the refiners up to their float32 output convs; norms
    stay float32.
    """
    regions: list[nn.Module] = [net.encoder.cnn, *net.decoder.proj.values()]
    regions += [m for m in net.modules() if isinstance(m, TransformerDecoder)]
    skip: set[nn.Module] = set()
    for m in net.modules():
        if isinstance(m, ConvRefiner):
            regions.append(m)
            skip.add(m.out_conv)  # after upstream's `d.float()`
    for region in regions:
        for m in region.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)) and m not in skip:
                m.to(dtype)


def pad_refiner_width(refiner: ConvRefiner) -> None:
    """Zero-pad the refiner's width to a multiple of 8 (BatchNorms already folded).

    1377 / 1137 / 569 channels make cuDNN pad every depthwise and 1x1 conv input on each call (nhwcAddPaddingKernel,
    6 % of the 768x1024 time); the extra channels stay zero (zero weights and biases, ReLU(0) = 0), so the output
    is unchanged.
    """
    width = cast("nn.Conv2d", refiner.block1[0]).in_channels
    pad = -width % 8
    if not pad:
        return
    refiner.pad = pad
    w = width + pad

    def widen(conv: nn.Conv2d, *, rows: int | None = None, cols: int | None = None) -> None:
        wt = conv.weight.detach()
        out = rows if rows is not None else wt.shape[0]
        inn = cols if cols is not None else wt.shape[1]
        new = wt.new_zeros((out, inn, *wt.shape[2:]))
        new[: wt.shape[0], : wt.shape[1]] = wt
        conv.weight = nn.Parameter(new.contiguous(memory_format=torch.channels_last), requires_grad=False)
        if conv.bias is not None and rows is not None:
            bias = conv.bias.detach().new_zeros(out)
            bias[: conv.bias.shape[0]] = conv.bias.detach()
            conv.bias = nn.Parameter(bias, requires_grad=False)
        conv.in_channels = conv.weight.shape[1] * conv.groups
        conv.out_channels = out

    for block in (refiner.block1, *refiner.hidden_blocks):
        layers = cast("nn.Sequential", block)
        dw, pw = cast("nn.Conv2d", layers[0]), cast("nn.Conv2d", layers[3])
        widen(dw, rows=w)
        dw.groups = w
        dw.in_channels = w
        widen(pw, rows=w, cols=w)
    widen(refiner.out_conv, cols=w)


class Portable(Runner):
    """Plain PyTorch; see the module docstring for the fp16 regions on CUDA."""

    dtypes = ("float32", "float16")
    Params = Params
    apart = False  # the encoder gives an image the same bits alone as in a batch of two

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        p = ctx.params
        if p.coarse_size % PATCH or p.fine_size % FINE_MULTIPLE:
            msg = (
                f"{ctx.variant.ref}: coarse_size must be a multiple of {PATCH} and fine_size of {FINE_MULTIPLE}, "
                f"not {p.coarse_size}, {p.fine_size}"
            )
            raise ValueError(msg)
        with ctx.checkpoint_build() as apply_state:
            net = RoMa(dinov2())
            sd = ctx.state_dict(0) | {f"encoder.dinov2.{k}": v for k, v in ctx.state_dict(1).items()}
            check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoints")
            apply_state(net, sd)
        net.eval().requires_grad_(requires_grad=False).to(ctx.device)
        if ctx.dtype == "float16":
            amp = torch.float16
            net.encoder.dinov2.to(amp)  # upstream: the ViT in fp16 weights, no autocast
            net.encoder.dino_dtype = amp
            for m in net.modules():
                if hasattr(m, "amp"):
                    setattr(m, "amp", amp)  # noqa: B010 - the autocast regions (VGG, decoder, refiners)
        if ctx.device.type == "cuda":  # not on CPU: the float32 reference parity
            fold_batch_norms(net)
            net.encoder.cnn.to(memory_format=torch.channels_last)
            for m in net.modules():
                if isinstance(m, ConvRefiner):
                    m.to(memory_format=torch.channels_last)
            if ctx.dtype == "float16":
                cast_autocast_weights(net, torch.float16)
        self.net = net

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Warp and certainty of a batch."""
        return forward(self.net, image1, image2, self.ctx.params)

    def describe(self, image: torch.Tensor) -> torch.Tensor:
        """Resize each image to the DINOv2 grid once."""
        return resize(image, self.ctx.params.coarse_size)

    def match(
        self, image1: torch.Tensor, image2: torch.Tensor, described: tuple[torch.Tensor, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Match with prepared coarse inputs."""
        return _match(self.net, image1, image2, self.ctx.params, described)

    @host
    def match_cached(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        described: tuple[torch.Tensor, torch.Tensor],
        cache: PairCache,
        pair: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Reuse the encoder's projected maps, under the pair iterator's byte limit."""
        if cache.limit <= 0 or hasattr(self, "_ff_eager"):
            return self.match(image1, image2, described)
        net = self.net

        def features(x: torch.Tensor, upsample: bool = False) -> tuple[dict, dict]:  # noqa: FBT001, FBT002
            def together() -> tuple[dict, dict]:
                a, b = net.features(x, upsample)
                return {s: f.clone() for s, f in a.items()}, {s: f.clone() for s, f in b.items()}

            level = int(upsample)
            if self.apart:
                a = cache.stage(pair[0], level, lambda: net.pyramid(x[:1], upsample))
                b = a if pair[0] == pair[1] else cache.stage(pair[1], level, lambda: net.pyramid(x[1:], upsample))
            else:
                a, b = cache.paired_stage(pair, level, together)
            return a.copy(), b.copy()  # the decoder empties them

        return _match(with_features(net, features), image1, image2, self.ctx.params, described)

    def module(self) -> torch.nn.Module:
        """The network with the resizing; returns `{"warp", "certainty"}`."""
        params = self.ctx.params
        return Forward(self.net, lambda net, image1, image2: forward(net, image1, image2, params))


def _join(parts: list[torch.Tensor], dim: int) -> torch.Tensor:
    """`torch.cat` into fp16 channels-last (autocast's is float32, for the float32 samples and correlations)."""
    shape = list(parts[0].shape)
    shape[dim] = sum(p.shape[dim] for p in parts)
    out = torch.empty(shape, dtype=torch.float16, device=parts[0].device, memory_format=torch.channels_last)
    for part, to in zip(parts, out.split([p.shape[dim] for p in parts], dim), strict=True):
        to.copy_(part)
    return out


def _input(
    refiner: ConvRefiner, x: torch.Tensor, y: torch.Tensor, warp: torch.Tensor, emb: torch.Tensor
) -> torch.Tensor:
    maps = (f.permute(0, 2, 3, 1) for f in (x, y))
    return romav2.refiner_input(*maps, warp, emb, refiner.local_corr_radius, refiner.out_conv.in_channels)


def _head(refiner: ConvRefiner, d: torch.Tensor) -> torch.Tensor:
    return cudnn_hacc.module_conv(refiner.out_conv, d).float()


def _prepare_refiner(refiner: ConvRefiner, device: torch.device) -> None:
    """A refiner in fp16 on our kernels."""
    pad_refiner_width(refiner)
    if "refiner_sample" in romav2.load(device).symbols:
        override(refiner, _input, "input")
    else:  # a build before it
        refiner.correlate = romav2.correlate_roma1
        refiner.join = _join  # ty: ignore[invalid-assignment] - called as `join(parts, dim=1)`
    refiner.out_conv.half()
    override(refiner, _head, "head")
    cudnn_hacc.route_convs(refiner.modules(), exact=True)


class Kernels(Portable):
    """The portable pass on our kernels: DINOv2 by `FastViT`, fused convs with their activations, local correlation."""

    replays = False  # no CUDA graphs
    apart = True

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its fp16 parts."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        decoder, layers = self.net.decoder, self.net.encoder.cnn.layers
        for i, m in enumerate(layers):
            if isinstance(m, nn.Conv2d):  # conv, folded BatchNorm, ReLU
                layers[i], layers[i + 2] = nn.Sequential(m, layers[i + 2]), nn.Identity()
        cudnn_hacc.route_convs([*layers.modules(), *decoder.proj.modules()], exact=True)
        for refiner in decoder.conv_refiner.values():
            _prepare_refiner(cast("ConvRefiner", refiner), ctx.device)
        vit = cast("DinoVisionTransformer", self.net.encoder.dinov2)
        use_fast_vit(vit, cache_pos=False, fused=dpt_fused.load(ctx.device))  # upstream: the fp16 table

    def module(self) -> torch.nn.Module:
        """No exportable module: DINOv2 runs kernel launches."""
        return Runner.module(self)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=("net",))}
