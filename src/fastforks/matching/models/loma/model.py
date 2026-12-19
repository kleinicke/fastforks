"""Portable LoMa runners for the DaD detector, DeDoDe descriptors and LightGlue-style matcher.

As upstream's `LoMa.match` on image paths (its MegaDepth / ScanNet benchmarks): the DaD detector sees the image
resized to a long side of `long_side` (aspect kept, both sides floored to a multiple of 8; bicubic, antialiased,
clamped to [0, 1]: PIL's `resize` of upstream's `load_image` without its rounding to uint8), ImageNet-normalised; its
logits give a softmax over all pixels, non-maximum-suppressed in 3 x 3 windows, and the `max_keypoints` best pixels,
refined to sub-pixel by the softmax of their 3 x 3 logits, are the keypoints. The descriptor samples the square-
resized image at these keypoints. B, L, G and R use VGG19 and DINOv2 ViT-L/14. B128 uses VGG19 and B64 uses VGG11
with ImageNet normalisation. Nine LightGlue-style transformer layers (rotary self-attention, cross-attention)
refine the descriptions of both images, and the matches are the mutual maxima of the row-times-column softmax of
their projected similarity above `threshold`, scored by that product.
Keypoints are mapped back to input pixels (pixel centres at integers: upstream's `to_pixel_coords` minus 0.5).

On CUDA the validated dtype is bfloat16 as upstream on Ampere and newer (float16 where upstream falls back to it):
the VGG encoders and the refiners under autocast, the DINOv2 with weights and input in that dtype, the matcher under
autocast; logits, keypoint sampling, the description sampling and the match filter stay float32. On CUDA the eval
BatchNorms are folded into their convs and the convolutions run channels-last (cuDNN's depthwise 5 x 5); the DINOv2
runs fused `scaled_dot_product_attention` (as upstream) with its LayerScales folded into the linears before them.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.deferred_init import skipped_init
from fastforks._core.errors import InputError
from fastforks._core.linux_graph_defaults import CachedMatch
from fastforks._core.patch import base_type, override
from fastforks._core.tracing import in_onnx_export
from fastforks._core.upload import device_tensor
from fastforks.kernels import dpt_fused, fastbb, loma_descriptor, seg_up
from fastforks.matching._dedode_kernels import detector_logits, prepare
from fastforks.matching._runner import FeatureMatcher, Forward, ImageGeometry, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fuse_conv_bn
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.dedode import (
    DESCRIPTOR_B,
    DETECTOR_S,
    VGG,
    VGG11_BN,
    VGG19_BN,
    ConvRefiner,
    Decoder,
    Descriptor,
    Detector,
    VGGDINOv2,
    describe_keypoints,
    validate_sizes,
)
from fastforks.shared.dedode import sparse as dedode_sparse
from fastforks.shared.depth_anything_v2 import DINOv2, FastViT, fold_layer_scale, sdpa_attention
from fastforks.shared.lightglue.assignment import column_argmax, similarity
from fastforks.shared.lightglue.net.lightglue import SelfBlock, apply_cached_rotary_emb

from .net.dad import sample_keypoints
from .net.loma import LoMaNet, MatchAssignment, filter_matches
from .params import MEAN, NMS_SIZE, STD, STRIDE, SUBPIXEL_TEMP, Params

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

    from .net.loma import TransformerLayer

_DEFAULT_KEYPOINTS = 2048  # fixed: keypoint count of the measured graph profiles (45 cached pairs)
_ROTARY_ELEMENTS = 512 * 1024  # per side, up to 2048 x 256 or 1024 x 512 on SM120
_ROTARY_WIDTH = 512  # fixed: widest descriptor the measured SM120 rotary path covers
PREFIXES = {  # checkpoint prefix -> (submodule, the prefix it keeps)
    "_detector.": "detector",
    "_descriptor.encoder.layers.": "descriptor.encoder.layers",
    "_descriptor.encoder.vgg.": "descriptor.encoder.vgg",
    "_descriptor.encoder.frozen_dinov2.dinov2_vitl14.": "dinov2",
    "_descriptor.decoder.": "descriptor.decoder",
}


Described = tuple[torch.Tensor, torch.Tensor]  # normalised keypoints [N, 2], descriptions [N, dim]


def fold_batch_norms(net: nn.Module) -> None:
    """Eval BatchNorms into the conv before them (VGG blocks, refiner blocks)."""
    for seq in [m for m in net.modules() if isinstance(m, (nn.Sequential, nn.ModuleList))]:
        layers = list(seq)
        for i in range(len(layers) - 1):
            conv, bn = layers[i], layers[i + 1]
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                seq[i], seq[i + 1] = fuse_conv_bn(conv, bn), nn.Identity()


class SmallDescriptor(Descriptor):
    """Upstream LoMa's DeDoDe-B with configurable output width and VGG encoder."""

    def __init__(self, params: Params) -> None:
        """Build the descriptor using the shared DeDoDe layers."""
        nn.Module.__init__(self)
        self.encoder = VGG({"dedode_b_vgg11": VGG11_BN, "dedode_b": VGG19_BN}[params.descriptor])
        self.decoder = Decoder(*DESCRIPTOR_B, num_prototypes=params.input_dim)


def _project(block: SelfBlock, x: torch.Tensor) -> torch.Tensor:
    """[QKV, batch, heads, keypoints, width] view of one projection."""
    return block.Wqkv(x).unflatten(-1, (block.num_heads, -1, 3)).permute(4, 0, 2, 1, 3)


def _self_pair(
    block: SelfBlock, a: torch.Tensor, b: torch.Tensor, encoding: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries and keys of both images at once. Keep GEMM and attention shapes for exact rounding."""
    qkv = torch.cat((_project(block, a), _project(block, b)), 1)
    q, k = apply_cached_rotary_emb(encoding, qkv[:2])
    v = qkv[2]

    def attend(x: torch.Tensor, i: int) -> torch.Tensor:
        side = slice(i, i + 1)
        context = F.scaled_dot_product_attention(q[side], k[side], v[side])
        message = block.out_proj(context.transpose(1, 2).flatten(-2))
        return x + block.ffn(torch.cat((x, message), -1))

    return attend(a, 0), attend(b, 1)


def _paired_matcher(
    net: LoMaNet, kpts0: torch.Tensor, kpts1: torch.Tensor, desc0: torch.Tensor, desc1: torch.Tensor
) -> torch.Tensor:
    """Run the small fixed-length matcher with one rotary embedding operation per layer."""
    if (
        desc0.shape != desc1.shape
        or desc0.shape[0] != 1
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or in_onnx_export()
    ):
        return LoMaNet.forward(net, kpts0, kpts1, desc0, desc1)
    a, b = net.input_proj(desc0), net.input_proj(desc1)
    encoding = torch.cat((net.posenc(kpts0), net.posenc(kpts1)), 1)
    for module in net.transformers:
        layer = cast("TransformerLayer", module)
        a, b = _self_pair(layer.self_attn, a, b, encoding)
        a, b = layer.cross_attn(a, b)
    return net.log_assignment[-1](a, b)


def _assignment(head: MatchAssignment, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reuse the row probabilities while preserving the original autocast precision of each softmax."""
    if torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.jit.is_tracing() or in_onnx_export():
        return MatchAssignment.forward(head, a, b)
    sim = similarity(head.final_proj, a, b)
    return F.softmax(sim, dim=2).mul_(F.softmax(sim, dim=1))


def _filter(scores: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """LoMa's mutual matches with a bounded column reduction for CUDA inference."""
    if (
        not scores.is_cuda
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or in_onnx_export()
    ):
        return filter_matches(scores, threshold)
    values, indices = scores[0].max(1)
    back = column_argmax(scores)[0]
    mutual = torch.arange(indices.numel(), device=scores.device) == back.gather(0, indices)
    values.masked_fill_(~mutual, 0)
    return torch.where(mutual & (values > threshold), indices, -1), values


def _detector_size(h: int, w: int, long_side: int, count: int) -> tuple[int, int]:
    """The aspect-preserving DaD grid must support four pooling steps and the requested top-k."""
    scale = long_side / max(h, w)
    rows, cols = int(scale * h) // STRIDE * STRIDE, int(scale * w) // STRIDE * STRIDE
    if min(rows, cols) < 2 * STRIDE:
        msg = f"{h} x {w} input gives a {rows} x {cols} grid. Increase long_side for at least 16 pixels per side."
        raise InputError(msg)
    if rows * cols < count:
        msg = f"{h} x {w} input gives a {rows} x {cols} grid. Reduce max_keypoints={count} or increase long_side."
        raise InputError(msg)
    return rows, cols


class Matcher(nn.Module):
    """LoMa on an RGB pair: `[1, 3, H1, W1]`, `[1, 3, H2, W2]` in `[0, 1]` -> keypoints, index pairs, scores."""

    graphs: SmallShapeGraphs[tuple[torch.Tensor, torch.Tensor]] | None = None
    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, params: Params) -> None:
        """Build the networks (no weights)."""
        super().__init__()
        self.params = params
        self.detector = Detector(DETECTOR_S, VGG11_BN)
        self.dinov2 = DINOv2("vitl") if params.descriptor == "dedode_g" else None
        self.descriptor = Descriptor(self.dinov2) if self.dinov2 is not None else SmallDescriptor(params)
        self.matcher = LoMaNet(params.input_dim, params.dim, params.heads, params.layers)
        self.amp: torch.dtype | None = None
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def set_amp(self, amp: torch.dtype | None) -> None:
        """Upstream's autocast dtype for the encoders, refiners and the matcher; `None` = float32."""
        self.amp = amp
        for m in self.modules():
            if isinstance(m, (VGG, ConvRefiner)):
                m.amp = amp
        encoder = self.descriptor.encoder
        if isinstance(encoder, VGGDINOv2):
            encoder.dinov2[0].to(amp or torch.float32)
            encoder.dino_dtype = amp or torch.float32

    @staticmethod
    def _resize(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        return F.interpolate(image, size=size, mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)

    def describe(self, image: torch.Tensor) -> Described:
        """Keypoints (normalised coordinates) and their descriptions of one image."""
        p = self.params
        keypoints = self._detect(image)  # the detector's input and logits are freed before the descriptor runs
        resized = self._resize(image, (p.size, p.size))
        if p.normalize_descriptor:
            resized = (resized - self.mean) / self.std
        return keypoints, self._descriptions(resized, keypoints)

    def _descriptions(self, image: torch.Tensor, keypoints: torch.Tensor) -> torch.Tensor:
        if (
            image.is_cuda
            and self.amp is not None
            and not (
                torch.compiler.is_compiling() or torch.jit.is_tracing() or in_onnx_export() or torch.is_grad_enabled()
            )
        ):
            return describe_keypoints(_deferred_descriptor(self.descriptor, image), keypoints)
        return describe_keypoints(self.descriptor(image), keypoints)

    def _detect(self, image: torch.Tensor) -> torch.Tensor:
        p = self.params
        h, w = image.shape[-2:]
        det = self._resize(image, _detector_size(h, w, p.long_side, p.max_keypoints))
        logits = self.detector((det - self.mean) / self.std)
        return sample_keypoints(logits, p.max_keypoints, NMS_SIZE, SUBPIXEL_TEMP)

    @staticmethod
    def to_input(keypoints: torch.Tensor, image: torch.Tensor | ImageGeometry) -> torch.Tensor:
        """Normalised keypoints in input pixels (pixel centres at integers)."""
        h, w = image.shape[-2:]
        return (keypoints + 1) / 2 * device_tensor([w, h], device=keypoints.device) - 0.5

    def assign(
        self, k1: torch.Tensor, k2: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fixed-size matcher and mutual filter. Compact the variable-length results outside capture."""
        with torch.autocast(k1.device.type, enabled=self.amp is not None, dtype=self.amp or torch.float16):
            scores = self.matcher(k1[None], k2[None], x1[None], x2[None])
        return _filter(scores.float(), self.params.threshold)

    def match(
        self, image1: torch.Tensor | ImageGeometry, image2: torch.Tensor | ImageGeometry, d1: Described, d2: Described
    ) -> dict[str, torch.Tensor]:
        """The pair's matches from both images' `describe` results."""
        assign = self.assign
        if self.graphs is not None and isinstance(image1, ImageGeometry) and not torch.compiler.is_compiling():
            assign = self.graphs
        m0, mscores0 = assign(d1[0], d2[0], d1[1], d2[1])
        idx = torch.nonzero(m0 > -1)[:, 0]
        return {
            "keypoints1": self.to_input(d1[0], image1),
            "keypoints2": self.to_input(d2[0], image2),
            "pairs": torch.stack([idx, m0[idx]], dim=-1),
            "scores": mscores0[idx],
        }

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """The pair's features and matches (batch 1)."""
        return self.match(image1, image2, self.describe(image1), self.describe(image2))


def split_checkpoint(sd: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """Upstream's single state dict by submodule (`PREFIXES` values and `"matcher"`) -> that module's state dict."""
    parts: dict[str, dict[str, torch.Tensor]] = {name: {} for name in [*PREFIXES.values(), "matcher"]}
    for k, v in sd.items():
        for prefix, name in PREFIXES.items():
            if k.startswith(prefix):
                parts[name][k[len(prefix) :]] = v
                break
        else:
            parts["matcher"][k] = v
    return parts


def _build_matcher(ctx: Context, *, assign: bool) -> Matcher:
    if assign:
        with skipped_init():
            net = Matcher(ctx.params)
    else:
        net = Matcher(ctx.params)
    parts = split_checkpoint(ctx.state_dict(0))
    modules = dict(net.named_modules())
    for name, sd in parts.items():
        if not sd and name not in modules:
            continue
        part = net.get_submodule(name)
        if assign:
            contiguous = {key: weight.contiguous() for key, weight in sd.items()}
            load_strict(part, contiguous, f"LoMa {name} weights", assign=True)
        else:
            part.load_state_dict(sd, strict=True)
    return net.eval().requires_grad_(requires_grad=False)


def load_matcher(ctx: Context) -> Matcher:
    """The matcher with the variant's weights (one file: detector, descriptor, DINOv2, matcher) on `ctx.device`."""
    p = ctx.params
    validate_sizes(
        size=p.size,
        dino=p.descriptor == "dedode_g",
        detector_side=p.long_side // STRIDE * STRIDE,
        max_keypoints=p.max_keypoints,
    )
    amp = None if ctx.dtype == "float32" else ctx.torch_dtype
    direct = (
        ctx.device.type == "cuda"
        and ctx.params.descriptor == "dedode_g"
        and amp is not None
        and ctx.user_weights is None
    )
    net = _build_matcher(ctx, assign=direct)
    if direct and net.dinov2 is not None:
        # Fold in float32 on the host before placing the DINO weights in their compute dtype.
        fold_layer_scale(net.dinov2)
        net.dinov2.to(device=ctx.device, dtype=amp)
    net.to(ctx.device)
    if net.dinov2 is not None:
        sdpa_attention(net.dinov2)
    if ctx.device.type == "cuda":  # not on CPU: the float32 reference parity
        if net.dinov2 is not None and not direct:
            fold_layer_scale(net.dinov2)
        fold_batch_norms(net)
        override(net.matcher.log_assignment[-1], _assignment)
        for m in net.modules():
            if isinstance(m, ConvRefiner):
                m.to(memory_format=torch.channels_last)
        net.detector.encoder.to(memory_format=torch.channels_last)
        net.descriptor.encoder.to(memory_format=torch.channels_last)
    net.set_amp(amp)
    return net


class Portable(FeatureMatcher):
    """Plain PyTorch; see the module docstring for the autocast regions on CUDA."""

    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the networks."""
        super().__init__(ctx)
        self.net = load_matcher(ctx)

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Keypoints of both images, the index pairs of their matches and the match scores."""
        return self.net(image1, image2)

    def module(self) -> torch.nn.Module:
        """Detector, descriptor and matcher (data-dependent match counts: compiles with graph breaks, no export)."""
        return Forward(self.net, lambda net, image1, image2: net(image1, image2))


class Kernels(Portable):
    """The DaD detector and DeDoDe descriptor convolutions as fused fp16 kernels (DeDoDe's), the logits float32."""

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the loaded detector and descriptor for CUDA."""
        super().__init__(ctx)
        if ctx.params.cuda_graphs and sys.platform == "linux":
            # Larger assignments leave less CPU launch overhead to recover per pair.
            count = ctx.params.max_keypoints
            self.cached_graph_input = CachedMatch(count, 45 if count == _DEFAULT_KEYPOINTS else 15)
            self.net.graphs = SmallShapeGraphs(
                self.net.assign,
                pixels=_DEFAULT_KEYPOINTS,
                size=lambda k, *_: k.shape[0],
                one_shape=True,
                capture_warmup=False,
            )
        p = ctx.params
        if (
            p.dim <= _ROTARY_WIDTH
            and p.dim * p.max_keypoints <= _ROTARY_ELEMENTS
            and torch.cuda.get_device_capability(ctx.device) == (12, 0)
            and sys.platform == "linux"
        ):
            override(self.net.matcher, _paired_matcher)
        prepare(self.net.detector, ctx.device)
        prepare(self.net.descriptor, ctx.device)
        # These weights are consumed under autocast. Store them once in the inference dtype.
        for layer in self.net.matcher.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                layer.to(self.net.amp)
        override(self.net.detector, _detector_logits)
        override(self.net, _sample_descriptor, "_descriptions")
        if self.net.dinov2 is not None:
            override(self.net.dinov2, _cached_pos_encoding, "interpolate_pos_encoding")
            if "dpt_fused" in ctx.card.kernel_libs_on(ctx.device):
                fastbb.load(ctx.device)
                encoder = self.net.descriptor.encoder
                encoder.fast = FastViT(self.net.dinov2, "fh", None, cache_pos=False, fused=dpt_fused.load(ctx.device))
                override(encoder, _descriptor_features)

    def release_graphs(self) -> None:
        """Release the cached matcher graph and its private memory pool."""
        if self.net.graphs is not None:
            self.net.graphs.release()


def _descriptor_features(self: VGGDINOv2, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Size]]:
    """Use the shared ViT blocks while preserving the descriptor's patch input and position interpolation."""
    feats, sizes = self.vgg(x)
    fast: FastViT = self.fast
    vit = fast.vit
    b, _, h, w = x.shape
    tokens = vit.prepare_tokens_with_masks(x.to(self.dino_dtype))
    patches = vit.norm(fast.run_blocks(tokens, None))[:, 1 + vit.num_register_tokens :]
    grid = patches.transpose(1, 2).reshape(b, vit.embed_dim, h // vit.patch_size, w // vit.patch_size)
    return [*feats, grid], [*sizes, grid.shape[-2:]]


def _cached_pos_encoding(vit: nn.Module, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
    """The upstream position table of a token count and image size, computed once (21 ms on Orin)."""
    key = (x.shape[1], w, h, x.dtype, x.device)
    cache = vit.__dict__.setdefault("_pos_cache", {})
    table = cache.get(key)
    if table is None:
        cache.clear()  # one size at a time
        table = cache[key] = base_type(vit).interpolate_pos_encoding(vit, x, w, h)
    return table


def _deferred_descriptor(network: Descriptor, image: torch.Tensor) -> torch.Tensor:
    """Resize the previous descriptor after computing the final convolution."""
    maps, sizes = network.encoder(image)
    features = list(maps)
    del maps
    scales = list(network.decoder.layers)
    final = len(scales) - 1
    descriptor = context = None
    for i, scale in enumerate(scales):
        delta, context = network.decoder(features.pop(), scale=scale, context=context)
        if i == final:
            if descriptor is None:
                return delta
            prior = F.interpolate(descriptor, size=delta.shape[-2:], mode="bilinear", align_corners=False)
            return delta.add_(prior)
        descriptor = delta if descriptor is None else delta.add_(descriptor)
        size = sizes[-2 - i]
        if i < final - 1:
            descriptor = F.interpolate(descriptor, size=size, mode="bilinear", align_corners=False)
        context = F.interpolate(context, size=size, mode="bilinear", align_corners=False)
    msg = "LoMa needs a descriptor with at least one scale"
    raise ValueError(msg)


def _detector_logits(detector: Detector, image: torch.Tensor) -> torch.Tensor:
    return detector_logits(detector, image, resize=_bilinear)


def _sample_descriptor(net: Matcher, image: torch.Tensor, keypoints: torch.Tensor) -> torch.Tensor:
    return dedode_sparse.sample(net.descriptor, image, keypoints, blend=loma_descriptor.blend, resize=_bilinear)


def _bilinear(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """`F.interpolate(x, size, mode="bilinear")` of an fp16 map, upsampled: seg_up's `up_add` onto zeros.

    The resize is rounded once to fp16 as ATen's; ATen's channels-last kernel takes 25 ms for the 196 -> 392
    256-channel step on Orin, this one about 2.
    """
    b, c = x.shape[:2]
    z = x.contiguous(memory_format=torch.channels_last).permute(0, 2, 3, 1)
    out = torch.zeros((b, *size, c), dtype=x.dtype, device=x.device)
    seg_up.up_add(z, out, out, tuple(size), relu=False)
    return out.permute(0, 3, 1, 2)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(Portable, attrs=("net.detector", "net.descriptor", "net.matcher"), half_wino_f32=True)
}
