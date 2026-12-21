"""FlexGlue runners: ALIKED keypoints, the DINOv3 ConvNeXt descriptor and the sparse matcher, and the portable forward.

As upstream's `FlexGlue.match_pair(image0, image1, detector=ALIKED(origin="corner"), sparse=True)` (its README usage):
ALIKED-n16 detects up to `max_keypoints` keypoints (score threshold 0.2, NMS radius 2) on the image resized to a long
side of `long_side` (kornia `resize`, antialiased, as LightGlue's extractor). The descriptor sees the image squashed
to `size` x `size` (bilinear, no antialiasing), ImageNet-normalised, and gives stride-8 features. Nine transformer
layers (rotary self-attention, cross-attention) turn both feature maps into cross features; the last layer's head
predicts, for each keypoint, its point in the other image (a 1.5-entmax readout around the best cell plus a sub-cell
offset) and a confidence. Matches are the mutual nearest neighbours of (keypoint, predicted point) pairs, kept when
both points lie inside the images, the geometric mean of both confidences is at least `threshold` and the mean
distance of the two predictions to their keypoints is below `max_distance_px` (pixels of the descriptor input).
Keypoints are returned in input pixels with pixel centres at integers (upstream's corner keypoints minus 0.5).

On CUDA the default dtype is float16 (upstream `mp="float16"`, which autocasts the transformer layers only): here the
descriptor runs under float16 autocast too (2x faster, matches agree with upstream's to Jaccard 0.999); ALIKED, the
head and the matching stay float32, so keypoints are upstream's. bfloat16 likewise, float32 has no autocast (the CPU
reference). ALIKED's own descriptors are skipped (unused), the descriptor runs channels-last.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.half import fp16_accumulate, half_weights
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks.kernels import entmax_top, flash_hacc, image_normalize, ln_rope, torch_ln, vit_gemm
from fastforks.matching._runner import FeatureMatcher, Forward, ImageGeometry, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.aliked import ALIKED, lazy
from fastforks.shared.convnext_trunk import Trunk
from fastforks.shared.cuda_graphs import CapturedModule
from fastforks.shared.deform_conv import modulated_deform_conv
from fastforks.shared.lightglue import resize_long

from .net.descriptor import Descriptor
from .net.flexglue import (
    CrossBlock,
    FlexGlueNet,
    SelfBlock,
    entmax15_top,
    inside,
    mutual_nn,
    sq_dist_gemm,
)
from .params import ALIKED_NMS, ALIKED_THRESHOLD, STRIDE, Params

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

HEAD = "matcher.heads.9."  # fixed: the last layer's head (9 layers), the one sparse matching reads


Described = tuple[torch.Tensor, torch.Tensor]  # keypoints [N, 2] in input pixels, upstream corner origin; features


class Matcher(nn.Module):
    """FlexGlue on an RGB pair: `[1, 3, H1, W1]`, `[1, 3, H2, W2]` in `[0, 1]` -> keypoints, index pairs, scores."""

    def __init__(self, params: Params, *, dense: bool = True) -> None:
        """Build the networks (no weights); `dense=False` leaves out the descriptor and matcher (MLX has its own)."""
        super().__init__()
        self.params = params
        self.extractor = ALIKED(
            modulated_deform_conv,
            model_name="aliked-n16",
            max_num_keypoints=params.max_keypoints,
            detection_threshold=ALIKED_THRESHOLD,
            nms_radius=ALIKED_NMS,
        )
        self.extractor.describe = False  # FlexGlue reads the keypoints only
        if dense:
            self.descriptor = Descriptor()
            self.matcher = FlexGlueNet()
        self.amp: torch.dtype | None = None

    def describe(self, image: torch.Tensor) -> Described:
        """ALIKED keypoints (input pixels, corner origin as upstream) and the dense features of one image."""
        p = self.params
        h, w = image.shape[-2:]
        x = resize_long(image, p.long_side) if p.long_side > 0 else image
        scale = device_tensor([x.shape[-1] / w, x.shape[-2] / h], device=x.device, dtype=x.dtype)
        kpts = self.extractor({"image": x})["keypoints"][0]
        sq = F.interpolate(image, (p.size, p.size), mode="bilinear", align_corners=False)
        with torch.autocast(image.device.type, self.amp or torch.float16, enabled=self.amp is not None):
            features = self.descriptor(sq).float()
        return (kpts + 0.5) / scale, features  # the patched LightGlue's `origin="corner"`

    def match(
        self, image1: torch.Tensor | ImageGeometry, image2: torch.Tensor | ImageGeometry, d1: Described, d2: Described
    ) -> dict[str, torch.Tensor]:
        """The pair's matches from both images' `describe` results."""
        (k0, f0), (k1, f1) = d1, d2
        if not len(k0) or not len(k1):
            # A mutual nearest neighbour needs a candidate on each side.
            return {
                "keypoints1": k0 - 0.5,
                "keypoints2": k1 - 0.5,
                "pairs": k0.new_empty((0, 2), dtype=torch.long),
                "scores": k0.new_empty((0,)),
            }
        sizes = [
            device_tensor([image.shape[-1], image.shape[-2]], device=image.device, dtype=image.dtype)
            for image in (image1, image2)
        ]
        resized = [
            device_tensor([STRIDE * f.shape[-1], STRIDE * f.shape[-2]], device=f.device, dtype=f.dtype)
            for f in (f0, f1)
        ]
        kpts = [k0[None], k1[None]]
        cf = self.matcher.decode(f0, f1, self.amp)
        p2d, conf = [], []
        for i, j in ((0, 1), (1, 0)):
            p2d_n, c = self.matcher.head(kpts[i] / sizes[i] * 2 - 1, cf[i], cf[j])
            p2d.append((p2d_n + 1) / 2 * sizes[j] * (resized[j] / sizes[j]))  # upstream `to_resized`
            conf.append(c)
        kr = [kpts[i] * (resized[i] / sizes[i]) for i in (0, 1)]
        valid = [inside(kr[i], resized[i], 0) & inside(p2d[i], resized[1 - i], 0) for i in (0, 1)]
        m0, scores0, valid0 = self.sparse_matches(kr, p2d, conf, resized, valid)
        idx = torch.nonzero(valid0[0])[:, 0]
        pairs = torch.stack([idx, m0[0, idx]], -1)
        return {"keypoints1": k0 - 0.5, "keypoints2": k1 - 0.5, "pairs": pairs, "scores": scores0[0, idx]}

    def sparse_matches(
        self,
        kr: list[torch.Tensor],
        p2d: list[torch.Tensor],
        conf: list[torch.Tensor],
        resized: list[torch.Tensor],
        valid: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Upstream `sparse_matches` (`gemm_nn`), direction 0 -> 1: matches, scores and their validity."""
        p = self.params
        c0, c1 = resized[0] / 2, resized[1] / 2  # centred on each image for float32 precision
        x = torch.cat([p2d[0] - c1, kr[0] - c0], -1)
        y = torch.cat([kr[1] - c1, p2d[1] - c0], -1)
        m0, _ = mutual_nn(sq_dist_gemm(x, y))
        take = m0.clamp(0)[..., None].expand(-1, -1, 2)
        dist0 = 0.5 * ((p2d[0] - kr[1].gather(1, take)).norm(dim=-1) + (kr[0] - p2d[1].gather(1, take)).norm(dim=-1))
        scores0 = (conf[0] * conf[1].gather(1, m0.clamp(0))).sqrt()
        valid0 = (m0 > -1) & (scores0 >= p.threshold) & valid[0] & valid[1].gather(1, m0.clamp(0))
        return m0, scores0, valid0 & (dist0 < p.max_distance_px)

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """The pair's features and matches (batch 1)."""
        return self.match(image1, image2, self.describe(image1), self.describe(image2))


def split_checkpoint(sd: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """Upstream's checkpoint -> the descriptor's and the matcher's state dicts (the last head as `head.`).

    Skipped: the descriptor's layer-0 `descriptor_head`, the heads of layers 0-8 and the last head's `disambiguate`
    (covisibility) layer, which sparse matching does not read.
    """
    parts: dict[str, dict[str, torch.Tensor]] = {"descriptor": {}, "matcher": {}}
    for k, v in sd.items():
        if k.startswith(HEAD):
            if not k.startswith(HEAD + "disambiguate."):
                parts["matcher"]["head." + k[len(HEAD) :]] = v
        elif k.startswith("matcher.") and not k.startswith("matcher.heads."):
            parts["matcher"][k[len("matcher.") :]] = v
        elif k.startswith("extractor.") and not k.startswith("extractor.descriptor_head."):
            parts["descriptor"][k[len("extractor.") :]] = v
    return parts


def load_matcher(ctx: Context, *, dense: bool = True) -> Matcher:
    """The matcher with the variant's weights (file 0: FlexGlue, file 1: ALIKED-n16) on `ctx.device`.

    `dense=False`: the ALIKED extractor only (the MLX runner converts FlexGlue's own weights itself).
    """
    net = Matcher(ctx.params, dense=dense)
    if dense:
        for name, sd in split_checkpoint(ctx.state_dict(0)).items():
            net.get_submodule(name).load_state_dict(sd, strict=True)
    net.extractor.load_state_dict(ctx.state_dict(1), strict=True)
    if dense and not net.matcher.head.temperature > 0:  # `entmax15_window_readout` scales after the top-k
        msg = "FlexGlue's match head needs a positive temperature"
        raise ValueError(msg)
    net.eval().requires_grad_(requires_grad=False).to(ctx.device)
    if dense:
        net.descriptor.to(memory_format=torch.channels_last)
    net.amp = None if ctx.dtype == "float32" else ctx.torch_dtype
    return net


class Portable(FeatureMatcher):
    """Plain PyTorch; descriptor and transformer layers under float16 / bfloat16 autocast unless dtype is float32."""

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
        """Extractor, descriptor and matcher (data-dependent match counts: compiles with graph breaks, no export)."""
        return Forward(self.net, lambda net, image1, image2: net(image1, image2))


def _descriptor_forward(descriptor: Descriptor, image: torch.Tensor) -> torch.Tensor:
    x = image_normalize.normalize(image, descriptor.mean, descriptor.std).contiguous(memory_format=torch.channels_last)
    return descriptor.head(descriptor.backbone(x)).contiguous()


class _Descriptor16(nn.Module):
    """The descriptor in float16: the ConvNeXt backbone as fused kernels (`convnext_trunk.Trunk`), the head autocast.

    Float16 channels-last activations and residual stream (autocast keeps the residual in float32), fp16-accumulate
    GEMMs and fp32-statistics LayerNorms; the stage maps go to the unchanged `LinearConvHead`.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, descriptor: Descriptor, trunk: Trunk) -> None:
        """Take the head and statistics of `descriptor` (its backbone weights live in `trunk`)."""
        super().__init__()
        self.head = descriptor.head
        self.trunk = trunk
        self.register_buffer("mean", descriptor.mean, persistent=False)
        self.register_buffer("std", descriptor.std, persistent=False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Dense features `[B, 256, h / 8, w / 8]` as `Descriptor.forward`."""
        x = image_normalize.normalize(image, self.mean, self.std)
        with torch.autocast("cuda", enabled=False), fp16_accumulate():
            features = self.trunk.features(x)
        return self.head(features).contiguous()


def _w16(mod: nn.LayerNorm) -> tuple[torch.Tensor, torch.Tensor]:
    """The float16 roundings of `mod`'s float32 weight and bias, cached on the module."""
    w = mod.__dict__.get("_w16")
    if w is None:
        w = mod.__dict__["_w16"] = (mod.weight.half(), mod.bias.half())
    return w


def _ln16(mod: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """`mod(x)` on a float16 `x` in float16 (float32 statistics) instead of autocast's float32 copy.

    Autocast runs LayerNorm in float32: a float32 copy of `x`, PyTorch's one-block-a-row kernel (idle for the 64-wide
    q / k rows) and a float32 output the next op casts back. 64-wide head rows take `ln_rope` (a half-warp a row),
    the rest `torch_ln`; both give `F.layer_norm`'s float16 bits.
    """
    x = x.contiguous()
    norm = ln_rope.layer_norm if x.shape[-1] == ln_rope.HEAD_DIM else torch_ln.layer_norm
    return norm(x, *_w16(mod), mod.eps)


def _lin16(mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """`mod(x)` on a float16 `x` with fp16-accumulate tensor-core products (`vit_gemm`).

    Autocast's cuBLAS GEMMs accumulate in float32, which runs GeForce tensor cores at half rate.
    """
    return vit_gemm.load(x.device).gemm(x, mod.weight, mod.bias)


def _attention16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`attention` on float16 token-major (B, N, H, 64) tensors: `flash_hacc`, Q K^T and P V fp16-accumulate.

    The scores fit float16: q and k are LayerNormed per head (`q_norm` / `k_norm`, `qk_norm`), |q k| stays small.
    """
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    return flash_hacc.attention(q, k, v, fp16_scores=True).transpose(1, 2).flatten(-2)


def _ffn16(ffn: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """`ffn(x)` (Linear, LayerNorm, GELU, Linear) in float16, the Linears fp16-accumulate."""
    first, norm, last = cast("nn.Linear", ffn[0]), cast("nn.LayerNorm", ffn[1]), cast("nn.Linear", ffn[3])
    return _lin16(last, F.gelu(_ln16(norm, _lin16(first, x))))


def _self16(block: SelfBlock, x: torch.Tensor, encoding: torch.Tensor) -> torch.Tensor:
    """`SelfBlock.forward` in float16 (`_ln16` norms, `_lin16` projections, `_attention16`), float32 residual.

    `ln_rope.qkv_ln_rope` splits the interleaved Wqkv output, LayerNorms q / k and rotates them in one pass, in the bits
    of the float16 ops (`F.layer_norm`, then `apply_rotary` with the float16-rounded encoding; both norms use eps 1e-5).
    """
    low = x.half()
    w_q, w_k = _w16(block.q_norm), _w16(block.k_norm)
    qkv = _lin16(block.Wqkv, low)
    q, k, v = ln_rope.qkv_ln_rope(
        qkv, block.num_heads, q_norm=w_q, k_norm=w_k, enc=encoding.half(), eps=block.q_norm.eps
    )
    message = _lin16(block.out_proj, _attention16(q, k, v))
    return x + _ffn16(block.ffn, torch.cat([low, _ln16(block.message_norm, message)], -1))


def _cross16(block: CrossBlock, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`CrossBlock.forward` in float16 as `_self16`, float32 residual."""
    low0, low1 = x0.half(), x1.half()
    qk0, qk1, v0, v1 = (
        _lin16(mod, x).unflatten(-1, (block.num_heads, -1))
        for mod, x in ((block.to_qk, low0), (block.to_qk, low1), (block.to_v, low0), (block.to_v, low1))
    )
    qk0, qk1 = _ln16(block.qk_norm, qk0), _ln16(block.qk_norm, qk1)
    m0 = _lin16(block.to_out, _attention16(qk0, qk1, v1))
    m1 = _lin16(block.to_out, _attention16(qk1, qk0, v0))
    x0 = x0 + _ffn16(block.ffn, torch.cat([low0, _ln16(block.message_norm, m0)], -1))
    x1 = x1 + _ffn16(block.ffn, torch.cat([low1, _ln16(block.message_norm, m1)], -1))
    return x0, x1


def _top512(scores: torch.Tensor, k: int, scale: torch.Tensor | float) -> tuple[torch.Tensor, ...]:
    """`entmax15_top` in one kernel (`entmax_top`, same bits) up to `entmax_top.MAX_LEN` cells (descriptor size 724)."""
    if k == entmax_top.K and scores.shape[-1] <= entmax_top.MAX_LEN and isinstance(scale, torch.Tensor):
        return entmax_top.top512(scores, scale)
    return entmax15_top(scores, k, scale)


class Kernels(Portable):
    """Fuse the descriptor input normalization, capture repeated feature grids, ALIKED's score head per level.

    ALIKED (`fastforks.shared.aliked.lazy`) convolves its four feature levels with the score head's first 1 x 1
    convolution before upsampling them, the full-size 128-channel map is not formed: the score map up to float32
    rounding; its full-resolution block1, first level and score head run as two float32 kernels (`aliked_stem`).
    In float16 the matcher's linear layers (`vit_gemm`) and attention (`flash_hacc`) accumulate in float16,
    its q / k LayerNorms and rotary run fused (`ln_rope`, same bits), and the descriptor's ConvNeXt runs as
    `_Descriptor16`. The match head's sorted top-512 runs as one kernel (`entmax_top`, same bits).
    """

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the accelerated inference path on the model device."""
        super().__init__(ctx)
        descriptor = self.net.descriptor
        if self.net.amp == torch.float16:
            # the trunk reads the float32 weights (LayerScale folded in float32); dropping the backbone frees them
            dw_ln = "dw_conv" in ctx.card.kernel_libs_on(ctx.device)
            descriptor = _Descriptor16(descriptor, Trunk(descriptor.backbone, ctx.device, dw_ln=dw_ln))
            self.net.descriptor = descriptor
            # run only under float16 autocast, which recast their requires_grad=False fp32 weights on every call
            half_weights(descriptor, channels_last=False)
            half_weights(self.net.matcher.transformers, channels_last=False)
            for layer in self.net.matcher.transformers:
                override(layer.self_attn, _self16)
                override(layer.cross_attn, _cross16)
        else:
            override(descriptor, _descriptor_forward)
        lazy.install(self.net.extractor)
        if "aliked_stem" in ctx.card.kernel_libs_on(ctx.device):
            lazy.fuse_stem(self.net.extractor)
        self.net.matcher.head.top = _top512
        self.graphs = None
        if ctx.params.cuda_graphs:
            dense = CapturedModule(self.net.descriptor, pixels=2**21)
            self.net.set_submodule("descriptor", dense)
            self.graphs = dense.graphs

    def release_graphs(self) -> None:
        """Release captured activation buffers."""
        if self.graphs is not None:
            self.graphs.release()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(
        Portable, attrs=("net.descriptor",), methods=("net.matcher.decode", "net.extractor.detection_maps")
    )
}
