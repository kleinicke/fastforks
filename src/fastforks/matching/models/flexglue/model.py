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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.half import half_weights
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks.kernels import image_normalize
from fastforks.matching._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.aliked import ALIKED, lazy
from fastforks.shared.cuda_graphs import CapturedModule
from fastforks.shared.deform_conv import modulated_deform_conv
from fastforks.shared.lightglue import resize_long

from .net.descriptor import Descriptor
from .net.flexglue import FlexGlueNet, inside, mutual_nn, sq_dist_gemm

if TYPE_CHECKING:
    from fastforks.matching._runner import Context

ALIKED_THRESHOLD = 0.2  # fixed: upstream ALIKED `detection_threshold` (LightGlue extractor default)
ALIKED_NMS = 2  # fixed: upstream ALIKED `nms_radius`
STRIDE = 8  # fixed: upstream `FlexGlue.stride`, descriptor input pixels per feature cell
HEAD = "matcher.heads.9."  # fixed: the last layer's head (9 layers), the one sparse matching reads


@dataclass(frozen=True)
class Params:
    """Variant parameters and load options."""

    threshold: float  # confidence (geometric mean of both directions) a match needs (upstream 0.1)
    max_distance_px: float  # mean distance of both predictions to their keypoints, descriptor input pixels (3.0)
    max_keypoints: int  # ALIKED keypoints per image (upstream README 2048)
    long_side: int  # ALIKED's image: long side (LightGlue extractor resize 1024), aspect kept; 0 = input size
    size: int  # the descriptor's image: side of the square (upstream 512)
    cuda_graphs: bool  # replay the descriptor on repeated sizes in kernels mode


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
        self, image1: torch.Tensor, image2: torch.Tensor, d1: Described, d2: Described
    ) -> dict[str, torch.Tensor]:
        """The pair's matches from both images' `describe` results."""
        (k0, f0), (k1, f1) = d1, d2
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
    net.eval().requires_grad_(requires_grad=False).to(ctx.device)
    if dense:
        net.descriptor.to(memory_format=torch.channels_last)
    net.amp = None if ctx.dtype == "float32" else ctx.torch_dtype
    return net


class Portable(Runner):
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

    def describe(self, image: torch.Tensor) -> Described:
        """Keypoints and dense features of one image: the per-image stage."""
        return self.net.describe(image)

    def match(self, image1: torch.Tensor, image2: torch.Tensor, described: tuple[Described, Described]) -> dict:
        """`__call__` with the two images' `describe` results."""
        return self.net.match(image1, image2, *described)

    def module(self) -> torch.nn.Module:
        """Extractor, descriptor and matcher (data-dependent match counts: compiles with graph breaks, no export)."""
        return Forward(self.net, lambda net, image1, image2: net(image1, image2))


def _descriptor_forward(descriptor: Descriptor, image: torch.Tensor) -> torch.Tensor:
    x = image_normalize.normalize(image, descriptor.mean, descriptor.std).contiguous(memory_format=torch.channels_last)
    return descriptor.head(descriptor.backbone(x)).contiguous()


class Kernels(Portable):
    """Fuse the descriptor input normalization, capture repeated feature grids, ALIKED's score head per level.

    ALIKED (`fastforks.shared.aliked.lazy`) convolves its four feature levels with the score head's first 1 x 1
    convolution before upsampling them, the full-size 128-channel map is not formed: the score map up to float32
    rounding.
    """

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the accelerated inference path on the model device."""
        super().__init__(ctx)
        descriptor = self.net.descriptor
        if self.net.amp == torch.float16:
            # run only under float16 autocast, which recast their requires_grad=False fp32 weights on every call
            half_weights(descriptor, channels_last=False)
            half_weights(self.net.matcher.transformers, channels_last=False)
        override(descriptor, _descriptor_forward)
        lazy.install(self.net.extractor)
        self.graphs = None
        if ctx.params.cuda_graphs:
            dense = CapturedModule(self.net.descriptor, pixels=2**21)
            self.net.set_submodule("descriptor", dense)
            self.graphs = dense.graphs

    def release_graphs(self) -> None:
        """Release captured activation buffers."""
        if self.graphs is not None:
            self.graphs.release()


class _MlxKeypoints(nn.Module):
    """ALIKED's keypoints from `fastforks.shared.aliked.mlx` (in MLX operations, no descriptors), as the extractor."""

    def __init__(self, extractor: ALIKED) -> None:
        """Copy `extractor`'s weights to MLX."""
        super().__init__()
        from fastforks.shared.aliked.mlx import MlxAliked  # noqa: PLC0415 - imports mlx

        self.aliked = MlxAliked(extractor)

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """`ALIKED.forward`'s keypoints `[1, N, 2]` (pixels) of `data["image"]`, a CPU tensor."""
        from fastforks._core.mlx import to_mx  # noqa: PLC0415 - imports mlx

        kpts, _ = self.aliked(self.aliked.maps(to_mx(data["image"].float())))
        return {"keypoints": torch.from_numpy(kpts)[None]}


class _MlxPortable(Portable):
    """`Portable` for MLX: ALIKED's keypoints, the descriptor, the transformer and the match head in MLX operations.

    `describe` queues the ConvNeXt on the squashed image and ALIKED's maps, then reads the keypoints on the host (the
    features stay on MLX); `match` runs the nine layers, the head and the mutual nearest neighbours
    (`mlx_net.MlxFlexGlue`) and returns CPU tensors. ALIKED is float32 in either dtype.
    """

    def __init__(self, ctx: Context) -> None:
        """Load ALIKED; FlexGlue's own weights come from the conversion cache."""
        super(Portable, self).__init__(ctx)  # not `Portable.__init__`: no torch descriptor / matcher
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.net = load_matcher(ctx, dense=False)
        self._keypoints = _MlxKeypoints(self.net.extractor)
        self.net.extractor = self._keypoints  # ty: ignore[invalid-assignment] - ALIKED's MLX stand-in
        self._glue = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.MlxFlexGlue(sd, getattr(mx, ctx.dtype)),
            real=lambda: split_checkpoint(ctx.state_dict(0)),
            skeleton=lambda: split_checkpoint(ctx.state_dict(0)),  # the memory-mapped checkpoint (shapes only)
            sources=mlx_net.SOURCES,
        )

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Keypoints of both images, the index pairs of their matches and the match scores (CPU tensors)."""
        return self.match(image1, image2, (self.describe(image1), self.describe(image2)))

    def describe(self, image: torch.Tensor) -> tuple[np.ndarray, Any]:  # ty: ignore[invalid-method-override] - host keypoints
        """Keypoints `[N, 2]` (input pixels, corner origin) and the descriptor's `[1, h, w, 256]` MLX features."""
        from fastforks._core.mlx import mx, to_mx  # noqa: PLC0415 - imports mlx

        p = self.net.params
        image = image.float()
        h, w = image.shape[-2:]
        x = resize_long(image, p.long_side) if p.long_side > 0 else image
        scale = np.array([x.shape[-1] / w, x.shape[-2] / h], np.float32)
        aliked = self._keypoints.aliked
        maps = aliked.maps(to_mx(x))  # queued: the ConvNeXt runs while the host reads the keypoints
        sq = F.interpolate(image, (p.size, p.size), mode="bilinear", align_corners=False)
        features = self._glue.descriptor(to_mx(sq).transpose(0, 2, 3, 1))
        mx.async_eval(features)
        kpts, _ = aliked(maps)
        return (kpts.astype(np.float32) + np.float32(0.5)) / scale, features

    def match(  # ty: ignore[invalid-method-override] - MLX features
        self, image1: torch.Tensor, image2: torch.Tensor, described: tuple[tuple[np.ndarray, Any], ...]
    ) -> dict[str, torch.Tensor]:
        """`__call__` with the two images' `describe` results."""
        (k0, f0), (k1, f1) = described
        p = self.net.params
        sizes = [np.array([im.shape[-1], im.shape[-2]], np.float32) for im in (image1, image2)]
        cf = self._glue.decode(f0, f1)
        pairs, scores = self._glue.match(
            cf, [f.shape[1:3] for f in (f0, f1)], (k0, k1), sizes, p.threshold, p.max_distance_px, STRIDE
        )
        return {
            "keypoints1": torch.from_numpy(k0 - 0.5),
            "keypoints2": torch.from_numpy(k1 - 0.5),
            "pairs": torch.from_numpy(pairs),
            "scores": torch.from_numpy(scores),
        }


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": _MlxPortable,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(
        Portable, attrs=("net.descriptor",), methods=("net.matcher.decode", "net.extractor.detection_maps")
    )
}
