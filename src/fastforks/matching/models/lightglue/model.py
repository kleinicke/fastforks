"""LightGlue runners: weights -> extractor + matcher, and the portable forward pass.

Upstream `match_pair` with `extractor.extract`: each image is resized so its longest side is `long_side` (kornia
`resize`: Gaussian blur before downscaling, then bilinear), features are detected there (ALIKED: score threshold, at
most `max_keypoints` by score; DISK: NMS 5, the best `max_keypoints` heatmap maxima), their keypoints are mapped back
to the input image (pixel centres at integers) and LightGlue matches them with upstream's defaults (adaptive depth and
width, match threshold 0.1). Returns both keypoint sets, the index pairs of the matches and their scores.

The LightGlue attention runs in float16 on CUDA, as upstream's (`flash=True`: SDPA on half q, k, v); the rest is
float32. `dtype="float16"` (CUDA, not the default) also runs the extractor's dense network (ALIKED's encoder and
aggregation, DISK's U-Net) under float16 autocast; detection, sub-pixel refinement, descriptors and the matcher stay
as in float32 (ALIKED 18.2 -> 14.5 ms, DISK 48.7 -> 38.1 ms per 1024 px image on an RTX 5060 Ti; DISK keypoints
99.5 % identical, ALIKED 99.8 % within 0.5 px).
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.mlx_cast import float32_call, to_float32, to_run_dtype
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks.matching._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.aliked import ALIKED, lazy
from fastforks.shared.deform_conv import modulated_deform_conv
from fastforks.shared.lightglue import LightGlue, assignment, match_many, prepare, resize_long

from .net.disk import DISK
from .params import ALIKED_NMS as _ALIKED_NMS
from .params import DISK_NMS as _DISK_NMS
from .params import Params

if TYPE_CHECKING:
    from fastforks.matching._runner import Context
    from fastforks.shared.cuda_graphs import GraphCache
    from fastforks.shared.lightglue.batched import Weights


class Matcher(nn.Module):
    """Extractor + LightGlue: `[1, 3, H1, W1]`, `[1, 3, H2, W2]` in `[0, 1]` -> keypoints, index pairs, scores."""

    def __init__(self, params: Params, *, extractor: bool = True) -> None:
        """Build the networks (no weights); `extractor=False`: LightGlue only (the MLX runner has its own extractor)."""
        super().__init__()
        self.params = params
        p = params
        if not extractor:
            self.extractor = nn.Identity()
        elif p.extractor == "aliked":
            self.extractor = ALIKED(
                modulated_deform_conv,
                model_name="aliked-n16",
                max_num_keypoints=p.max_keypoints,
                detection_threshold=p.detection_threshold,
                nms_radius=_ALIKED_NMS,
            )
        else:
            self.extractor = DISK(desc_dim=128)
        self.matcher = LightGlue(features=p.extractor)

    def extract(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Upstream `Extractor.extract`: features at `long_side`, keypoints in input pixels."""
        p = self.params
        h, w = image.shape[-2:]
        x = resize_long(image, p.long_side) if p.long_side > 0 else image
        scale = device_tensor([x.shape[-1] / w, x.shape[-2] / h], device=x.device, dtype=x.dtype)
        if p.extractor == "aliked":
            feats = self.extractor({"image": x})
            kpts, desc = feats["keypoints"], feats["descriptors"]
        else:
            ((kp, _, desc),) = self.extractor(
                x,
                n=p.max_keypoints,
                window_size=_DISK_NMS,
                score_threshold=p.detection_threshold,
                pad_if_not_divisible=True,
            )
            kpts, desc = kp[None].to(x), desc[None]
        return {
            "keypoints": (kpts + 0.5) / scale - 0.5,
            "descriptors": desc.contiguous(),
            "image_size": device_tensor([[w, h]], device=x.device, dtype=x.dtype),
        }

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """The pair's features and matches (batch 1)."""
        return self.match(self.extract(image1), self.extract(image2))

    def match(self, f1: dict[str, torch.Tensor], f2: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """LightGlue on the two images' `extract` results."""
        out = self.matcher({"image0": f1, "image1": f2})
        return {
            "keypoints1": f1["keypoints"][0],
            "keypoints2": f2["keypoints"][0],
            "pairs": out["matches"][0],
            "scores": out["scores"][0],
        }


def extractor_state(ctx: Context) -> dict[str, torch.Tensor]:
    """The variant's extractor checkpoint (file 1)."""
    return ctx.state_dict(1, key="extractor" if ctx.params.extractor == "disk" else None)


def load_matcher(ctx: Context, *, extractor: bool = True) -> Matcher:
    """The matcher with the variant's weights (file 0: LightGlue, file 1: the extractor), eval, on `ctx.device`."""
    net = Matcher(ctx.params, extractor=extractor)
    net.matcher.load_weights(ctx.state_dict(0), f"{ctx.variant.ref} checkpoint")
    if extractor:
        load_strict(net.extractor, extractor_state(ctx), f"{ctx.variant.ref} checkpoint")
    net = net.eval().requires_grad_(requires_grad=False).to(ctx.device)
    if isinstance(net.extractor, ALIKED | DISK) and ctx.torch_dtype == torch.float16:
        net.extractor.fp16 = True
        if ctx.params.extractor == "aliked":  # channels-last convs: 15.5 -> 14.5 ms (DISK: no gain)
            net.extractor.to(memory_format=torch.channels_last)
    return net


class Portable(Runner):
    """Plain PyTorch, float32 (LightGlue's attention in float16 on CUDA, as upstream); float16: extractor autocast."""

    Params = Params
    dtypes = ("float32", "float16")
    with_extractor = True  # False: the runner brings its own extractor (MLX DISK)
    packed_half = False  # the packed matcher's GEMMs on float16 operands (`fastforks.shared.lightglue.prepare`)
    packed_fused = False  # its elementwise steps in `lightglue_ops` kernels
    packed_hacc = False  # its GEMMs and attention with float16 accumulation (`vit_gemm`, `flash_hacc`)
    _packed: Weights | None = None

    def __init__(self, ctx: Context) -> None:
        """Build the networks."""
        super().__init__(ctx)
        self.net = load_matcher(ctx, extractor=self.with_extractor)
        self.matches_many = ctx.params.pack_pairs
        if torch.device(ctx.device).type == "cuda":
            self.net.matcher.assignment = assignment.buffered

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Keypoints of both images, the index pairs of their matches and the match scores."""
        return self.net(image1, image2)

    match_reads_images = False

    def describe(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The image's keypoints and descriptors: the per-image stage."""
        return self.net.extract(image)

    def match(self, image1: torch.Tensor, image2: torch.Tensor, described: tuple[Any, Any]) -> dict[str, torch.Tensor]:
        """`__call__` with the two images' `describe` results (the images are not read again)."""
        del image1, image2
        out = self.net.match(*described)
        # Keep the caller's keypoints independent of cached descriptors used in later pairs.
        for key in ("keypoints1", "keypoints2"):
            out[key] = out[key].clone()
        return out

    def packed_weights(self) -> Weights:
        """The matcher's weights for `match_many`, prepared on first use."""
        if self._packed is None:
            self._packed = prepare(
                self.net.matcher, half=self.packed_half, fused=self.packed_fused, hacc=self.packed_hacc
            )
        return self._packed

    @host
    def match_many(self, described: list[tuple[Any, Any]]) -> list[dict[str, torch.Tensor]]:
        """`match` of many pairs in one packed LightGlue forward (`fastforks.shared.lightglue.match_many`)."""
        outs = match_many(self.net.matcher, described, self.packed_weights())
        return [
            {
                "keypoints1": f1["keypoints"][0].clone(),
                "keypoints2": f2["keypoints"][0].clone(),
                "pairs": o["matches"],
                "scores": o["scores"],
            }
            for (f1, f2), o in zip(described, outs, strict=True)
        ]

    def module(self) -> torch.nn.Module:
        """The extractor and matcher (data-dependent keypoint counts: compiles with graph breaks, does not export)."""
        return Forward(self.net, lambda net, image1, image2: net(image1, image2))


class Kernels(Portable):
    """Portable with DISK's U-Net on fp16 NHWC `conv_ep` convolutions; ALIKED's dense network in fp16.

    On CUDA, LightGlue runs as the packed forward (`match_many`, also for one pair) with float16 GEMM operands and
    float32 accumulation; the rotary split, the FFN's LayerNorm + GELU and the residual adds run in `lightglue_ops`
    kernels (the PyTorch ops' bits on the same GEMM products; the GEMMs run without their bias epilogue). In float16
    (the default) the GEMMs accumulate in float16 (`vit_gemm`, with the bias and the rotary encoding in the epilogue)
    and the attention multiplies P V with float16 accumulation (`flash_hacc`), on the float32 residual stream.

    ALIKED's feature extractor replays from a CUDA graph per input size (`cuda_graphs`). Scoring and NMS run
    outside the graph to reduce the memory its pool retains. The full-size descriptor map is not formed
    (`fastforks.shared.aliked.lazy`: the score head per feature level, the descriptors from the pixels SDDH reads,
    read by `aliked_sddh` kernels). block1, its pool, the first level and the score head run in `aliked_stem`
    kernels outside the graph; the deformable convolutions of block3 and block4 in `deform_conv` kernels. The graph's
    static outputs are handed to the keypoint selection and descriptors without a copy, so one extraction runs at a
    time (`_extract_lock`) and none of its outputs is a view of them.
    """

    def __init__(self, ctx: Context) -> None:
        """Build the networks and switch the extractor to its kernels path."""
        super().__init__(ctx)
        self.graphs: GraphCache | None = None
        self.packed_half = torch.device(ctx.device).type == "cuda"
        libs = ctx.card.kernel_libs_on(ctx.device)
        self.packed_fused = self.packed_half and "lightglue_ops" in libs
        self.packed_hacc = (
            self.packed_fused and ctx.torch_dtype == torch.float16 and {"vit_gemm", "flash_hacc"} <= set(libs)
        )
        if ctx.params.extractor == "disk":
            from .kernels.inference import prepare_disk  # noqa: PLC0415 - needs the kernel libraries

            disk = self.net.extractor
            assert isinstance(disk, DISK)  # noqa: S101 - narrows the union for the type checker
            disk.fp16 = False
            prepare_disk(disk, ctx.device)
        elif torch.device(ctx.device).type == "cuda":
            aliked = self.net.extractor
            assert isinstance(aliked, ALIKED)  # noqa: S101 - narrows the union for the type checker
            lazy.install(aliked)
            if "aliked_stem" in libs:
                lazy.fuse_stem(aliked)
            if "aliked_sddh" in libs:
                lazy.fuse_describe(aliked)
            if "deform_conv" in libs:
                lazy.fuse_deform(aliked)
            if ctx.params.cuda_graphs:
                self.graphs = lazy.graph_maps(aliked)
                self._extract_lock = threading.Lock()

    def describe(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """`Portable.describe`, one at a time while the dense maps' graph outputs are read without a copy."""
        if self.graphs is None:
            return super().describe(image)
        with self._extract_lock:
            return super().describe(image)

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """`Portable.__call__` through `describe`."""
        return self.match(image1, image2, (self.describe(image1), self.describe(image2)))

    def match(self, image1: torch.Tensor, image2: torch.Tensor, described: tuple[Any, Any]) -> dict[str, torch.Tensor]:
        """`Portable.match`; on CUDA the packed forward of the one pair."""
        if not self.packed_half:
            return super().match(image1, image2, described)
        return self.match_many([described])[0]

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        if self.graphs is not None:
            self.graphs.release()

    def module(self) -> torch.nn.Module:
        """No exportable module: the extractor runs kernel launches."""
        return Runner.module(self)


class _SplitHead(nn.Module):
    """DISK's U-Net for the MLX graph: `(heatmap, descriptors)` from a last conv split in two.

    The last 5 x 5 conv (80 -> 128 descriptors + 1 heatmap at full resolution) is four fifths of the U-Net's
    arithmetic, and 129 outputs run on MLX's GEMM padded to 192. Split, the descriptors are an unpadded 128-output
    conv in the run dtype and the heatmap a 1-output conv in float32. Everything before (the heatmap's inputs) stays
    float32 in a float16 replay: a float16 U-Net moves 0.8 % of the heatmap's maxima (recall 0.9917 on the golden
    pair), float16-rounded weights alone 0.07 %.
    """

    def __init__(self, unet: nn.Module) -> None:
        """Wrap `unet` (`net.disk.Unet`)."""
        super().__init__()
        self.unet = unet

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Float32 heatmap `[B, 1, H, W]` and run-dtype dense descriptors `[B, 128, H, W]`."""
        path_down, path_up = cast("nn.ModuleList", self.unet.path_down), cast("nn.ModuleList", self.unet.path_up)
        feats = [image]
        for layer in path_down:
            feats.append(float32_call(layer, feats[-1]))
        bottom, skips = feats[-1], feats[-2::-1]
        for layer, skip in zip(path_up[:-1], skips, strict=False):
            bottom = float32_call(layer, bottom, skip)
        last: Any = path_up[-1]  # net.disk's last up block: `conv` (a 4-module sequence) and `upsample`
        norm, gate, _, conv = last.conv
        x = float32_call(gate, norm(torch.cat([last.upsample(bottom), skips[len(path_up) - 1]], 1)))
        n = conv.out_channels - 1
        heat = F.conv2d(to_float32(x), to_float32(conv.weight)[n:], to_float32(conv.bias)[n:], padding="same")
        desc = F.conv2d(to_run_dtype(x, conv.weight.dtype), conv.weight[:n], conv.bias[:n], padding="same")
        return heat, desc


class _GraphDisk(Portable):
    """`Portable` with DISK's U-Net behind `_SplitHead` (serves the graph switch)."""

    def __init__(self, ctx: Context) -> None:
        """Build the networks and wrap the U-Net."""
        super().__init__(ctx)
        self.net.extractor.unet = _SplitHead(cast("nn.Module", self.net.extractor.unet))


_GRAPH = {
    "disk": mlx_wrap.port(_GraphDisk, attrs=("net.extractor.unet",), fp32_inputs=("image",)),
    "aliked": mlx_wrap.port(
        Portable, attrs=(), methods=("net.extractor.detection_maps",), release=True, fp32_inputs=("image",)
    ),
}


class _GraphRunner(Portable):
    """The extractor's fixed-shape dense part as an exported graph, the rest eager on the CPU (graph switch)."""

    def __new__(cls, ctx: Context) -> Runner:
        return cast("Runner", _GRAPH[ctx.params.extractor](ctx))


# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
RUNNERS = {"portable": Portable, "kernels": Kernels}
GRAPH_RUNNERS = {"portable_mlx": _GraphRunner}
