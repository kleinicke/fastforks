"""XFeat runners: weights -> extractor + matcher, and the portable forward pass.

Upstream `XFeat.detectAndCompute` per image (the image is bilinearly resized down to a multiple of 32, keypoints are
the heatmap maxima after a 5x5 NMS above `detection_threshold`, ranked by score, at most `max_keypoints`, mapped back
to the input pixels), then either upstream's mutual nearest neighbours of the descriptors (`match_xfeat`: no
similarity threshold; the score of a match is its cosine similarity) or LighterGlue (`match_lighterglue`: kornia's
LightGlue with XFeat's config = fastforks.shared.lightglue, match threshold 0.1). With `long_side > 0` each image is
first resized so its longest side is `long_side` (upstream LightGlue's resize; upstream XFeat does not resize).
Returns both keypoint sets, the index pairs of the matches and their scores. Float32.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks.kernels import dual_softmax, keypoint_nms
from fastforks.matching._runner import FeatureMatcher, Forward, ImageGeometry, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import CapturedModule
from fastforks.shared.lightglue import LightGlue, assignment, match_many, prepare, resize_long

from .net.model import BasicLayer, XFeatModel
from .net.xfeat import XFeat
from .params import LIGHTERGLUE, Params

if TYPE_CHECKING:
    from collections.abc import Generator

    from fastforks.matching._runner import Context


class Matcher(nn.Module):
    """XFeat + matcher: `[1, 3, H1, W1]`, `[1, 3, H2, W2]` in `[0, 1]` -> keypoints, index pairs, scores."""

    def __init__(self, params: Params) -> None:
        """Build the networks (no weights)."""
        super().__init__()
        self.params = params
        self.xfeat = XFeat(top_k=params.max_keypoints, detection_threshold=params.detection_threshold)
        self.matcher = LightGlue(features=None, **LIGHTERGLUE) if params.matcher == "lighterglue" else None

    def extract(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Upstream `detectAndCompute` at `long_side`: keypoints and `image_size` of that resized image."""
        p = self.params
        x = resize_long(image, p.long_side) if p.long_side > 0 else image
        d = self.xfeat.detectAndCompute(x)[0]
        return {
            "keypoints": d["keypoints"],
            "descriptors": d["descriptors"],
            "image_size": torch.tensor(x.shape[-1:-3:-1]),
        }

    describe = extract

    @staticmethod
    def to_input(kpts: torch.Tensor, size: torch.Tensor, image: torch.Tensor | ImageGeometry) -> torch.Tensor:
        """Keypoints of the resized image in input pixels (pixel centres at integers, as LightGlue's `extract`)."""
        h, w = image.shape[-2:]
        if (int(size[0]), int(size[1])) == (w, h):
            # Yielded results must not expose keypoints held for a later pair.
            return kpts.clone() if isinstance(image, ImageGeometry) else kpts
        scale = device_tensor([float(size[0]) / w, float(size[1]) / h], device=kpts.device, dtype=kpts.dtype)
        return (kpts + 0.5) / scale - 0.5

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """The pair's features and matches (batch 1)."""
        return self.match(image1, image2, self.extract(image1), self.extract(image2))

    def match(
        self,
        image1: torch.Tensor | ImageGeometry,
        image2: torch.Tensor | ImageGeometry,
        f1: dict[str, torch.Tensor],
        f2: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Match two extracted images and restore input coordinates."""
        if self.matcher is None:
            idx0, idx1 = self.xfeat.match(f1["descriptors"], f2["descriptors"], min_cossim=-1)
            pairs = torch.stack([idx0, idx1], dim=-1)
            scores = (f1["descriptors"][idx0] * f2["descriptors"][idx1]).sum(-1)
        else:
            dev = f1["keypoints"].device
            out = self.matcher(
                {
                    f"image{i}": {
                        "keypoints": f["keypoints"][None],
                        "descriptors": f["descriptors"][None],
                        "image_size": f["image_size"].to(dev)[None],
                    }
                    for i, f in enumerate((f1, f2))
                }
            )
            pairs, scores = out["matches"][0], out["scores"][0]
        k1 = self.to_input(f1["keypoints"], f1["image_size"], image1)
        k2 = self.to_input(f2["keypoints"], f2["image_size"], image2)
        return {"keypoints1": k1, "keypoints2": k2, "pairs": pairs, "scores": scores}


def load_matcher(ctx: Context, device: torch.device | str | None = None) -> Matcher:
    """The matcher with the variant's weights (file 0: XFeat, file 1: LighterGlue), eval, on `ctx.device`."""
    net = Matcher(ctx.params)
    load_strict(net.xfeat.net, ctx.state_dict(0), f"{ctx.variant.ref} checkpoint")
    if net.matcher is not None:  # upstream LighterGlue: drop the `matcher.` prefix, then LightGlue's renames
        sd = ctx.state_dict(1)  # also holds a training-time XFeat copy (`extractor.*`) upstream ignores (strict=False)
        net.matcher.load_weights(
            {k.replace("matcher.", ""): v for k, v in sd.items() if not k.startswith("extractor.")},
            f"{ctx.variant.ref} checkpoint",
        )
    # Folded BatchNorm changes the CUDA keypoint threshold decisions and the measured pose accuracy.
    return net.eval().requires_grad_(requires_grad=False).to(device or ctx.device)


@contextlib.contextmanager
def _ieee_fp32() -> Generator[None]:
    """Run cuDNN convolutions and cuBLAS GEMMs at IEEE FP32 in the block (PyTorch's default: TF32 convolutions)."""
    cudnn_tf32, cublas_tf32 = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = cudnn_tf32, cublas_tf32


@contextlib.contextmanager
def _matcher_matmul(*, integrated: bool) -> Generator[None]:
    """Use TF32 for LighterGlue on integrated GPUs. Desktop TF32 can change assignments beyond tolerance."""
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = integrated
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before


class Portable(FeatureMatcher):
    """Plain PyTorch, float32 (IEEE: XFeat's score threshold changes keypoint membership at TF32 precision)."""

    Params = Params
    ieee = True  # the call runs in `_ieee_fp32` (CUDA float32 recall 0.9969 with TF32, golden floor 0.999)

    def __init__(self, ctx: Context) -> None:
        """Build the networks."""
        super().__init__(ctx)
        self.net = load_matcher(ctx)
        if torch.device(ctx.device).type == "cuda" and self.net.matcher is not None:
            self.net.matcher.assignment = assignment.buffered

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Keypoints of both images, the index pairs of their matches and the match scores."""
        with _ieee_fp32() if self.ieee else contextlib.nullcontext():
            return self.net(image1, image2)

    def describe(self, image: torch.Tensor) -> tuple[ImageGeometry, Any]:
        """Use the same precision as a standalone pair for each extraction."""
        with _ieee_fp32() if self.ieee else contextlib.nullcontext():
            return super().describe(image)

    def match(self, image1: torch.Tensor, image2: torch.Tensor, described: tuple[Any, Any]) -> dict[str, torch.Tensor]:
        """Match cached features under the standalone pair's precision settings."""
        with _ieee_fp32() if self.ieee else contextlib.nullcontext():
            return super().match(image1, image2, described)

    def module(self) -> torch.nn.Module:
        """Extractor and matcher (data-dependent keypoint counts: compiles with graph breaks, does not export)."""
        return Forward(self.net, lambda net, image1, image2: net(image1, image2))


def _conv_step(conv: nn.Conv2d, wide: int) -> tuple[int, torch.Tensor, nn.Conv2d]:
    """How `_dense` runs `conv` at IEEE FP32: cuDNN, im2col + GEMM (3 x 3 from `wide` channels), or a GEMM (1 x 1)."""
    plain = conv.stride == conv.dilation == (1, 1) and conv.groups == 1
    if plain and conv.kernel_size == (1, 1) and conv.padding == (0, 0):
        return _GEMM, conv.weight.reshape(conv.out_channels, -1), conv
    # cuDNN's heuristic picks 0.15-1.2 ms FP32 algorithms with 29-217 MB workspace for these 3 x 3 convolutions;
    # im2col + an FP32 GEMM is 2-7x faster and closer to FP64. Below 64 channels
    # the im2col buffer outgrows cuDNN's direct kernels at high resolution. Jetson Orin (768 x 1024): cuDNN's FP32
    # Winograd runs the 64-channel ones 3x faster at the same error against FP64 (1/8 scale 0.53 vs 1.56 ms), but
    # picks FFT for the 128-channel ones (2.67 vs 0.34 ms).
    if plain and conv.kernel_size == (3, 3) and conv.padding == (1, 1) and conv.in_channels >= wide:
        return _UNFOLD, conv.weight.reshape(conv.out_channels, -1), conv
    return _CUDNN, conv.weight, conv


_CUDNN, _GEMM, _UNFOLD = range(3)
_Step = tuple[tuple[int, torch.Tensor, nn.Conv2d], BasicLayer | None, bool]


def _steps(block: nn.Sequential, wide: int) -> list[_Step]:
    """(convolution, its BasicLayer for BatchNorm + ReLU, sigmoid) per layer of one XFeat block."""
    out: list[_Step] = []
    for layer in block:
        if isinstance(layer, BasicLayer):
            conv, bn = cast("nn.Conv2d", layer.layer[0]), cast("nn.BatchNorm2d", layer.layer[1])
            if bn.running_var is None:
                msg = "XFeat requires running batch statistics"
                raise ValueError(msg)
            layer.register_buffer("invstd", (bn.running_var + bn.eps).sqrt().reciprocal(), persistent=False)
            out.append((_conv_step(conv, wide), layer, False))
        elif isinstance(layer, nn.Conv2d):
            out.append((_conv_step(layer, wide), None, False))
        elif isinstance(layer, nn.Sigmoid):
            out.append((*out.pop()[:2], True))
        elif not isinstance(layer, nn.AvgPool2d):
            msg = f"XFeat kernels: unexpected layer {type(layer).__name__}"
            raise TypeError(msg)
    return out


def _run(steps: list[_Step], x: torch.Tensor, bn_relu: keypoint_nms.BnRelu) -> torch.Tensor:
    for (kind, weight, conv), layer, sigmoid in steps:
        b, _, h, w = x.shape
        if kind == _CUDNN:
            x = F.conv2d(x, weight, conv.bias, conv.stride, conv.padding)
        else:
            cols = F.unfold(x, 3, padding=1) if kind == _UNFOLD else x.reshape(b, -1, h * w)
            x = (torch.mm(weight, cols[0]) if b == 1 else torch.matmul(weight, cols)).view(b, -1, h, w)
            if conv.bias is not None:
                x = x.add_(conv.bias.view(-1, 1, 1))
        if layer is not None:
            bn = cast("nn.BatchNorm2d", layer.layer[1])
            if bn.running_mean is None or not bn_relu(x, bn.running_mean, cast("torch.Tensor", layer.invstd)):
                x = torch.relu_(bn(x))
        if sigmoid:
            x = torch.sigmoid(x)
    return x


def _dense(net: XFeatModel, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`XFeatModel.forward` with every convolution at IEEE FP32 and BatchNorm + ReLU fused, in few host calls."""
    # XFeat's score threshold changes keypoint membership at TF32 convolution precision.
    steps = cast("dict[str, list[_Step]]", net.steps)
    f = cast("keypoint_nms.BnRelu", net.bn_relu)
    with _ieee_fp32():
        x = x.mean(dim=1, keepdim=True)
        # One-channel InstanceNorm: PyTorch reduces each plane in one block (0.24 ms at 768 x 1024), var_mean in many.
        var, mean = torch.var_mean(x, dim=(-2, -1), keepdim=True, correction=0)
        x = (x - mean) * (var + net.norm.eps).sqrt().reciprocal()
        x1 = _run(steps["block1"], x, f)
        x2 = _run(steps["block2"], x1.add_(_run(steps["skip1"], net.skip1[0](x), f)), f)
        del x1
        x3 = _run(steps["block3"], x2, f)
        del x2
        x4 = _run(steps["block4"], x3, f)
        x5 = _run(steps["block5"], x4, f)
        size = x3.shape[-2:]
        fused = x3.add_(F.interpolate(x4, size, mode="bilinear")).add_(F.interpolate(x5, size, mode="bilinear"))
        del x3, x4, x5
        feats = _run(steps["block_fusion"], fused, f)
        del fused
        heatmap = _run(steps["heatmap_head"], feats, f)
        keypoints = _run(steps["keypoint_head"], net._unfold2d(x, ws=8), f)  # noqa: SLF001 - upstream helper
    return feats, keypoints, heatmap


def _maxima(_extractor: XFeat, x: torch.Tensor, threshold: float = 0.05, kernel_size: int = 5) -> torch.Tensor:
    peaks = keypoint_nms.maxima(x, threshold, kernel_size // 2)
    positions = [plane[0].nonzero().flip(-1) for plane in peaks]
    return nn.utils.rnn.pad_sequence(positions, batch_first=True)


def _packed_matcher(net: Any, data: dict[str, dict[str, torch.Tensor]]) -> dict[str, list[torch.Tensor]]:  # noqa: ANN401
    """LighterGlue with both images' keypoints in one forward: half the launches."""
    out = match_many(net, [(data["image0"], data["image1"])], net.packed)[0]
    return {"matches": [out["matches"]], "scores": [out["scores"]]}


class Kernels(Portable):
    """IEEE FP32 dense extractor with fused BatchNorm + ReLU (from a CUDA graph), fused threshold + maxima."""

    module = Runner.module
    ieee = False  # `_dense` controls extractor precision independently of the matcher

    def __init__(self, ctx: Context) -> None:
        """Keep descriptors and scores in the original float32 precision."""
        super().__init__(ctx)
        extractor = self.net.xfeat
        net = extractor.net
        blocks = "skip1 block1 block2 block3 block4 block5 block_fusion heatmap_head keypoint_head"
        dev = torch.device(ctx.device)
        self.integrated = dev.type == "cuda" and bool(torch.cuda.get_device_properties(dev).is_integrated)
        wide = 128 if self.integrated else 64
        net.steps = {name: _steps(getattr(net, name), wide) for name in blocks.split()}
        net.bn_relu = keypoint_nms.BnRelu(ctx.device)
        override(net, _dense)
        dense = CapturedModule(net, pixels=2**19)
        extractor.set_submodule("net", dense)
        self.graphs = dense.graphs
        override(extractor, _maxima, name="NMS")
        if self.net.matcher is not None and dev.type == "cuda" and dual_softmax.has_assignment(dev):
            # LighterGlue's head in two passes over the similarity matrix (`shared.lightglue.assignment`)
            self.net.matcher.assignment = assignment.fused
        if self.net.matcher is not None:
            self.net.matcher.packed = prepare(self.net.matcher)
            override(self.net.matcher, _packed_matcher)

    def release_graphs(self) -> None:
        """Release captured extractor graphs."""
        self.graphs.release()

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Use the same LighterGlue precision for standalone and cached pairs."""
        with _matcher_matmul(integrated=self.integrated) if self.net.matcher is not None else contextlib.nullcontext():
            return self.net(image1, image2)

    def match(self, image1: torch.Tensor, image2: torch.Tensor, described: tuple[Any, Any]) -> dict[str, torch.Tensor]:
        """Apply the standalone matcher precision to cached features."""
        with _matcher_matmul(integrated=self.integrated) if self.net.matcher is not None else contextlib.nullcontext():
            return super(Portable, self).match(image1, image2, described)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=("net.xfeat.net",))}
