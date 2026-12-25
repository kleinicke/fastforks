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
from fastforks._core.half import half_weights
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks.kernels import dual_softmax, keypoint_nms
from fastforks.kernels.cudnn_hacc import module_conv, route_convs
from fastforks.matching._runner import FeatureMatcher, Forward, ImageGeometry, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_batchnorms
from fastforks.shared.cuda_graphs import CapturedModule
from fastforks.shared.lightglue import LightGlue, assignment, match_many, prepare, resize_long

from .net.xfeat import XFeat
from .params import LIGHTERGLUE, Params

if TYPE_CHECKING:
    from collections.abc import Generator

    from fastforks.matching._runner import Context

    from .net.model import XFeatModel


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


def _dense(net: XFeatModel, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`XFeatModel.forward` with fp16 convolutions; the input's norm, the keypoint head and the outputs in fp32."""
    x = x.mean(dim=1, keepdim=True)
    # One-channel InstanceNorm: PyTorch reduces each plane in one block (0.24 ms at 768 x 1024), var_mean in many.
    var, mean = torch.var_mean(x, dim=(-2, -1), keepdim=True, correction=0)
    x = (x - mean) * (var + net.norm.eps).sqrt().reciprocal()
    with _ieee_fp32():  # it finds the keypoints: some change sides of the threshold in fp16
        keypoints = net.keypoint_head(net._unfold2d(x, ws=8))  # noqa: SLF001 - upstream helper
    x = x.half()
    pool, skip = net.skip1
    x2 = net.block2(module_conv(cast("nn.Conv2d", skip), pool(x), res=net.block1(x)))
    x3 = net.block3(x2)
    x4 = net.block4(x3)
    x5 = net.block5(x4)
    size = x3.shape[-2:]
    fused = x3 + F.interpolate(x4, size, mode="bilinear") + F.interpolate(x5, size, mode="bilinear")
    del x2, x3, x4, x5
    feats = net.block_fusion(fused)
    heatmap = net.heatmap_head[:-1](feats).float().sigmoid()
    return feats.float().contiguous(), keypoints, heatmap.contiguous()


def _maxima(_extractor: XFeat, x: torch.Tensor, threshold: float = 0.05, kernel_size: int = 5) -> torch.Tensor:
    peaks = keypoint_nms.maxima(x, threshold, kernel_size // 2)
    positions = [plane[0].nonzero().flip(-1) for plane in peaks]
    return nn.utils.rnn.pad_sequence(positions, batch_first=True)


def _mutual(
    _extractor: XFeat, feats1: torch.Tensor, feats2: torch.Tensor, min_cossim: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """`XFeat.match` (without a similarity threshold): one product, its row and column maxima in one pass."""
    del min_cossim
    if not len(feats1) or not len(feats2):  # no keypoints on a blank image
        empty = torch.empty(0, dtype=torch.long, device=feats1.device)
        return empty, empty
    return dual_softmax.mutual_maxima(feats1 @ feats2.t())


def _packed_matcher(net: Any, data: dict[str, dict[str, torch.Tensor]]) -> dict[str, list[torch.Tensor]]:  # noqa: ANN401
    """LighterGlue with both images' keypoints in one forward: half the launches."""
    out = match_many(net, [(data["image0"], data["image1"])], net.packed)[0]
    return {"matches": [out["matches"]], "scores": [out["scores"]]}


class Kernels(Portable):
    """float16 extractor on fused convolutions (from a CUDA graph), fused threshold + maxima, float32 matcher."""

    module = Runner.module
    ieee = False  # the extractor runs in fp16, the matcher in `_matcher_matmul`

    def __init__(self, ctx: Context) -> None:
        """Fold the extractor's BatchNorms, route its convolutions, pack the matcher."""
        super().__init__(ctx)
        extractor = self.net.xfeat
        net = extractor.net
        dev = torch.device(ctx.device)
        self.integrated = dev.type == "cuda" and bool(torch.cuda.get_device_properties(dev).is_integrated)
        body = nn.ModuleList(m for name, m in net.named_children() if name != "keypoint_head")
        fold_batchnorms(body)
        half_weights(body)
        route_convs(body.modules(), exact=True)
        override(net, _dense)
        dense = CapturedModule(net, pixels=2**19)
        extractor.set_submodule("net", dense)
        self.graphs = dense.graphs
        override(extractor, _maxima, name="NMS")
        if self.net.matcher is None:
            override(extractor, _mutual, "match")
        else:
            # LighterGlue's head in two passes over the similarity matrix (`shared.lightglue.assignment`)
            self.net.matcher.assignment = assignment.fused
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
