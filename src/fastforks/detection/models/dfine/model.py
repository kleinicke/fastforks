"""D-FINE runner: weights -> network, and the portable inference pass.

Follows the official deploy script (`references/deploy/dfine_torch.py`): the input is resized to exactly 640 x 640
(aspect ratio ignored, PIL bilinear), values in `[0, 1]`, no mean / std; HGNetV2 -> hybrid encoder -> 300 queries chosen
from the encoder output -> deformable decoder whose layers refine each box edge as a distribution over distances
(fine-grained distribution refinement); the postprocess is RT-DETR's, so this family reuses its runner: portable runs
the backbone, encoder and decoder layers in float16 on CUDA, the query selection, the box refinement and the heads in
float32; kernels adds the fp16-accumulate convolutions, our depthwise kernel and replays the network from a CUDA graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from torch.nn import functional as F

from fastforks._core.half import fp32_accumulate
from fastforks._core.patch import override
from fastforks.detection import _rtdetr_runner as base
from fastforks.detection._convs import DepthwiseConvs
from fastforks.kernels import cudnn_hacc
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache

from .net import Arch, DFine, convert

if TYPE_CHECKING:
    import torch

    from fastforks.detection._runner import Context


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]`."""

    size: int  # square network input
    score_threshold: float  # option: minimum class score
    max_detections: int  # option: detections per image
    cuda_graphs: bool  # option: kernels replays the network from a CUDA graph


class Portable(base.Portable):
    """Plain PyTorch; float16 backbone, encoder and decoder layers on CUDA (channels-last)."""

    Params = Params
    label = "D-FINE"

    def build(self, ctx: Context) -> torch.nn.Module:
        """The network with the checkpoint loaded (BatchNorm folded, RepVGG merged), in eval mode."""
        net = DFine(ctx.params)
        name = (ctx.user_weights or ctx.variant.weights)[0].name  # not the resolved path: a cache blob has no suffix
        key: str | tuple[str, ...] | None = (
            "model" if name.endswith(".pth") else None
        )  # the authors' (DEIM) checkpoints
        if name.startswith("rtv4_"):
            key = ("ema", "module")  # RT-DETRv4: the evaluated weights are the EMA of the training state
        net.load_state_dict(convert(ctx.state_dict(key=key), ctx.params.dec_layers))
        return net.eval()

    def float_heads(self) -> tuple[torch.nn.Module, ...]:
        """The modules kept in float32 (query selection, box refinement, the heads), as the forward calls them."""
        net: Any = self.net  # the DFine built by `build`
        return (
            net.enc_output,
            net.enc_score_head,
            net.enc_bbox_head,
            net.decoder.query_pos_head,
            net.decoder.pre_bbox_head,
            net.decoder.bbox_embed,
            net.decoder.class_embed,
            net.decoder.lqe,
        )


def _aifi_linear_float_accumulate(self: torch.nn.Linear, x: torch.Tensor) -> torch.Tensor:
    with fp32_accumulate():
        return F.linear(x, self.weight, self.bias)


class Kernels(base.Kernels, Portable):
    """The RT-DETR runner's kernels (`cudnn_hacc`, fp16-accumulate GEMMs, CUDA graph); depthwise convs by fvm_conv."""

    cudnn_hacc = cudnn_hacc
    GraphCache = GraphCache
    convs = DepthwiseConvs

    def __init__(self, ctx: Context) -> None:
        """Use wider accumulation at the Nano checkpoint's sensitive encoder projection."""
        super().__init__(ctx)
        if ctx.variant.ref == "dfine-n-coco@1":
            net: Any = self.net
            override(net.encoder.aifi.linear1, _aifi_linear_float_accumulate)


class _MlxPortable(base.MlxPortable, Portable):
    """Apple MLX: the network hand-written in MLX operations (`detection._rtdetr_mlx`)."""


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": mlx_wrap.port(_MlxPortable, attrs=()),
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
