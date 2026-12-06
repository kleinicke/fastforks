"""D-FINE runner: weights -> network, and the portable inference pass.

Follows the official deploy script (`references/deploy/dfine_torch.py`): the input is resized to exactly 640 x 640
(aspect ratio ignored, PIL bilinear), values in `[0, 1]`, no mean / std; HGNetV2 -> hybrid encoder -> 300 queries chosen
from the encoder output -> deformable decoder whose layers refine each box edge as a distribution over distances
(fine-grained distribution refinement); the postprocess is RT-DETR's, so this family reuses its runner: portable runs
the backbone, encoder and decoder layers in float16 on CUDA, the query selection, the box refinement and the heads in
float32; kernels adds the fp16-accumulate convolutions, our depthwise kernel and replays the network from a CUDA graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch.nn import functional as F

from fastforks._core.half import fp32_accumulate
from fastforks._core.patch import override
from fastforks.detection import _rtdetr_runner as base
from fastforks.detection._convs import DepthwiseConvs
from fastforks.detection._rtdetr import ConvBn
from fastforks.kernels import cudnn_hacc, detr_ops
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache

from .arch import Params
from .mlx import MlxPortable
from .net import DeformableAttention, HgConv, RepNcspElan4, load_network

if TYPE_CHECKING:
    import torch

    from fastforks.detection._runner import Context


class Portable(base.Portable):
    """Plain PyTorch; float16 backbone, encoder and decoder layers on CUDA (channels-last)."""

    Params = Params
    label = "D-FINE"

    def build(self, ctx: Context) -> torch.nn.Module:
        """The network with the checkpoint loaded (BatchNorm folded, RepVGG merged), in eval mode."""
        return load_network(ctx)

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
    """The RT-DETR runner's kernels (`cudnn_hacc`, `detr_ops`, fp16 GEMMs, CUDA graph); depthwise convs by fvm_conv."""

    cudnn_hacc = cudnn_hacc
    detr_ops = detr_ops
    GraphCache = GraphCache
    convs = DepthwiseConvs
    fold_lab = True  # HGNetV2's affine blocks: scale into the convolution, the bias as one scalar add

    def __init__(self, ctx: Context) -> None:
        """Use wider accumulation at the Nano checkpoint's sensitive encoder projection."""
        super().__init__(ctx)
        dw = None
        if "dw_conv" in ctx.card.kernel_libs_on(ctx.device):  # unrolled depthwise convs, same bits
            from fastforks.kernels import dw_conv  # noqa: PLC0415 - optional kernel library

            dw = dw_conv
            dw.load(ctx.device)
        for m in self.net.modules():
            if dw is not None and isinstance(m, ConvBn) and isinstance(m.cv, DepthwiseConvs):
                m.cv.dw = dw
            if isinstance(m, DeformableAttention):
                m.use_kernel(detr_ops)
            if self.fold_lab and isinstance(m, HgConv) and m.lab is not None:
                m.lab.fold(m.conv)
            if isinstance(m, RepNcspElan4) and m.conv1.cv.slices:  # 8-aligned branches: fused convs, in-place slices
                m.pad_channels()
        if ctx.variant.ref == "dfine-n-coco@1":
            net: Any = self.net
            override(net.encoder.aifi.linear1, _aifi_linear_float_accumulate)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,  # torch-free: `mlx.py`
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
