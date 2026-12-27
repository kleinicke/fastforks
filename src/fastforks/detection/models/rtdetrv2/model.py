"""RT-DETRv2 runner: weights -> network, and the portable inference pass.

Follows the official deploy script (`references/deploy/rtdetrv2_torch.py`):

- input: resized to exactly 640 x 640 (aspect ratio ignored, PIL bilinear reproduced bit-exactly in torch), values in
  `[0, 1]`, no mean / std
- PResNet-vd -> hybrid encoder (one AIFI layer, FPN + PAN) -> 300 queries chosen from the encoder output -> deformable
  decoder; class scores are sigmoids
- postprocess: the 300 x 80 scores are ranked jointly, the best 300 are kept (a query can appear with several classes),
  boxes centre / size -> corners times the original image size, then `score_threshold` and `max_detections` apply.

Portable runs the backbone, encoder and decoder layers in float16 on CUDA (channels-last); the query selection, the
box refinement and the heads stay float32. Kernels runs each conv with its bias, ReLU and residual as one
fused kernel (`cudnn_hacc`), the GEMMs as fused ones, and replays the network (fixed 640 x 640 input) from a CUDA graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks.detection import _rtdetr_runner as base
from fastforks.kernels import cudnn_hacc, detr_ops
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache

from .arch import Params
from .kernels import Decoder
from .mlx import MlxPortable
from .net import load_network

if TYPE_CHECKING:
    from fastforks.detection._runner import Context


class Portable(base.Portable):
    """Plain PyTorch; float16 backbone, encoder and decoder layers on CUDA."""

    Params = Params
    label = "RT-DETRv2"  # in messages

    def build(self, ctx: Context) -> torch.nn.Module:
        """The network with the checkpoint loaded (BatchNorm folded, RepVGG merged), in eval mode."""
        return load_network(ctx)

    def float_heads(self) -> tuple[torch.nn.Module, ...]:
        """The modules kept in float32 (query selection, box refinement, the heads), as the forward calls them."""
        dec: Any = self.net.decoder
        return (
            dec.enc_output.proj,
            dec.enc_output.norm,
            dec.enc_score_head,
            dec.enc_bbox_head,
            dec.query_pos_head,
            dec.dec_score_head,
            dec.dec_bbox_head,
        )


class Kernels(base.Kernels, Portable):
    """Fused conv + ReLU (+ residual) (`cudnn_hacc`) and GEMMs, CUDA graph replay."""

    cudnn_hacc = cudnn_hacc
    detr_ops = detr_ops
    GraphCache = GraphCache

    def __init__(self, ctx: Context) -> None:
        """Deformable attention by `detr_ops`."""
        super().__init__(ctx)
        net: Any = self.net  # the RtDetr built by `build`
        net.decoder.use_kernel(detr_ops)
        self.decoder = Decoder(net.decoder, ctx.params.num_queries) if self.dt is torch.float16 else None

    def _eager(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The network with the decoder in fused passes (float16)."""
        if self.decoder is None:
            return super()._eager(x)
        net: Any = self.net
        feats = net.encoder(net.backbone(x))
        return self.decoder([p(f) for p, f in zip(net.decoder.input_proj, feats, strict=True)])


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,  # torch-free: `mlx.py`
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
