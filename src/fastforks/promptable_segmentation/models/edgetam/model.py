"""EdgeTAM image runners: weights -> network, and the portable / kernels image encoders (SAM 2's prompt side).

EdgeTAM (Zhou et al. 2025) is SAM 2 with the Hiera image encoder replaced by a timm RepViT-M1 (four stages at strides
4 / 8 / 16 / 32, 48 / 96 / 192 / 384 channels) feeding SAM 2's FPN neck (top-down levels 2 and 3, nearest 2x), prompt
encoder and mask decoder; image mode follows `SAM2ImagePredictor` exactly as the SAM 2 family does (`sam2.model`):
square 1024 input, prompt side in float32, `dynamic_multimask_via_stability`, logits clamped to +-32. The perceiver
resampler and the memory modules of the checkpoint belong to its video predictor, which is not ported (`video` is
unavailable); they are skipped on loading, every other tensor must fit.

The RepViT trunk runs through `fastforks._optimize` (re-parameterisation, BatchNorm folding, fp16 channels-last in
`portable`; the fused convolution kernels in `kernels`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._optimize import optimize
from fastforks.promptable_segmentation._runner import Forward
from fastforks.promptable_segmentation.models.sam2.fast import Neck, neck, prepare
from fastforks.promptable_segmentation.models.sam2.model import (
    GRAPHS,
    PROMPT_DIM,
    STABILITY,
    STRIDE,
    GraphedDecode,
    _MlxPortable,
    _replay_neck,
    _Sam2,
)
from fastforks.promptable_segmentation.models.sam2.net.image_encoder import FpnNeck, ImageEncoder
from fastforks.promptable_segmentation.models.sam2.net.mask_decoder import MaskDecoder
from fastforks.promptable_segmentation.models.sam2.net.position_encoding import PositionEmbeddingSine
from fastforks.promptable_segmentation.models.sam2.net.prompt_encoder import PromptEncoder
from fastforks.promptable_segmentation.models.sam2.net.transformer import TwoWayTransformer
from fastforks.shared import libnet, mlx_skeleton, mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache

if TYPE_CHECKING:
    from fastforks._optimize import FastModel
    from fastforks.promptable_segmentation._runner import Context

# Checkpoint tensors of the video predictor (the perceiver, memory attention / encoder, object pointers).
VIDEO = (
    "memory_attention.",
    "memory_encoder.",
    "spatial_perceiver.",
    "obj_ptr_proj.",
    "mask_downsample.",
    "maskmem_tpos_enc",
    "no_mem_pos_enc",
    "no_obj_ptr",
)
LEVELS = (0, 1, 2, 3)  # RepViT stages read by the neck (strides 4 / 8 / 16 / 32)


@dataclass(frozen=True)
class Params:
    """Card `[params]`."""

    image_size: int  # square encoder input side
    arch: str  # timm RepViT architecture of the image encoder
    library: str  # the library that builds the trunk (timm)
    cuda_graphs: bool  # kernels: replay the prompt decoder on CUDA


class _Trunk(torch.nn.Module):
    """Upstream `TimmBackbone`: the timm feature network under `body` (the checkpoint's key names)."""

    def __init__(self, arch: str) -> None:
        """The untrained timm network with the four stage outputs; `channel_list` runs from the deepest stage up."""
        super().__init__()
        self.body = libnet.timm().create_model(arch, pretrained=False, features_only=True, out_indices=LEVELS)
        self.channel_list = self.body.feature_info.channels()[::-1]


class EdgeTam(torch.nn.Module):
    """The image-mode modules of upstream `SAM2Base` for EdgeTAM (same state-dict names)."""

    def __init__(self, p: Params) -> None:
        """Upstream `edgetam.yaml` image part (untrained)."""
        super().__init__()
        trunk = _Trunk(p.arch)
        self.image_encoder = ImageEncoder(
            trunk=trunk,
            neck=FpnNeck(
                position_encoding=PositionEmbeddingSine(num_pos_feats=PROMPT_DIM, normalize=True, temperature=10000),
                d_model=PROMPT_DIM,
                backbone_channel_list=trunk.channel_list,
                fpn_top_down_levels=[2, 3],
                fpn_interp_model="nearest",
            ),
            scalp=1,
        )
        tokens = p.image_size // STRIDE
        self.sam_prompt_encoder = PromptEncoder(
            embed_dim=PROMPT_DIM,
            image_embedding_size=(tokens, tokens),
            input_image_size=(p.image_size, p.image_size),
            mask_in_chans=16,
        )
        self.sam_mask_decoder = MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(depth=2, embedding_dim=PROMPT_DIM, mlp_dim=2048, num_heads=8),
            transformer_dim=PROMPT_DIM,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
            use_high_res_features=True,
            iou_prediction_use_sigmoid=True,
            pred_obj_scores=True,
            pred_obj_scores_mlp=True,
            use_multimask_token_for_obj_ptr=True,
            dynamic_multimask_via_stability=True,
            dynamic_multimask_stability_delta=STABILITY[0],
            dynamic_multimask_stability_thresh=STABILITY[1],
        )
        self.no_mem_embed = torch.nn.Parameter(torch.zeros(1, 1, PROMPT_DIM))


def _net(ctx: Context) -> EdgeTam:
    net = EdgeTam(ctx.params)
    load_strict(net, ctx.state_dict(key="model"), f"{ctx.variant.ref} checkpoint", unused=VIDEO)
    return net.eval()


class _EdgeTam(_Sam2):
    """SAM 2's prompt side on the RepViT image encoder (no video)."""

    video = False
    Params = Params
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network, optimise the trunk for `ctx.mode`, fold the neck, move the float32 prompt side."""
        super().__init__(ctx)
        net = _net(ctx)
        n = Neck.build(net.image_encoder, net.sam_mask_decoder, net.no_mem_embed)
        self.trunk: FastModel = optimize(
            net.image_encoder.trunk.body,  # ty: ignore[invalid-argument-type]
            mode=ctx.mode,
            device=ctx.device,
            fp16=ctx.dtype == "float16",
            family="cnn",
        )
        self.neck = n.to(ctx.device, ctx.torch_dtype)
        self.no_mem = self.neck.no_mem
        del net.image_encoder
        self.net = net.to(ctx.device)  # ty: ignore[invalid-assignment]
        if ctx.device.type == "cuda":
            torch.cuda.empty_cache()

    def _encode(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        x = prepare(image, self.ctx.io, self.ctx.params.image_size)
        feats = [
            f.permute(0, 2, 3, 1).to(self.ctx.torch_dtype) for f in self.trunk(x)
        ]  # the trunk returns float32 NCHW
        return neck(self.neck, feats)

    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Image embedding `[1, 256, 64, 64]` and the projected high-resolution maps, float32."""
        return self._encode(image)

    def module(self) -> torch.nn.Module:
        """The image encoder (no prompt side): `[1, 3, H, W]` in `[0, 1]` -> `image_embeddings` `[1, 256, 64, 64]`."""
        return Forward(
            self.trunk, lambda _net, image: self._encode(image)["image_embed"], output_names=("image_embeddings",)
        )

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The trunk and the prompt side."""
        return (self.trunk, self.net)


class Portable(_EdgeTam):
    """Plain PyTorch: the trunk re-parameterised and folded, float16 channels-last on CUDA."""


class Kernels(GraphedDecode, _EdgeTam):
    """The fused convolution kernels of `_optimize` for the RepViT trunk; the prompt decoder from CUDA graphs."""

    def __init__(self, ctx: Context) -> None:
        """The trunk, then the prompt-decode graph cache (as SAM 2's kernels)."""
        super().__init__(ctx)
        if ctx.params.cuda_graphs:
            self.decode_graphs = GraphCache(self._graph_decode, graphs=GRAPHS, share_inputs=(0, 1, 2))

    def release_graphs(self) -> None:
        """Free the prompt-decode CUDA graphs and their memory pool (they are captured again)."""
        if self.decode_graphs is not None:
            self.decode_graphs.release()


class MlxPortable(_MlxPortable):
    """Apple MLX (`device="mlx"`): the RepViT trunk (`mlx_net`) and SAM 2's MLX prompt side (conversion cache)."""

    video = False
    Params = Params
    dtypes = ("float32", "float16")
    mlx_layout = "edgetam-mlx-v1"

    def _mlx_sources(self) -> tuple[Path, ...]:
        """The SAM 2 heads' files plus the RepViT trunk and its shared blocks."""
        from fastforks.shared.libnet import mlx_cnn  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        return (*super()._mlx_sources(), Path(mlx_net.__file__), Path(mlx_cnn.__file__))

    def _real_net(self, ctx: Context) -> EdgeTam:
        return _net(ctx)

    def _skeleton_net(self, ctx: Context) -> EdgeTam:
        return EdgeTam(ctx.params)

    def _mlx_encoder(self, net: Any, tokens: int) -> Any:  # noqa: ANN401, ARG002 - the prompt side's token grid
        """The folded RepViT trunk and neck of `net` on MLX (`mlx_net.MlxEncoder`)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        body: Any = net.image_encoder.trunk.body
        # a replay reads shapes only: a `Node` of the stored structure, or timm's network on the meta device
        if isinstance(body, mlx_skeleton.Node) or body.stem.conv1.c.weight.is_meta:
            n = _replay_neck(net)
        else:
            n = Neck.build(net.image_encoder, net.sam_mask_decoder, net.no_mem_embed)
        return mlx_net.MlxEncoder(body, n, self.ctx.dtype, self.twins)


RUNNERS = {"portable": Portable, "kernels": Kernels, "portable_mlx": MlxPortable}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("embed",), net_attr="trunk")}
