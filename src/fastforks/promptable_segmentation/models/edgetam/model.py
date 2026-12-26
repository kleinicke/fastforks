"""EdgeTAM image runners: weights -> network, and the portable / kernels image encoders (SAM 2's prompt side).

EdgeTAM (Zhou et al. 2025) is SAM 2 with the Hiera image encoder replaced by a timm RepViT-M1 (four stages at strides
4 / 8 / 16 / 32, 48 / 96 / 192 / 384 channels) feeding SAM 2's FPN neck (top-down levels 2 and 3, nearest 2x), prompt
encoder and mask decoder; image mode follows `SAM2ImagePredictor` exactly as the SAM 2 family does (`sam2.model`):
square 1024 input, prompt side in float32, `dynamic_multimask_via_stability`, logits clamped to +-32. `video` runs
SAM 2's tracker with EdgeTAM's memory (`video.py`); its modules are loaded on the first call.

The RepViT trunk runs through `fastforks._optimize` (re-parameterisation, BatchNorm folding, fp16 channels-last in
`portable`; the fused convolution kernels in `kernels`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._optimize import optimize
from fastforks.kernels import sam3_tracker
from fastforks.promptable_segmentation._runner import Forward
from fastforks.promptable_segmentation.models.sam2.fast import Neck, neck, prepare
from fastforks.promptable_segmentation.models.sam2.fused import rotation
from fastforks.promptable_segmentation.models.sam2.model import GRAPHS, GraphedDecode, _Sam2
from fastforks.promptable_segmentation.models.sam2.params import PROMPT_DIM, STABILITY, STRIDE
from fastforks.shared import libnet, mlx_wrap, sam_decoder
from fastforks.shared.cuda_graphs import GraphCache, SmallShapeGraphs
from fastforks.shared.sam2.net.image_encoder import FpnNeck, ImageEncoder
from fastforks.shared.sam2.net.mask_decoder import MaskDecoder
from fastforks.shared.sam2.net.position_encoding import PositionEmbeddingSine
from fastforks.shared.sam2.net.prompt_encoder import PromptEncoder
from fastforks.shared.sam2.net.transformer import TwoWayTransformer
from fastforks.shared.spatial_rope import fold_values

from .params import Params
from .video import VIDEO_KEYS, EdgeTracker, GridAttention, VideoModules

if TYPE_CHECKING:
    from fastforks._optimize import FastModel
    from fastforks.promptable_segmentation._runner import Context

VIDEO = (*VIDEO_KEYS, "no_mem_pos_enc")  # `video` loads VIDEO_KEYS on first use; no_mem_pos_enc is never used
LEVELS = (0, 1, 2, 3)  # RepViT stages read by the neck (strides 4 / 8 / 16 / 32)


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
    """SAM 2's prompt side and tracker on the RepViT image encoder."""

    video_embeddings = True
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
        return self._enc(prepare(image, self.ctx.io, self.ctx.params.image_size))

    def _enc(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = [
            f.permute(0, 2, 3, 1).to(self.ctx.torch_dtype) for f in self.trunk(x)
        ]  # the trunk returns float32 NCHW
        return neck(self.neck, feats)

    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Image embedding `[1, 256, 64, 64]` and the projected high-resolution maps, float32."""
        return self._encode(image)

    def _motion_weight(self) -> None:
        """No SAMURAI for EdgeTAM."""

    def _tracker(self) -> EdgeTracker:
        """EdgeTAM's video modules, loaded on the first `video` call."""
        if self._video is None:
            ctx = self.ctx
            mods = VideoModules.load(
                ctx.state_dict(key="model"), ctx.params.image_size // STRIDE, f"{ctx.variant.ref} checkpoint"
            ).to(ctx.device)
            for part in (mods.memory_attention, mods.memory_encoder, mods.spatial_perceiver):
                part.to(ctx.torch_dtype)
            if ctx.torch_dtype == torch.float16:  # the float16 weights file holds it in float16: the same from both
                mods.obj_ptr_proj.half().float()
            for layer in mods.memory_attention.modules():
                if isinstance(layer, GridAttention):
                    self._rotations(layer)
            self._video = EdgeTracker(
                mods,
                self.net.sam_prompt_encoder,
                self.net.sam_mask_decoder,
                self.no_mem,
                ctx.torch_dtype,
                ctx.params.image_size,
            )
        assert isinstance(self._video, EdgeTracker)  # noqa: S101
        return self._video

    def _rotations(self, layer: GridAttention) -> None:
        """Put the rotation tables of a memory attention layer on the device."""
        q, k = layer.tables
        layer.tables = q.to(self.ctx.device), k.to(self.ctx.device)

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
    """The fused convolution kernels of `_optimize` for the RepViT trunk; encoder and prompt decoder from CUDA graphs.

    The decoder's transformer and upscaling run in float16 (`shared.sam_decoder`).
    """

    def __init__(self, ctx: Context) -> None:
        """The trunk and the decoder's transformer, then the graph caches (as MobileSAM's and SAM 2's kernels)."""
        super().__init__(ctx)
        sam_decoder.fuse(self.net.sam_prompt_encoder, self.net.sam_mask_decoder)
        if ctx.params.cuda_graphs:
            self.decode_graphs = GraphCache(self._graph_decode, graphs=GRAPHS, share_inputs=(0, 1, 2))
        side = ctx.params.image_size
        self.encoder = SmallShapeGraphs(super()._enc, pixels=side * side, enabled=ctx.params.cuda_graphs)

    def _tracker(self) -> Any:  # noqa: ANN401 - `EdgeTracker` (`GraphedDecode`)
        first = self._video is None
        tracker = super()._tracker()
        if first and self.ctx.params.cuda_graphs:
            tracker.encode_graphs = GraphCache(tracker.latents, graphs=GRAPHS)
        return tracker

    def _rotations(self, layer: GridAttention) -> None:
        super()._rotations(layer)
        if self.ctx.torch_dtype == torch.float16:
            q, k = layer.tables
            layer.tables = rotation(q), rotation(k)
            layer.rotate, layer.attend = sam3_tracker.rotate_, sam3_tracker.attend
            fold_values(layer, "out_proj")

    def _enc(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """`_EdgeTam._enc` from a CUDA graph (the encoder input has one fixed size: one graph serves every image)."""
        return self.encoder(x)

    def release_graphs(self) -> None:
        """Free the encoder and prompt-decode CUDA graphs and their memory pools (they are captured again)."""
        self.encoder.release()
        if self.decode_graphs is not None:
            self.decode_graphs.release()
        if self._video is not None and (graphs := cast("EdgeTracker", self._video).encode_graphs) is not None:
            graphs.release()


RUNNERS = {"portable": Portable, "kernels": Kernels}  # MLX: `mlx.py`
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("embed",), net_attr="trunk")}
