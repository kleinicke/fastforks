"""SAM 2.1 image runners: weights -> network, and the portable / kernels image encoders (shared float32 prompt side).

Both follow upstream `SAM2ImagePredictor` (`build_sam2` with its default post-processing settings): `set_image`
(resize to a square, normalise, encode, project the high-resolution levels, add `no_mem_embed`) and `predict` (prompt
coordinates normalised by the image size and scaled to the square; a box becomes two corner points with labels 2 / 3
in front of the points; prompt encoder + mask decoder in float32; masks bilinearly upsampled to the input size;
returned low-resolution logits clamped to +-32). The single-mask output falls back to the best multimask output when
it is unstable (upstream `dynamic_multimask_via_stability`).
"""

from __future__ import annotations

import copy
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.patch import base_type, override
from fastforks._core.preprocess import scale
from fastforks._core.runner import host
from fastforks.kernels.dpt_fused import load as load_dpt_fused
from fastforks.promptable_segmentation._runner import Forward, Runner, StoredVideoFrames
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.shared.frame_prefetch import prefetch_tensors
from fastforks.shared.host_copies import HostCopies, store_frames
from fastforks.shared.sam2.net.hieradet import Hiera
from fastforks.shared.sam2.net.image_encoder import FpnNeck, ImageEncoder
from fastforks.shared.sam2.net.mask_decoder import MaskDecoder
from fastforks.shared.sam2.net.position_encoding import PositionEmbeddingSine
from fastforks.shared.sam2.net.prompt_encoder import PromptEncoder
from fastforks.shared.sam2.net.transformer import Attention, RoPEAttention, TwoWayTransformer

from .fast import Neck, neck, pos_embed, prepare, trunk
from .fused import FusedEncoder
from .params import LOGIT_CLAMP, PATCH_STRIDE, PROMPT_DIM, STABILITY, STRIDE, Params
from .video import VIDEO_KEYS, Tracker, VideoModules, memory_attention, resize_frame, samurai_attention

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from fastforks.promptable_segmentation._runner import Context

    from .fast import Lin

GRAPH_PROMPTS = 4  # fixed: kernels replays the prompt decode of up to this many prompts (as HQ-SAM / EfficientViT-SAM)
GRAPHS = 4  # fixed: prompt layouts with a decode graph at a time (points, a box, both, with a mask)
# The video-memory modules of the checkpoint (image mode does not use them); every other tensor must fit.
VIDEO = (*VIDEO_KEYS, "no_mem_pos_enc")  # `video` loads VIDEO_KEYS on first use; no_mem_pos_enc is never used


class Sam2Image(torch.nn.Module):
    """The image-mode modules of upstream `SAM2Base` (same state-dict names)."""

    def __init__(self, p: Params) -> None:
        """Upstream `build_sam2` model config for `p`, image part (untrained)."""
        super().__init__()
        hiera = Hiera(
            embed_dim=p.embed_dim,
            num_heads=p.num_heads,
            stages=tuple(p.stages),
            global_att_blocks=tuple(p.global_att_blocks),
            window_spec=tuple(p.window_spec),
            window_pos_embed_bkg_spatial_size=(p.pos_embed_size[0], p.pos_embed_size[1]),
        )
        self.image_encoder = ImageEncoder(
            trunk=hiera,
            neck=FpnNeck(
                position_encoding=PositionEmbeddingSine(num_pos_feats=PROMPT_DIM, normalize=True, temperature=10000),
                d_model=PROMPT_DIM,
                backbone_channel_list=[p.embed_dim * 2**i for i in reversed(range(len(p.stages)))],
                fpn_top_down_levels=[2, 3],
                fpn_interp_model="nearest",
            ),
            scalp=1,
        )
        tokens = p.image_size // STRIDE
        # On the CPU also in a meta-device skeleton (the MLX cache replay): its `torch.randn` has no meta kernel and
        # goes through the decomposition that imports `torch._dynamo` (about 1 s of a load).
        with torch.device("cpu"):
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


def _net(ctx: Context) -> Sam2Image:
    with ctx.checkpoint_build(unused=VIDEO) as apply_state:
        net = Sam2Image(ctx.params)
        apply_state(net, ctx.state_dict(key="model"))
    return net.eval()


def _samurai_coarse_fp32(ctx: Context) -> bool:
    return (
        sys.platform == "linux"
        and torch.version.cuda is not None
        and ctx.device.type == "cuda"
        and ctx.mode == "portable"
        and ctx.torch_dtype == torch.float16
        and ctx.variant.ref == "sam2.1-hiera-small@1"
        and ctx.params.samurai
        and ctx.user_weights is None
        and ctx.user_state is None
    )


def _neck_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.linear(x.to(weight.dtype), weight, bias)


def _pack_frame(features: dict[str, torch.Tensor]) -> torch.Tensor:
    """Store the three float32 levels in one contiguous buffer per frame."""
    raw = "raw" in features
    mid = features["raw" if raw else "image_embed"]
    packed = torch.cat((mid.flatten(), features["feat_s1"].flatten(), features["feat_s0"].flatten()))
    # Preserve the frame axis only for raw features. Existing flat buffers, including
    # those from a compiled image encoder, already include the no-memory embedding.
    return packed.unsqueeze(0) if raw else packed


def _unpack_frame(x: torch.Tensor, side: int) -> dict[str, torch.Tensor]:
    area = side * side
    mid, s1, s0 = x.flatten().split((PROMPT_DIM * area, 64 * 4 * area, 32 * 16 * area))
    return {
        "image_embed" if x.ndim == 1 else "raw": mid.view(1, PROMPT_DIM, side, side),
        "feat_s1": s1.view(1, 64, 2 * side, 2 * side),
        "feat_s0": s0.view(1, 32, 4 * side, 4 * side),
    }


class _Sam2(Runner):
    """The prompt side, shared by both backends (float32, upstream modules)."""

    batch = 1
    Params = Params
    low_res_clamp = LOGIT_CLAMP
    video = True
    net: Sam2Image
    no_mem: torch.Tensor  # [256] float32 on the device
    _video: Tracker | None = None
    _cpu_laterals: torch.nn.ModuleList | None = None

    def predict(  # noqa: PLR0913 - one argument per prompt kind
        self,
        features: dict[str, torch.Tensor],
        size: tuple[int, int],
        *,
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
        masks: torch.Tensor | None,
        multimask: bool,
    ) -> dict[str, torch.Tensor]:
        """Upstream `SAM2ImagePredictor._prep_prompts` + `_predict` (logits before the clamp)."""
        pts = self._points(size, points, labels, boxes)
        low, iou = self._decode(features, pts, masks, multimask=multimask)
        return {"pred_masks": low, "iou_scores": iou}

    def _points(
        self,
        size: tuple[int, int],
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Upstream `_prep_prompts`: the box corners (labels 2 / 3) then the points, in encoder-input pixels.

        No host copy: `[w, h]` is filled on the device (`torch.tensor(..., device=cuda)` waited for the encoder, so
        the prompt side could not be launched while the encoder ran).
        """
        (h, w), s, dev = size, self.ctx.params.image_size, self.ctx.device
        wh = torch.full((2,), float(w), device=dev)
        wh[1:].fill_(h)  # `wh[1] = h` copies a host scalar (a sync)
        coords, labs = [], []
        if boxes is not None:
            coords.append(boxes.float().view(-1, 2, 2) / wh * s)
            labs.append(torch.arange(2, 4, device=dev)[None].expand(boxes.shape[0], 2))
        if points is not None and labels is not None:
            coords.append(points.float() / wh * s)
            labs.append(labels)
        return (torch.cat(coords, 1), torch.cat(labs, 1)) if coords else None

    def _decode(
        self,
        features: dict[str, torch.Tensor],
        pts: tuple[torch.Tensor, torch.Tensor] | None,
        masks: torch.Tensor | None,
        *,
        multimask: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prompt encoder + mask decoder: low-resolution logits `[P, M, 256, 256]` and scores `[P, M]`."""
        pe = self.net.sam_prompt_encoder
        sparse, dense = pe(points=pts, boxes=None, masks=masks)
        low, iou, _, _ = self.net.sam_mask_decoder(
            image_embeddings=features["image_embed"],
            image_pe=pe.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask,
            repeat_image=sparse.shape[0] > 1,
            high_res_features=[features["feat_s0"], features["feat_s1"]],
        )
        return low, iou

    def upsample(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Upstream `SAM2Transforms.postprocess_masks` (no hole / sprinkle removal, as `SAM2ImagePredictor`)."""
        return F.interpolate(pred_masks, size, mode="bilinear", align_corners=False)

    def _tracker(self) -> Tracker:
        """The video modules, loaded on the first `video` call (image use does not hold them)."""
        if self._video is None:
            ctx = self.ctx
            mods = VideoModules.load(
                ctx.state_dict(key="model"), ctx.params.image_size // STRIDE, f"{ctx.variant.ref} checkpoint"
            ).to(ctx.device)
            mods.memory_attention.to(ctx.torch_dtype)
            mods.memory_encoder.to(ctx.torch_dtype)
            if ctx.device.type == "cuda" and ctx.torch_dtype == torch.float16:
                for layer in mods.memory_attention.modules():
                    if isinstance(layer, RoPEAttention):
                        layer.freqs_cis = layer.freqs_cis.to(ctx.device)
                        override(layer, memory_attention)
            dec = self.net.sam_mask_decoder
            if ctx.device.type == "cpu" and ctx.params.samurai:
                # The SAMURAI fork disables Flash Attention on CPU. Keep the image decoder
                # unchanged and share its weights with the tracking copy.
                dec = copy.deepcopy(dec, {id(p): p for p in dec.parameters()})
                for layer in (*mods.memory_attention.modules(), *dec.modules()):
                    if isinstance(layer, Attention):
                        override(layer, samurai_attention)
            self._video = Tracker(
                mods, self.net.sam_prompt_encoder, dec, self.no_mem, ctx.torch_dtype, ctx.params.image_size
            )
        return self._video

    def _video_embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode a resized video frame through the ordinary image path."""
        return self.embed(image)

    def _video_features(
        self, frames: Callable[[int], torch.Tensor], n_frames: int
    ) -> Iterator[dict[str, torch.Tensor]]:
        size = self.ctx.params.image_size
        cpu = self._cpu_laterals is not None and type(self).embed is Portable.embed
        table = None
        if cpu and not isinstance(frames, StoredVideoFrames):
            # PIL returns byte levels. The original loader normalizes in double before
            # casting to float. Tabulate the 256 possible values instead of widening frames.
            values = torch.arange(256, dtype=torch.float64).view(1, 1, 1, -1) / 255
            table = scale(values, self.ctx.io).float().view(3, -1).numpy()
        for x in prefetch_tensors(frames, n_frames, self.ctx.device):
            if isinstance(frames, StoredVideoFrames):
                yield _unpack_frame(x, size // STRIDE)
            else:
                yield self._video_embed(resize_frame(x, size, table))

    @host
    def embed_video(
        self, frames: Callable[[int], torch.Tensor], n_frames: int, *, text: bool
    ) -> tuple[torch.Tensor, ...]:
        """Retain the projected video features without keeping the per-frame CUDA allocations."""
        if text:
            raise NotImplementedError
        levels = self._video_features(frames, n_frames)
        return store_frames(map(_pack_frame, levels), n_frames, self.ctx.device)

    @host
    def track(  # noqa: PLR0913 - one argument per prompt kind
        self,
        frames: Callable[[int], torch.Tensor],
        n_frames: int,
        size: tuple[int, int],
        *,
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
        masks: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Upstream `SAM2VideoPredictor`: frame 0 prompts, then `propagate_in_video` (`video.py`; option `samurai`)."""
        tracker, s = self._tracker(), self.ctx.params.image_size
        coords = labs = mask = None
        if masks is not None:
            mask = masks.float()[:, None]
            if mask.shape[-2:] != (s, s):
                mask = F.interpolate(mask, (s, s), mode="bilinear", align_corners=False, antialias=True)
                mask = (mask >= 0.5).float()  # noqa: PLR2004 - upstream add_new_mask
            p = mask.shape[0]
        else:
            pts = self._points(size, points, labels, boxes)
            if pts is None:
                msg = "SAM 2 video: no point / box prompt"
                raise ValueError(msg)
            coords, labs = pts[0], pts[1].int()
            p = coords.shape[0]
        # On the CPU, filled frame by frame (as the original's offloaded state): device memory stays bounded by the
        # memory bank instead of growing with the video length x resolution.
        out = {
            "masks": torch.empty(n_frames, p, *size, dtype=torch.bool),
            "pred_masks": torch.empty(n_frames, p, *self.mask_size),
            "object_score_logits": torch.empty(n_frames, p),
        }

        host = HostCopies(out)  # no host sync per frame

        def emit(t: int, low: torch.Tensor, obj: torch.Tensor) -> None:
            host.put(t, masks=self.upsample(low, size)[:, 0] > 0, pred_masks=low[:, 0], object_score_logits=obj[:, 0])

        feats = self._video_features(frames, n_frames)
        kf = self.ctx.params.kf_score_weight if self.ctx.params.samurai else None
        tracker.run(feats, n_frames, coords=coords, labels=labs, mask=mask, emit=emit, kf_weight=kf)
        host.flush()
        return out


class Portable(_Sam2):
    """Plain PyTorch: upstream Hiera blocks, the folded neck; float16 image encoder on CUDA."""

    dtypes = ("float32", "float16")

    video_embeddings = True

    def __init__(self, ctx: Context) -> None:
        """Build the network; the image encoder in the compute dtype."""
        super().__init__(ctx)
        net = _net(ctx)
        n = Neck.build(net.image_encoder, net.sam_mask_decoder, net.no_mem_embed)
        t = net.image_encoder.trunk
        self.pos = pos_embed(t, ctx.params.image_size // PATCH_STRIDE).to(ctx.device, ctx.torch_dtype)
        self.trunk = t.to(ctx.device, ctx.torch_dtype)
        self.neck = n.to(ctx.device, ctx.torch_dtype)
        # Retain only the original coarse weights on the CPU; upload them on the first SAMURAI frame.
        self._video_neck: Neck | None = replace(self.neck, top=n.top, mid=n.mid) if _samurai_coarse_fp32(ctx) else None
        if ctx.device.type == "cpu" and ctx.torch_dtype == torch.float32:
            lateral = net.image_encoder.neck.convs
            if isinstance(lateral, torch.nn.ModuleList):
                self._cpu_laterals = lateral
        self.no_mem = self.neck.no_mem
        del net.image_encoder
        self.net = net.to(ctx.device)

    def _encode(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        x = prepare(image, self.ctx.io, self.ctx.params.image_size)
        return neck(self.neck, trunk(self.trunk, x, self.pos))

    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Image embedding `[1, 256, 64, 64]` and the projected high-resolution maps, float32."""
        return self._encode(image)

    def _video_embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Keep CPU memory features before fusion. Widen coarse SAMURAI projections on CUDA."""
        if isinstance(self._cpu_laterals, torch.nn.ModuleList) and type(self).embed is Portable.embed:
            # Tracking reuses the coarse feature before adding the no-memory embedding.
            # Folding the lateral projections or subtracting the embedding after the
            # fact changes rounding enough to flip bfloat16 memory entries on CPU.
            f0, f1, f2, f3 = (x.permute(0, 3, 1, 2) for x in trunk(self.trunk, image, self.pos))
            top, mid, proj1, proj0 = self._cpu_laterals
            raw = mid(f2) + F.interpolate(top(f3), scale_factor=2.0, mode="nearest")
            dec = self.net.sam_mask_decoder
            return {"raw": raw.contiguous(), "feat_s1": dec.conv_s1(proj1(f1)), "feat_s0": dec.conv_s0(proj0(f0))}
        n = self._video_neck
        # Honor a replacement encoder, including the runner subclass created by `Model.compile`.
        if n is None or type(self).embed is not Portable.embed:
            return super()._video_embed(image)
        dev = self.neck.no_mem.device
        if n.top[0].device != dev:

            def move(t: Lin) -> Lin:
                return t[0].to(dev).contiguous(), t[1].to(dev)

            n = self._video_neck = replace(n, top=move(n.top), mid=move(n.mid))
        x = prepare(image, self.ctx.io, self.ctx.params.image_size)
        return neck(n, trunk(self.trunk, x, self.pos), linear=_neck_linear)

    def module(self) -> torch.nn.Module:
        """The image encoder (no prompt side): `[1, 3, H, W]` in `[0, 1]` -> `image_embeddings` `[1, 256, 64, 64]`."""
        return Forward(
            self.trunk, lambda _net, image: self._encode(image)["image_embed"], output_names=("image_embeddings",)
        )

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The trunk and the prompt side (the mask decoder's transposed convs); the folded neck holds no modules."""
        return (self.trunk, self.net)


def _attention_math(self: Attention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Upstream `Attention.forward` (eval) with plain matmul + softmax attention.

    The prompt decoder attends 8 prompt tokens to 4096 image tokens in float32, where SDPA's memory-efficient kernel
    takes ~1.1 ms per call and the small matmuls ~0.2 ms (sam2.1-hiera-tiny kernels: 11.8 -> 11.0 ms).
    """
    q = self._separate_heads(self.q_proj(q), self.num_heads)
    k = self._separate_heads(self.k_proj(k), self.num_heads)
    v = self._separate_heads(self.v_proj(v), self.num_heads)
    attn = torch.softmax((q * q.shape[-1] ** -0.5) @ k.transpose(-2, -1), dim=-1)
    return self.out_proj(self._recombine_heads(attn @ v))


class GraphedDecode(_Sam2):
    """The prompt decoder from one CUDA graph per prompt layout up to `GRAPH_PROMPTS` prompts (kernels).

    `decode_graphs` is a `GraphCache(self._graph_decode, graphs=GRAPHS, share_inputs=(0, 1, 2))` or None (graphs off).
    """

    decode_graphs: GraphCache | None = None

    def _decode(
        self,
        features: dict[str, torch.Tensor],
        pts: tuple[torch.Tensor, torch.Tensor] | None,
        masks: torch.Tensor | None,
        *,
        multimask: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """As `_Sam2._decode`, from a CUDA graph per prompt layout (prompts, points per prompt, mask)."""
        given = [t for t in (*(pts or ()), masks) if t is not None]
        graphs = self.decode_graphs
        if graphs is None or not given or len(given[0]) > GRAPH_PROMPTS or not given[0].is_cuda:
            return super()._decode(features, pts, masks, multimask=multimask)
        key = tuple((t.dtype, tuple(t.shape)) for t in given)
        inputs = (features["image_embed"], features["feat_s0"], features["feat_s1"], *given)
        out = graphs.run(key, *inputs, post=lambda o: tuple(t.clone() for t in (o[:2] if multimask else o[2:])))
        return super()._decode(features, pts, masks, multimask=multimask) if out is None else out

    def _graph_decode(
        self, embed: torch.Tensor, s0: torch.Tensor, s1: torch.Tensor, *given: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """`_Sam2._decode` on the cache's static inputs, both outputs: multimask logits + scores, then single.

        The mask decoder's own `forward` with `multimask_output` True / False (upstream `MaskDecoder.forward`: tokens
        1-3, or token 0 with `dynamic_multimask_via_stability`), from one `predict_masks`. Inputs: points `[P, N, 2]`
        + labels `[P, N]`, and / or a mask `[P, 1, 256, 256]` (told apart by rank).
        """
        by = {t.ndim: t for t in given}
        pts = (by[3], by[2]) if 3 in by else None  # noqa: PLR2004 - coordinates [P, N, 2]
        pe, dec = self.net.sam_prompt_encoder, self.net.sam_mask_decoder
        sparse, dense = pe(points=pts, boxes=None, masks=by.get(4))
        multi_prompt = sparse.shape[0] > 1
        # upstream annotates two outputs; it returns masks, scores, mask tokens and object scores
        low, iou = dec.predict_masks(
            image_embeddings=embed,
            image_pe=pe.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            repeat_image=multi_prompt,
            high_res_features=[s0, s1],
            broadcast_image_inputs=multi_prompt and embed.shape[0] == 1 and embed.is_contiguous(),
        )[:2]
        single = dec._dynamic_multimask_via_stability(low, iou)  # noqa: SLF001 - upstream forward's single-mask choice
        return low[:, 1:], iou[:, 1:], *single


class Kernels(GraphedDecode):
    """dpt_fused kernels: fused-epilogue CUTLASS GEMMs (fp16 accumulation); SDPA flash attention.

    With `cuda_graphs` the decoder replays one CUDA graph per prompt layout up to `GRAPH_PROMPTS` prompts.
    `cuda_graphs_encoder` also enables an encoder graph, for workloads that benefit from keeping its workspace.
    """

    video_embeddings = True

    def __init__(self, ctx: Context) -> None:
        """Build on the CPU, convert the encoder, move the float32 prompt side to the device."""
        super().__init__(ctx)
        net = _net(ctx)
        n = Neck.build(net.image_encoder, net.sam_mask_decoder, net.no_mem_embed)
        k = load_dpt_fused(ctx.device)
        self.encoder = FusedEncoder(net.image_encoder, n, ctx.params.image_size, ctx.device, k)
        self.no_mem = n.no_mem.to(ctx.device)
        del net.image_encoder
        self.net = net.to(ctx.device)
        for m in self.net.sam_mask_decoder.modules():
            if base_type(m) is Attention:  # not in EdgeTAM (host-bound there: 7.4 -> 8.1 ms, results/kgap_trt/sam2_gap)
                override(m, _attention_math)
        on = ctx.params.cuda_graphs
        self.encoder_graph = GraphCache(self._encode, graphs=1) if on and ctx.params.cuda_graphs_encoder else None
        self.decode_graphs = GraphCache(self._graph_decode, graphs=GRAPHS, share_inputs=(0, 1, 2)) if on else None

    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Image embedding `[1, 256, 64, 64]` and the projected high-resolution maps, float32."""
        x = prepare(image, self.ctx.io, self.ctx.params.image_size)
        out = None if self.encoder_graph is None or not x.is_cuda else self.encoder_graph.run((x.device,), x)
        return self.encoder(x) if out is None else out

    def _encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.encoder(x)

    def release_graphs(self) -> None:
        """Free the encoder and prompt-decode CUDA graphs and their memory pools (they are captured again)."""
        for graphs in (self.encoder_graph, self.decode_graphs):
            if graphs is not None:
                graphs.release()


RUNNERS = {"portable": Portable, "kernels": Kernels}  # MLX: `mlx.py`
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("embed",), net_attr="trunk")}
