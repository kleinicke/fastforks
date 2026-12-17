"""LoopMap recurrent geometry with adaptive stopping and optional host offload."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fastforks._core.errors import OptionsError
from fastforks._core.patch import override
from fastforks._core.tracing import in_onnx_export
from fastforks.multiview._dense import fuse_pyramid
from fastforks.multiview._runner import Context, Forward, Runner, invert
from fastforks.multiview._weights import assign_inference_weights, pack_autocast_projections
from fastforks.shared.rope2d import rotate_halves_
from fastforks.shared.sine_position import add_uv_table_, eager_uv, uv_table

from .net import LoopMap
from .net.adaptive_stopping import AdaptiveStoppingConfig
from .net.camera import encoding_to_camera
from .net.heads.dense_head import DenseHead, custom_interpolate
from .net.layers.attention import SelfAttention
from .net.loopmap import LatentReplayInputs
from .net.memory_efficient_inference import (
    MIN_CHUNK_TOKENS,
    MemoryEfficientInference,
    RetainedOutputs,
    run_register_block,
)


@dataclass(frozen=True)
class Params:
    """Inference resolution, refinement budget and memory schedule."""

    long_side: int
    max_steps: int
    cutoff: float
    offload: bool
    chunk_tokens: int

    def schedule(self) -> MemoryEfficientInference | None:
        """Choose ordinary inference, device-only chunking or chunking with host storage."""
        if self.chunk_tokens and self.chunk_tokens < MIN_CHUNK_TOKENS:
            msg = f"LoopMap chunk_tokens must be zero or at least {MIN_CHUNK_TOKENS}"
            raise OptionsError(msg)
        if not (self.chunk_tokens or self.offload):
            return None
        return MemoryEfficientInference(
            chunk_tokens=self.chunk_tokens or MemoryEfficientInference().chunk_tokens,
            host_offload_above_patches=0 if self.offload else None,
        )


def _position(  # noqa: PLR0913 - upstream DenseHead signature
    self: DenseHead,
    x: torch.Tensor,
    width: int,
    height: int,
    ratio: float = 0.1,
    *,
    position_cache: dict[tuple, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Share compact coordinates within one decode, including a shorter final group."""
    if not eager_uv(x):
        return DenseHead._apply_pos_embed(self, x, width, height, ratio, position_cache=position_cache)  # noqa: SLF001
    key = (tuple(x.shape[1:]), width, height, x.dtype, x.device, ratio)
    table = None if position_cache is None else position_cache.get(key)
    if table is None:
        table = uv_table(x, width / height, ratio, coord_dtype=x.dtype)
        if position_cache is not None:
            position_cache[key] = table
    return add_uv_table_(x, table)


def _scratch(self: DenseHead, features: list[torch.Tensor]) -> torch.Tensor:
    if eager_uv(features[0]):
        return fuse_pyramid(self.scratch, features, custom_interpolate)
    return DenseHead.scratch_forward(self, features)


class Portable(Runner):
    """Decode the selected refinement into reference-relative cameras and depth."""

    Params = Params
    dtypes = ("float32", "bfloat16")

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint into its inference network."""
        super().__init__(ctx)
        if ctx.params.long_side % 16:
            msg = "LoopMap long_side must be a multiple of 16"
            raise OptionsError(msg)
        schedule = ctx.params.schedule()
        self.stopping = AdaptiveStoppingConfig(max_steps=ctx.params.max_steps, cutoff=ctx.params.cutoff)
        with torch.device("meta"):
            self.net = LoopMap()
        # The checkpoint omits the two constant ImageNet buffers.
        encoder = self.net.image_encoder
        encoder.use_bf16 = self.net.aggregator.use_bf16 = ctx.dtype == "bfloat16"
        encoder._image_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 1, 3, 1, 1)  # noqa: SLF001 - upstream buffer
        encoder._image_std = torch.tensor((0.229, 0.224, 0.225)).view(1, 1, 3, 1, 1)  # noqa: SLF001 - upstream buffer
        state = {k: v for k, v in ctx.state_dict().items() if not k.startswith("dense_head.proj_conf.")}
        if ctx.device.type == "cuda" and ctx.dtype == "bfloat16":
            pack_autocast_projections(encoder)
            pack_autocast_projections(self.net.aggregator)
            assign_inference_weights(self.net, state, ctx.device, ())
        else:
            self.net.load_state_dict(state, strict=True, assign=True)
        self.net.to(ctx.device).eval().requires_grad_(requires_grad=False)
        self.net.memory_efficient_inference = schedule
        if ctx.device.type == "cuda":
            override(self.net.dense_head, _position, "_apply_pos_embed")
            override(self.net.dense_head, _scratch, "scratch_forward")
        if ctx.device.type == "cuda" and ctx.dtype == "bfloat16":
            for layer in self.net.modules():
                if isinstance(layer, SelfAttention):
                    override(layer, _portable_qk, "attention_qk")
        if schedule is not None and ctx.device.type == "cuda" and ctx.dtype == "bfloat16":
            override(self.net, _chunked_step, "refine_latent_once")
        elif ctx.params.offload and ctx.device.type == "cuda":
            override(self.net, _offloaded_step, "refine_latent_once")

    def __call__(
        self,
        images: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        cam_to_world: torch.Tensor | None = None,
        depth_range: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict all views of one scene."""
        del intrinsics, cam_to_world, depth_range
        return self._predict(images)

    def resize(self, images: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        """Resize each view to the network's patch grid."""
        h, w = images.shape[-2:]
        scale = self.ctx.params.long_side / max(h, w)
        hn, wn = (16 * max(1, math.floor(v * scale / 16 + 0.5)) for v in (h, w))
        if (h, w) != (hn, wn):
            images = F.interpolate(images, (hn, wn), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        return images, hn, wn

    def _predict(
        self, images: torch.Tensor, encode: Callable[[torch.Tensor], torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        h, w = images.shape[-2:]
        images, hn, wn = self.resize(images)
        replay = None
        if encode is not None:
            # Patch tokens depend only on each image. Camera/register tokens depend on its position in this window.
            patches = encode(images[None])
            special = self.net.special_tokens(1, len(images))
            replay = LatentReplayInputs(torch.cat((special, patches), dim=1)[None])
        pose, depth = self._endpoint(images[None], replay)
        ext, k = encoding_to_camera(pose.float(), (hn, wn))
        assert k is not None  # noqa: S101 - encoding_to_camera builds intrinsics by default
        k = k[0]
        k[:, :2, 2] += 0.5
        k[:, 0] *= w / wn
        k[:, 1] *= h / hn
        k[:, :2, 2] -= 0.5
        w2c = torch.eye(4, device=ext.device).repeat(ext.shape[1], 1, 1)
        w2c[:, :3] = ext[0]
        c2w = w2c[:1] @ invert(w2c)
        depth = depth[0].float()
        if (h, w) != (hn, wn):
            depth = F.interpolate(depth[:, None], (h, w), mode="bilinear", align_corners=False)[:, 0]
        return {
            "depth": depth.to(images.device),
            "intrinsics": k.to(images.device),
            "cam_to_world": c2w.to(images.device),
        }

    def _endpoint(
        self, images: torch.Tensor, replay: LatentReplayInputs | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A fixed budget only needs the final decode and no per-pass host decisions."""
        if self.stopping.cutoff > 0 and self.stopping.max_steps > 1:
            pred = self.net(images, stopping=self.stopping, replay_inputs=replay)
            return pred.pose_enc, pred.depth
        if replay is None:
            replay = self.net.initialize_latent_state(images)
        state = None
        for _ in range(self.stopping.max_steps - 1):
            # Only the final pass supplies dense features to the output heads.
            _, _, state = self.net.refine_latent_once(images, replay, state, retained_outputs="none")
        features, start, _ = self.net.refine_latent_once(images, replay, state)
        return self.net.decode_refinement(images, features, start)

    def module(self) -> torch.nn.Module:
        """Expose the portable inference module."""
        return Forward(self.net, lambda _net, *inputs: self(*inputs))

    @property
    def encoded_scene(self) -> Callable[..., dict[str, torch.Tensor]] | None:
        """Chunked encoders must not materialize a full group to populate the feature cache."""
        return self._predict if self.net.memory_efficient_inference is None else None

    encoded_video_window = encoded_scene

    def encode_views(self, images: torch.Tensor) -> torch.Tensor:
        """Return the independent patch features; retain no cross-window state on the runner."""
        return self.net.image_encoder(images)


def _projection(
    x: torch.Tensor, norm: torch.nn.Module | None, rope: tuple[torch.Tensor, torch.Tensor] | None
) -> torch.Tensor:
    """Normalize in token order, rotate the patch suffix and pass the result to BF16 SDPA."""
    if norm is not None:
        # Keep adjacent heads together when LayerNorm materializes its input from the packed QKV.
        x = norm(x.transpose(1, 2)).transpose(1, 2)
    if rope is not None:
        sin, cos = rope
        # The normalization output is private. Without normalization, never mutate an input QKV view.
        x = x.to(sin.dtype, copy=norm is None and x.dtype == sin.dtype)
        rotate_halves_(x[:, :, x.shape[-2] - sin.shape[-2] :], sin, cos)
    return x.bfloat16()


def _portable_qk(
    layer: SelfAttention, q: torch.Tensor, k: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one operand at a time so Q can be narrowed before expanding K."""
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or in_onnx_export()
        or torch.is_grad_enabled()
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or not torch.is_autocast_enabled("cuda")
        or torch.get_autocast_dtype("cuda") != torch.bfloat16
    ):
        return SelfAttention.attention_qk(layer, q, k, rope)
    return _projection(q, layer.q_norm, rope), _projection(k, layer.k_norm, rope)


def _chunked_step(
    net: LoopMap,
    images: torch.Tensor,
    replay_inputs: LatentReplayInputs,
    latent_state: torch.Tensor | None,
    retained_outputs: RetainedOutputs = "dense",
) -> tuple[list[torch.Tensor | None], int, torch.Tensor]:
    """Use bounded global blocks for the standard single-scene inference schedule."""
    config = net.memory_efficient_inference
    original = replay_inputs.original_tokens
    if (
        config is None
        or torch.compiler.is_compiling()
        or net.training
        or net.aggregator.training
        or torch.is_grad_enabled()
        or net.sequence_parallel_inference is not None
        or retained_outputs not in ("dense", "none")
        or not images.is_cuda
        or images.shape[0] != 1
        or original.shape[:2] != images.shape[:2]
        or original.shape[-1] != net.embed_dim
        or original.dtype != torch.float32
        or not net.aggregator.use_bf16
        or original.shape[1] * original.shape[2] <= config.chunk_tokens
        or (latent_state is not None and (latent_state.shape != original.shape or latent_state.dtype != torch.float32))
    ):
        return _offloaded_step(net, images, replay_inputs, latent_state, retained_outputs)
    from ._chunked import refine  # noqa: PLC0415 - chunked inference only

    return refine(net, images, original, latent_state, dense=retained_outputs == "dense")


def _offloaded_step(
    net: LoopMap,
    images: torch.Tensor,
    replay_inputs: LatentReplayInputs,
    latent_state: torch.Tensor | None,
    retained_outputs: RetainedOutputs = "dense",
) -> tuple[list[torch.Tensor | None], int, torch.Tensor]:
    """Run a single local scene, keeping the latent separate from the optional dense features."""
    original = replay_inputs.original_tokens
    config = net.memory_efficient_inference
    batch, frames, length, width = original.shape
    if (
        torch.compiler.is_compiling()
        or net.training
        or torch.is_grad_enabled()
        or net.sequence_parallel_inference is not None
        or retained_outputs not in ("dense", "none")
        or batch != 1
        or config is None
        or not images.is_cuda
        or original.device.type != "cpu"
        or frames * length > config.chunk_tokens
    ):
        return LoopMap.refine_latent_once(net, images, replay_inputs, latent_state, retained_outputs)
    # Use the same one-chunk attention geometry as the memory-efficient schedule.
    tokens = original.to(images.device)
    if latent_state is not None:
        with torch.autocast(images.device.type, enabled=False):
            tokens = net._fuse_tokens(tokens.float(), latent_state.to(images.device).float())  # noqa: SLF001 - released projection
    agg = net.aggregator
    grid = (images.shape[-2] // net.patch_size, images.shape[-1] // net.patch_size)
    outputs: list[torch.Tensor | None] = [None] * agg.depth
    with torch.autocast("cuda", torch.bfloat16, enabled=agg.use_bf16, cache_enabled=False):
        rope = agg.patch_rope(grid, images.device)
        for i, (frame, inter) in enumerate(zip(agg.frame_blocks, agg.inter_frame_blocks, strict=True)):
            tokens = frame(tokens.view(frames, length, width), rope).view(batch, frames, length, width)
            save = retained_outputs == "dense" and i in agg.cached_layer_indices
            if agg.inter_frame_attention_types[i] == "global":
                updated = inter(tokens.view(batch, frames * length, width), None).view_as(tokens)
            else:
                # A register block changes only the prefix. Preserve the old prefix only for a cached pair.
                updated = tokens.clone() if save else tokens
                run_register_block(inter, updated, agg.patch_token_start)
            if save:
                # Pack before transferring. Two strided host writes serialize every cached layer.
                outputs[i] = torch.cat((tokens, updated), dim=-1).to(original.device, non_blocking=True)
            tokens = updated
    # The blocking transfer on the same stream also completes all preceding dense downloads.
    return outputs, net.patch_token_start, tokens.cpu()


RUNNERS = {"portable": Portable}
