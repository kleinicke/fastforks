"""LoopMap recurrent geometry with adaptive stopping and optional host offload."""

import math
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError, OptionsError
from fastforks._core.patch import override
from fastforks._core.tracing import in_onnx_export
from fastforks.multiview._dense import fuse_pyramid
from fastforks.multiview._runner import Context, Forward, Runner, invert, resize_views
from fastforks.multiview._weights import assign_inference_weights, pack_autocast_projections
from fastforks.multiview.models.vggt_omega import model as vggt_omega
from fastforks.shared.rope2d import rotate_halves_
from fastforks.shared.sine_position import add_uv_table_, eager_uv, uv_table

from .net import LoopMap
from .net.adaptive_stopping import AdaptiveStopping, AdaptiveStoppingConfig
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
from .params import Params as LoadOptions
from .sampled import DENSE_TOKENS, Sampler


@dataclass(frozen=True)
class Params(LoadOptions):
    """Inference resolution, refinement budget and memory schedule."""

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


def _network(ctx: Context) -> tuple[LoopMap, dict[str, torch.Tensor]]:
    """The network without weights and its checkpoint."""
    with torch.device("meta"):
        net = LoopMap()
    # The checkpoint omits the two constant ImageNet buffers.
    encoder = net.image_encoder
    encoder._image_mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 1, 3, 1, 1)  # noqa: SLF001 - upstream buffer
    encoder._image_std = torch.tensor((0.229, 0.224, 0.225)).view(1, 1, 3, 1, 1)  # noqa: SLF001 - upstream buffer
    return net, {k: v for k, v in ctx.state_dict().items() if not k.startswith("dense_head.proj_conf.")}


class _Loop(Runner):
    """Decode the selected refinement into reference-relative cameras and depth."""

    uint8_input = True
    mixed_sizes = True
    Params = Params
    net: LoopMap

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        if ctx.params.long_side % 16:
            msg = "LoopMap long_side must be a multiple of 16"
            raise OptionsError(msg)
        self.stopping = AdaptiveStoppingConfig(max_steps=ctx.params.max_steps, cutoff=ctx.params.cutoff)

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
        return resize_views(images, (hn, wn)), hn, wn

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
        """The pose encodings and depth of the pass at which the loop stops."""
        raise NotImplementedError


class Portable(_Loop):
    """The upstream network in PyTorch."""

    dtypes = ("float32", "bfloat16")

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint into its inference network."""
        super().__init__(ctx)
        schedule = ctx.params.schedule()
        self.net, state = _network(ctx)
        encoder = self.net.image_encoder
        encoder.use_bf16 = self.net.aggregator.use_bf16 = ctx.dtype == "bfloat16"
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


_sampler: ContextVar[Sampler | None] = ContextVar("loopmap_sampler", default=None)


class _Blocks(vggt_omega.Kernels):
    """VGGT-Omega's fp16 blocks, kernels and heads with LoopMap's weights: the two networks have the same layers."""

    def network(self, ctx: Context) -> LoopMap:
        """LoopMap's network, its image encoder where VGGT-Omega has it."""
        net, state = _network(ctx)
        net.load_state_dict(state, strict=True, assign=True)
        agg: Any = net.aggregator
        encoder = net.image_encoder
        agg.patch_embed, agg.patch_size = encoder.patch_embed, net.patch_size
        agg.register_buffer("_resnet_mean", encoder._image_mean, persistent=False)  # noqa: SLF001 - upstream buffer
        agg.register_buffer("_resnet_std", encoder._image_std, persistent=False)  # noqa: SLF001 - upstream buffer
        return net.eval().requires_grad_(requires_grad=False)

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        """The sampled attention between many views (its scale is in `q`), else VGGT-Omega's."""
        sampler = _sampler.get()
        if sampler is None or q.shape[1] != sampler.count * sampler.views.tokens:
            return super().attention(q, k, v, scale)
        return sampler(q[0], k[0], v[0])


class Kernels(_Loop):
    """The loop over VGGT-Omega's blocks and kernels; the residual stream, the token fusion and the rule stay fp32."""

    replays = False  # no CUDA graphs

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint into VGGT-Omega's prepared blocks."""
        super().__init__(ctx)
        if ctx.params.schedule() is not None:
            msg = "LoopMap's kernels keep all views on the GPU in one piece: offload and chunk_tokens are portable's"
            raise BackendUnavailableError(msg)  # mode="auto" falls back to portable
        self.blocks = _Blocks(replace(ctx, params=vggt_omega.Params(area_side=ctx.params.long_side)))
        self.net = self.blocks.net

    def _predict(
        self, images: torch.Tensor, encode: Callable[[torch.Tensor], torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        with torch.autocast("cuda", enabled=False):
            return super()._predict(images, encode or self.encode_views)

    def _endpoint(
        self, images: torch.Tensor, replay: LatentReplayInputs | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`LoopMap.forward` for one scene; above `DENSE_TOKENS` tokens its global attention is sampled."""
        assert replay is not None  # noqa: S101 - `_predict` always encodes
        views, tokens = replay.original_tokens.shape[1:3]
        if views * tokens <= DENSE_TOKENS:
            return self._refine(images, replay)
        kinds = list(self.net.aggregator.inter_frame_attention_types)
        used = _sampler.set(Sampler(views, tokens, self.net.patch_token_start, kinds.count("global")))
        try:
            return self._refine(images, replay)
        finally:
            _sampler.reset(used)

    def _refine(self, images: torch.Tensor, replay: LatentReplayInputs) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine until the rule fires, then decode that pass."""
        original, blocks, cfg = replay.original_tokens, self.blocks, self.stopping
        (h, w), patch = images.shape[-2:], self.net.patch_size
        rule = AdaptiveStopping(cfg, 1, images.device)
        step, latent = 0, None
        while True:
            step += 1
            last = step == cfg.max_steps
            features, special, latent = blocks.alternate(
                original if latent is None else self.net._fuse_tokens(original, latent),  # noqa: SLF001
                h // patch,
                w // patch,
                dense=last or (cfg.cutoff > 0 and step > cfg.patience),  # no decode where the rule cannot fire
            )
            if last or (cfg.cutoff > 0 and rule.update(latent, self.net.patch_token_start, step)):
                pose = self.net.camera_head([special], patch_token_start=special.shape[2])
                views, size = images.shape[1], blocks.dense_chunk
                depth = [blocks.dense_logits(features, i, min(i + size, views), h, w) for i in range(0, views, size)]
                return pose, torch.cat(depth)[:, 0].exp_()[None]
            del features  # before the next pass makes its own

    @property
    def encoded_scene(self) -> Callable[..., dict[str, torch.Tensor]]:
        """`reconstruct_groups` and `video_scene` reuse the image tokens."""
        return self._predict

    encoded_video_window = encoded_scene

    def encode_views(self, images: torch.Tensor) -> torch.Tensor:
        """Return the independent patch features."""
        return self.blocks.encode_views(images)


RUNNERS = {"portable": Portable, "kernels": Kernels}
