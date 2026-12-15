"""SAM 3.1 Object Multiplex inference modules, following facebookresearch/sam3 at 0570b3a.

The interactive decoder uses the SAM 2 two-way transformer. Propagation runs the same
two-way transformer over one set of tokens for each bucket of sixteen object slots.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.promptable_segmentation.models.sam2.net.mask_decoder import MaskDecoder
from fastforks.promptable_segmentation.models.sam2.net.memory_encoder import CXBlock, Fuser
from fastforks.promptable_segmentation.models.sam2.net.position_encoding import (
    PositionEmbeddingRandom,
    apply_rotary_enc,
)
from fastforks.promptable_segmentation.models.sam2.net.prompt_encoder import PromptEncoder
from fastforks.promptable_segmentation.models.sam2.net.sam2_utils import LayerNorm2d, MLP
from fastforks.promptable_segmentation.models.sam2.net.transformer import TwoWayTransformer

from .sam3 import DIM, GRID


if TYPE_CHECKING:
    from collections.abc import Callable

SLOTS = 16
HEADS = 8
MASKS = 3


def _transformer() -> TwoWayTransformer:
    return TwoWayTransformer(depth=2, embedding_dim=DIM, mlp_dim=2048, num_heads=HEADS)


class MultiplexDecoder(nn.Module):
    """Propagation decoder with a separate token for each of three masks per object slot."""

    def __init__(self) -> None:
        super().__init__()
        self.transformer = _transformer()
        self.iou_token = nn.Embedding(SLOTS, DIM)
        self.obj_score_token = nn.Embedding(SLOTS, DIM)
        self.mask_tokens = nn.Embedding(SLOTS * MASKS, DIM)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(DIM, 64, 2, 2), LayerNorm2d(64), nn.GELU(), nn.ConvTranspose2d(64, 32, 2, 2), nn.GELU()
        )
        self.conv_s0 = nn.Conv2d(DIM, 32, 1)
        self.conv_s1 = nn.Conv2d(DIM, 64, 1)
        self.iou_prediction_head = MLP(DIM, DIM, MASKS, 3)
        self.pred_obj_score_head = MLP(DIM, DIM, 1, 3)
        self.output_hypernetworks_mlps = nn.ModuleList(MLP(DIM, DIM, 32, 3) for _ in range(MASKS))

    def activate_upscale(self, features):
        """Normalize and activate the first upsampled feature map before the next convolution."""
        return self.output_upscaling[2](self.output_upscaling[1](features))

    def forward(self, image, pe, high_res, slot_embedding, slots=SLOTS):
        """Return the best mask, pointer token and object logit of each slot."""
        batch = image.shape[0]
        mask_tokens = self.mask_tokens.weight.view(SLOTS, MASKS, DIM) + slot_embedding.unsqueeze(2)
        prefix = torch.cat((self.obj_score_token.weight, self.iou_token.weight)).expand(batch, -1, -1)
        tokens = torch.cat((prefix, mask_tokens.flatten(1, 2)), dim=1)
        hs, src = self.transformer(image, pe.expand_as(image), tokens)
        obj, iou, mask = hs.split([SLOTS, SLOTS, SLOTS * MASKS], dim=1)
        # All slots participate in attention; only live slots need output heads.
        scores = self.pred_obj_score_head(obj[:, :slots])
        best = self.iou_prediction_head(iou[:, :slots]).argmax(-1)
        mask = mask.unflatten(1, (SLOTS, MASKS))[:, :slots]
        selected = best[..., None, None].expand(-1, -1, 1, DIM)
        token = mask.gather(2, selected).squeeze(2)
        # Interpolate and multiply only the winning mask per slot. The upstream
        # IoU head chooses the winner independently of the mask logits.
        hyper = torch.stack([mlp(mask[:, :, i]) for i, mlp in enumerate(self.output_hypernetworks_mlps)], dim=2)
        weights = hyper.gather(2, best[..., None, None].expand(-1, -1, 1, 32)).squeeze(2)
        conv1, _, _, conv2, act2 = self.output_upscaling
        up = self.activate_upscale(conv1(src.transpose(1, 2).reshape_as(image)) + high_res[1])
        up = act2(conv2(up) + high_res[0])
        logits = (weights @ up.flatten(2)).reshape(batch, slots, *up.shape[2:])
        return logits, token, scores


class MaskDownsampler(nn.Module):
    """Encode sixteen masks and their sixteen conditioning flags as a single feature map."""

    def __init__(self) -> None:
        super().__init__()
        inc = 2 * SLOTS
        layers = []
        for out in (16, 64, 256, 1024):
            layers.extend((nn.Conv2d(inc, out, 3, 2, 1), LayerNorm2d(out), nn.GELU()))
            inc = out
        self.encoder = nn.Sequential(*layers, nn.Conv2d(inc, DIM, 1))

    def forward(self, masks, slots, conditioning):
        # Resize only live object channels. Empty slots and conditioning flags
        # are spatial constants, so their values survive bilinear resizing.
        masks = F.interpolate(masks.float(), size=(1152, 1152), mode="bilinear", antialias=True, align_corners=False)
        objects, _, height, width = masks.shape
        missing = (-objects) % slots
        if missing:
            masks = F.pad(masks, (0, 0, 0, 0, 0, 0, 0, missing))
        x = masks.reshape(-1, slots, height, width)
        return self.encode(x, conditioning)

    def encode(self, x, conditioning):
        slots, height, width = x.shape[1:]
        first = self.encoder[0]
        if conditioning is None:
            # All conditioning channels and the unused slots are zero.
            x = F.conv2d(x, first.weight[:, :slots], first.bias, first.stride, first.padding)
        else:
            if slots < SLOTS:
                x = F.pad(x, (0, 0, 0, 0, 0, SLOTS - slots))
            flags = conditioning[..., None].expand(-1, -1, height, width)
            x = first(torch.cat((x, flags), dim=1))
        for layer in list(self.encoder)[1:]:
            x = layer(x)
        return x


def non_overlap(masks: torch.Tensor) -> torch.Tensor:
    """Retain the winning logit at each pixel and suppress overlapping objects."""
    if len(masks) == 1:
        return masks
    keep = masks.argmax(0, keepdim=True) == torch.arange(len(masks), device=masks.device)[:, None, None, None]
    return torch.where(keep, masks, masks.clamp(max=-10))


class MaskMemory(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mask_downsampler = MaskDownsampler()
        self.pix_feat_proj = nn.Conv2d(DIM, DIM, 1)
        self.fuser = Fuser(CXBlock(DIM, kernel_size=7, padding=3), 2)

    def from_initial(self, image, low, slots, valid, batch_size):
        high = F.interpolate(low.float(), (1008, 1008), mode="bilinear", align_corners=False)
        high = non_overlap(high).sigmoid_().mul_(2).sub_(1)
        return [
            self(image, masks, slots, flags)
            for masks, flags in zip(high.split(batch_size * slots), valid.split(batch_size), strict=True)
        ]

    def from_logits(self, image, low, slots):
        """Encode a propagation frame with all conditioning channels zero."""
        high = F.interpolate(low.float(), (1008, 1008), mode="bilinear", align_corners=False)
        return self(image, high.sigmoid_().mul_(2).sub_(1), slots, None)

    def forward(self, image, masks, slots, conditioning):
        return self.fuser(self.pix_feat_proj(image) + self.mask_downsampler(masks, slots, conditioning))


def _attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rope: torch.Tensor, pointers: int = 0
) -> torch.Tensor:
    def split(t):
        return t.unflatten(-1, (HEADS, DIM // HEADS)).transpose(1, 2)

    q, k, v = split(q), split(k), split(v)
    n = k.shape[2] - pointers
    q, spatial = apply_rotary_enc(q, k[:, :, :n], rope, repeat_freqs_k=n != q.shape[2])
    k = torch.cat((spatial, k[:, :, n:]), dim=2) if pointers else spatial
    # Equal batch sizes keep the fused SDPA backend eligible. Implicit broadcasting
    # falls back to materializing a full query-by-memory score tensor.
    if q.shape[0] != k.shape[0]:
        q = q.expand(k.shape[0], -1, -1, -1).contiguous()
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


def _cross_attention(q, image_keys, memory_keys, pos, value, rope, pointers):
    return _attention(q, image_keys + memory_keys + pos, value, rope, pointers)


def _linear_gelu(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return F.gelu(layer(x))


def _linear_residual(layer: nn.Linear, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    return residual + layer(x)


class MemoryLayer(nn.Module):
    """Decoupled image and bucket projections from the released four-layer memory transformer."""

    def __init__(self) -> None:
        super().__init__()
        self.attend: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor] = _attention
        self.cross: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor
        ] = _cross_attention
        self.self_attn_q_proj = nn.Linear(DIM, DIM)
        self.self_attn_k_proj = nn.Linear(DIM, DIM)
        self.self_attn_v_proj = nn.Linear(DIM, DIM)
        self.self_attn_out_proj = nn.Linear(DIM, DIM)
        self.cross_attn_q_proj = nn.Linear(DIM, DIM)
        self.cross_attn_k_proj = nn.Linear(DIM, DIM)
        self.cross_attn_v_proj = nn.Linear(DIM, DIM)
        self.cross_attn_out_proj = nn.Linear(DIM, DIM)
        self.image_cross_attn_q_proj = nn.Linear(DIM, DIM)
        self.image_cross_attn_k_proj = nn.Linear(DIM, DIM)
        self.activate: Callable[[nn.Linear, torch.Tensor], torch.Tensor] = _linear_gelu
        self.project_residual: Callable[[nn.Linear, torch.Tensor, torch.Tensor], torch.Tensor] = _linear_residual
        self.linear1 = nn.Linear(DIM, 2048)
        self.linear2 = nn.Linear(2048, DIM)
        self.norm1 = nn.LayerNorm(DIM)
        self.norm2 = nn.LayerNorm(DIM)
        self.norm3 = nn.LayerNorm(DIM)

    def forward(self, x, image, memory, memory_image, memory_pos, rope, pointers):
        z = self.norm1(x)
        z = self.attend(self.self_attn_q_proj(z), self.self_attn_k_proj(z), self.self_attn_v_proj(z), rope, 0)
        x = self.project_residual(self.self_attn_out_proj, z, x)
        q = self.image_cross_attn_q_proj(image) + self.cross_attn_q_proj(self.norm2(x))
        attended = self.cross(
            q,
            self.image_cross_attn_k_proj(memory_image),
            self.cross_attn_k_proj(memory),
            memory_pos,
            self.cross_attn_v_proj(memory),
            rope,
            pointers,
        )
        x = self.project_residual(self.cross_attn_out_proj, attended, x)
        return self.project_residual(self.linear2, self.activate(self.linear1, self.norm3(x)), x)


class MemoryEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.precast_bf16 = False
        self.layers = nn.ModuleList(MemoryLayer() for _ in range(4))
        self.norm = nn.LayerNorm(DIM)

    def forward(self, image, pos, memory, memory_image, memory_pos, rope, pointers):
        # The first self-attention sees the same image in every bucket. Cross-attention
        # introduces the bucket dimension when it reads the independent object memories.
        x = image + 0.1 * pos
        # The CUDA kernels use bf16 projections in all four layers. Keep the residual above in fp32.
        if self.precast_bf16:
            image, memory, memory_image = image.bfloat16(), memory.bfloat16(), memory_image.bfloat16()
        for layer in self.layers:
            x = layer(x, image, memory, memory_image, memory_pos, rope, pointers)
        return self.norm(x)


class MultiplexTrackerModel(nn.Module):
    """SAM 3.1 tracker heads and memory modules, with native checkpoint names."""

    def __init__(self) -> None:
        super().__init__()
        self.maskmem_tpos_enc = nn.Parameter(torch.zeros(7, 1, 1, DIM))
        self.interactivity_no_mem_embed = nn.Parameter(torch.zeros(1, 1, DIM))
        self.no_obj_embed_spatial = nn.Parameter(torch.zeros(SLOTS, DIM))
        self.output_valid_embed = nn.Parameter(torch.zeros(SLOTS, DIM))
        self.output_invalid_embed = nn.Parameter(torch.zeros(SLOTS, DIM))
        self.interactive_mask_downsample = nn.Conv2d(1, 1, 4, 4)
        self.memory_attention = MemoryEncoder()
        self.maskmem_backbone = MaskMemory()
        self.no_obj_ptr_linear = nn.Linear(DIM, DIM)
        self.image_pe_layer = PositionEmbeddingRandom(DIM // 2)
        self.interactive_sam_prompt_encoder = PromptEncoder(DIM, (GRID, GRID), (1008, 1008), 16)
        self.interactive_sam_mask_decoder = MaskDecoder(
            transformer_dim=DIM,
            transformer=_transformer(),
            use_high_res_features=True,
            pred_obj_scores=True,
            pred_obj_scores_mlp=True,
            use_multimask_token_for_obj_ptr=True,
            dynamic_multimask_via_stability=True,
        )
        self.sam_mask_decoder = MultiplexDecoder()
        self.obj_ptr_proj = MLP(DIM, DIM, DIM, 3)
        self.interactive_obj_ptr_proj = MLP(DIM, DIM, DIM, 3)
        self.obj_ptr_tpos_proj = nn.Linear(DIM, DIM)
