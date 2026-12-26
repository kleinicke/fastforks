"""EdgeTAM video tracking: SAM 2.1's tracker (`sam2.video`) with EdgeTAM's small memory (`configs/edgetam.yaml`).

What differs from SAM 2.1: a perceiver turns each 64 x 64 memory map into 256 global and 16 x 16 windowed latents, the
memory attention has 2 layers instead of 4, the rotary encoding of the keys covers the windowed latents only, and
object pointers get no temporal encoding and absent objects no embedding of their own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks.promptable_segmentation.models.sam2.video import DIM, MEM_DIM, NUM_MASKMEM, Tracker
from fastforks.shared.sam2.net.memory_attention import MemoryAttention, MemoryAttentionLayer
from fastforks.shared.sam2.net.memory_encoder import CXBlock, Fuser, MaskDownSampler, MemoryEncoder
from fastforks.shared.sam2.net.perceiver import PerceiverResampler
from fastforks.shared.sam2.net.position_encoding import PositionEmbeddingSine, compute_axial_cis
from fastforks.shared.sam2.net.sam2_utils import MLP
from fastforks.shared.sam2.net.transformer import RoPEAttention
from fastforks.shared.spatial_rope import add_linear, rotate_projection_

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from fastforks.shared.cuda_graphs import GraphCache

LATENTS = 256  # fixed: global latents per memory frame, and as many windowed ones
SIDE = 16  # fixed: side of the grid of windowed latents
VIDEO_KEYS = (
    "mask_downsample.",
    "maskmem_tpos_enc",
    "memory_attention.",
    "memory_encoder.",
    "no_obj_ptr",
    "obj_ptr_proj.",
    "spatial_perceiver.",
)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if q.shape[0] != k.shape[0]:  # one image for all objects
        q = q.expand(k.shape[0], -1, -1).contiguous()
    return F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]


class GridAttention(RoPEAttention):
    """Upstream `RoPEAttention` / `RoPEAttentionv2` (one head) with separate rotation tables of queries and keys.

    Keys: the rotated tokens first (whole grids of `key_side`^2), then `num_k_exclude_rope` others.
    """

    def __init__(self, side: int, key_side: int, **kw: int) -> None:
        """Queries on a `side`^2 grid."""
        super().__init__(feat_sizes=(side, side), embedding_dim=DIM, num_heads=1, downsample_rate=1, dropout=0.1, **kw)
        self.tables: tuple[Any, Any] = (self.freqs_cis, compute_axial_cis(DIM, key_side, key_side))
        self.rotate: Callable[[torch.Tensor, Any, int], object] = rotate_projection_
        self.attend: Callable[..., torch.Tensor] = _attend

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_k_exclude_rope: int = 0,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attention `[B, Q, 256]` over `[B, K, kv_in_dim]`; `residual` is added (kernels)."""
        q, k, v = self.q_proj(q), self.k_proj(k), self.v_proj(v)
        self.rotate(q, self.tables[0], q.shape[1])
        self.rotate(k, self.tables[1], k.shape[1] - num_k_exclude_rope)
        y = self.attend(q, k, v)
        return self.out_proj(y) if residual is None else add_linear(self.out_proj, y, residual)


class VideoModules(torch.nn.Module):
    """The video modules of upstream `SAM2Base` for EdgeTAM (same state-dict names)."""

    def __init__(self, tokens: int) -> None:
        """Upstream `edgetam.yaml` (untrained); `tokens` = the image-embedding side."""
        super().__init__()
        layer = MemoryAttentionLayer(
            activation="relu",
            cross_attention=GridAttention(tokens, SIDE, kv_in_dim=MEM_DIM),
            d_model=DIM,
            dim_feedforward=2048,
            dropout=0.1,
            pos_enc_at_attn=False,
            pos_enc_at_cross_attn_keys=True,
            pos_enc_at_cross_attn_queries=False,
            self_attention=GridAttention(tokens, tokens),
        )
        self.memory_attention = MemoryAttention(d_model=DIM, pos_enc_at_input=True, layer=layer, num_layers=2)
        self.memory_encoder = MemoryEncoder(
            out_dim=MEM_DIM,
            mask_downsampler=MaskDownSampler(kernel_size=3, stride=2, padding=1),
            fuser=Fuser(CXBlock(dim=DIM, kernel_size=7, padding=3, layer_scale_init_value=1e-6), num_layers=2),
            position_encoding=PositionEmbeddingSine(num_pos_feats=MEM_DIM, normalize=True, temperature=10000),
        )
        self.spatial_perceiver = PerceiverResampler(
            dim=MEM_DIM,
            depth=2,
            dim_head=MEM_DIM,
            heads=1,
            num_latents=LATENTS,
            num_latents_2d=SIDE * SIDE,
            hidden_dropout_p=0.0,
            attention_dropout_p=0.0,
            pos_enc_at_key_value=True,
            position_encoding=PositionEmbeddingSine(num_pos_feats=MEM_DIM, normalize=True, temperature=10000),
            use_self_attn=True,
        )
        self.mask_downsample = torch.nn.Conv2d(1, 1, kernel_size=4, stride=4)
        self.maskmem_tpos_enc = torch.nn.Parameter(torch.zeros(NUM_MASKMEM, 1, 1, MEM_DIM))
        self.no_obj_ptr = torch.nn.Parameter(torch.zeros(1, DIM))
        self.obj_ptr_proj = MLP(DIM, DIM, DIM, 3)

    @classmethod
    def load(cls, state: dict[str, torch.Tensor], tokens: int, what: str) -> VideoModules:
        """The video modules from the full EdgeTAM checkpoint `state`."""
        mods = cls(tokens)
        load_strict(mods, {k: v for k, v in state.items() if k.startswith(VIDEO_KEYS)}, what)
        return mods.eval()


class EdgeTracker(Tracker):
    """SAM 2's tracking loop with memory frames of `2 * LATENTS` tokens: the bank holds `[P, 512, 64]` per frame."""

    m: VideoModules
    encode_graphs: GraphCache | None = None  # kernels: `latents` of (features, mask logits) per number of objects

    def __init__(self, *args: Any, **kw: Any) -> None:  # noqa: ANN401 - as `Tracker`
        """As `Tracker`; the positions of the memory map (for the perceiver) and of the windowed latents."""
        super().__init__(*args, **kw)
        side = self.size // 16
        self.map_pos = self.mem_pos.permute(1, 2, 0).reshape(1, MEM_DIM, side, side)
        z = torch.zeros(1, MEM_DIM, SIDE, SIDE, device=self.mem_pos.device)
        pos = PositionEmbeddingSine(num_pos_feats=MEM_DIM, normalize=True, temperature=10000)(z)
        self.latent_pos = pos.flatten(2).permute(2, 0, 1).to(self.dtype)  # [256, 1, 64]

    def encode(self, raw: torch.Tensor, high: torch.Tensor, obj: torch.Tensor, *, binarize: bool) -> torch.Tensor:  # noqa: ARG002 - `obj`: absent objects have no embedding here
        """Upstream `_encode_new_memory`: bfloat16 latents `[P, 512, 64]`, the global ones first."""
        out = None
        if self.encode_graphs is not None and not binarize:  # a click or box frame runs once
            out = self.encode_graphs.run((len(high),), raw, high)
        return self.latents(raw, high, binarize=binarize) if out is None else out

    def latents(self, raw: torch.Tensor, high: torch.Tensor, *, binarize: bool = False) -> torch.Tensor:
        """The perceiver on the frame's memory map."""
        feats = self.memory_map(raw, high, binarize=binarize)
        return self.m.spatial_perceiver(feats, self.map_pos)[0].to(torch.bfloat16)

    def condition(  # noqa: PLR0913, PLR0917 - as `Tracker.condition`
        self,
        raw: torch.Tensor,
        t: int,
        n_frames: int,
        bank: dict[int, tuple[torch.Tensor | None, torch.Tensor]],
        memory: list[int] | None = None,
        objects: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Upstream `_prepare_memory_conditioned_features` for frame `t >= 1`.

        The keys are ordered windowed latents, global latents, pointers (upstream interleaves the first two per frame):
        attention does not depend on it, and the rotated keys are one block.
        """
        p, c, h, w = raw.shape
        dt = self.dtype
        rows = slice(None) if objects is None else objects
        slots, ptr_frames, _ = self.plan(t, n_frames, memory)
        frames = torch.cat([bank[k][0][rows] for k, _ in slots], 1).to(dt)  # ty: ignore[not-subscriptable]
        frames = frames.view(p, len(slots), 2, LATENTS, MEM_DIM)
        ptrs = torch.stack([bank[k][1][rows] for k in ptr_frames], 1).to(dt).reshape(p, -1, MEM_DIM)
        tpos = self.m.maskmem_tpos_enc[[age - 1 for _, age in slots]].to(dt)  # [slots, 1, 1, 64]
        spatial = (tpos + self.latent_pos).reshape(-1, 1, MEM_DIM)
        others = tpos.expand(-1, LATENTS, -1, -1).reshape(-1, 1, MEM_DIM)
        pos = torch.cat([spatial, others, others.new_zeros(ptrs.shape[1], 1, MEM_DIM)])
        out = self.m.memory_attention(
            curr=self.shared_image(raw).flatten(2).permute(2, 0, 1),
            curr_pos=self.pos,
            memory=torch.cat([frames[:, :, 1].flatten(1, 2), frames[:, :, 0].flatten(1, 2), ptrs], 1).transpose(0, 1),
            memory_pos=pos.expand(-1, p, -1),
            num_obj_ptr_tokens=others.shape[0] + ptrs.shape[1],
        )
        return out.permute(1, 2, 0).reshape(p, c, h, w).float()
