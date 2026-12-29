"""Multi-scale deformable attention in plain PyTorch, for the DETR-style detectors and the MaskFormers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.export_sampling import export_bilinear
from fastforks._core.mlx_cast import to_run_dtype
from fastforks._core.tracing import in_onnx_export

if TYPE_CHECKING:
    from collections.abc import Sequence


class DeformableAttention(nn.Module):
    """Queries read `points` places per head and level around their reference, under Deformable DETR's names."""

    def __init__(self, width: int, heads: int, levels: int, points: int) -> None:
        """Create the projections."""
        super().__init__()
        self.d_model, self.n_heads, self.n_levels, self.n_points = width, heads, levels, points
        self.sampling_offsets = nn.Linear(width, 2 * heads * levels * points)
        self.attention_weights = nn.Linear(width, heads * levels * points)
        self.value_proj, self.output_proj = nn.Linear(width, width), nn.Linear(width, width)

    def forward(
        self, query: torch.Tensor, ref: torch.Tensor, memory: torch.Tensor, shapes: Sequence[tuple[int, int]]
    ) -> torch.Tensor:
        """`[B, Q, C]` queries (their positions added) in the levels `shapes` of `memory` `[B, S, C]`.

        `ref` in 0..1: points `[B, Q, 1, 2]` (offsets in cells) or boxes `[B, Q, 1, 4]` (centre, size; offsets in them).
        """
        b, n, c = query.shape
        heads, levels, points = self.n_heads, self.n_levels, self.n_points
        value = self.value_proj(memory).view(b, -1, heads, c // heads)
        offsets = self.sampling_offsets(query).view(b, n, heads, levels, points, 2)
        weights = F.softmax(self.attention_weights(query).view(b, n, heads, levels * points), -1)
        ref = ref[:, :, None]
        if ref.shape[-1] == 2:  # noqa: PLR2004 - points
            cells = [
                torch.stack((o[..., 0] / w, o[..., 1] / h), -1)
                for o, (h, w) in zip(offsets.unbind(3), shapes, strict=True)
            ]
            where = ref + torch.cat(cells, 3)
        else:
            where = ref[..., :2] + offsets.flatten(3, 4) / points * ref[..., 2:] * 0.5
        return self.output_proj(deformable_sample(value, where, weights, shapes, points))


def cell_centres(shapes: Sequence[tuple[int, int]], like: torch.Tensor) -> torch.Tensor:
    """The points `[1, S, 1, 2]` (x, y in 0..1) of the cells of the levels `shapes`, on the device and dtype `like`."""
    out = []
    for h, w in shapes:
        y, x = ((torch.arange(n, dtype=torch.float32, device=like.device) + 0.5) / n for n in (h, w))
        out.append(torch.stack((x.expand(h, w), y[:, None].expand(h, w)), -1).flatten(0, 1))
    return to_run_dtype(torch.cat(out)[None, :, None], like.dtype)


def deformable_sample(
    value: torch.Tensor,
    loc: torch.Tensor,
    weights: torch.Tensor,
    shapes: Sequence[tuple[int, int]],
    points: int | list[int],
) -> torch.Tensor:
    """Multi-scale deformable attention core: bilinear samples of the per-level maps, weighted and summed.

    `value` `[B, S, heads, dh]` (levels flattened one after the other), `loc` `[B, Q, heads, sum(points), 2]` sampling
    locations in 0..1, `weights` `[B, Q, heads, sum(points)]` (softmaxed); `points` per level (one number: all levels).
    Returns `[B, Q, heads * dh]`.
    """
    b, heads, dh = value.shape[0], value.shape[2], value.shape[3]
    values = value.permute(0, 2, 3, 1).flatten(0, 1).split([h * w for h, w in shapes], dim=-1)
    maps = [v.reshape(b * heads, dh, h, w) for v, (h, w) in zip(values, shapes, strict=True)]
    return sample_maps(maps, loc, weights, points)


def sample_maps(
    maps: list[torch.Tensor],
    loc: torch.Tensor,
    weights: torch.Tensor,
    points: int | list[int],
    *,
    export_with_gather: bool = False,
) -> torch.Tensor:
    """`deformable_sample` on the per-level value maps `[B * heads, dh, h, w]`."""
    b, q, heads, n = weights.shape
    dh = maps[0].shape[1]
    grids = (2 * loc - 1).permute(0, 2, 1, 3, 4).flatten(0, 1).split(points, dim=-2)  # per level [B*heads, Q, p, 2]
    dtype = maps[0].dtype
    exporting = in_onnx_export()
    if exporting and dtype != torch.float32:
        # fp32 island of the exported graph: TensorRT's fp16 GridSample returns NaN / huge values (D-FINE-X at 800x1344)
        maps, grids = [v.float() for v in maps], [g.float() for g in grids]
    weights = weights.permute(0, 2, 1, 3).reshape(b * heads, 1, q, n).split(points, dim=-1)
    out = None
    for v, g, w in zip(maps, grids, weights, strict=True):  # fastforks: per level, no cat of the samples (a copy)
        s = (
            export_bilinear(v, g)
            if exporting and export_with_gather
            else F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        ).to(dtype)
        s = (s * w).sum(-1)
        out = s if out is None else out + s
    return out.reshape(b, heads * dh, q).transpose(1, 2)  # ty: ignore[unresolved-attribute]
