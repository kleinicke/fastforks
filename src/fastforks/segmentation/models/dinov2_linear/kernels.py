"""DINOv2 linear, kernels mode: the ViT on patch rows between the two passes of `slide_seg`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks.kernels import dpt_fused, slide_seg
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.depth_anything_v2 import use_fast_vit

if TYPE_CHECKING:
    from collections.abc import Sequence

_GRAPH_PIXELS = 518 * 518  # fixed: a padded 512 x 512 crop; the limit where the cache does not time itself


def _pad8(t: torch.Tensor, dim: int) -> torch.Tensor:
    """`t` in float16, zeros up to a multiple of 8 along `dim`: whole vectors for the fused GEMM."""
    pad = [0, 0] * t.ndim
    pad[2 * (t.ndim - 1 - dim) + 1] = -t.shape[dim] % 8
    return F.pad(t, pad).half().contiguous()


class Net:
    """Image -> patch scores: flash attention with fp32 softmax and fused GEMMs, replayed from a graph if faster."""

    def __init__(
        self,
        vit: Any,  # noqa: ANN401 - a DINOv2, converted in place
        head: tuple[torch.Tensor, torch.Tensor],
        norm: tuple[Sequence[float], Sequence[float]],
        *,
        cuda_graphs: bool,
    ) -> None:
        """`head`: the classifier's weight and bias; `norm`: mean and std of the image; all tensors on one device."""
        device = head[0].device
        slide_seg.load(device)
        self.fused = dpt_fused.load(device)
        self.classes, self.patch, self.norm = head[0].shape[0], vit.patch_size, norm
        embed = vit.patch_embed.proj
        self.embed = _pad8(embed.weight.detach().flatten(1), 1), embed.bias.detach().half()
        self.head = _pad8(head[0], 0), _pad8(head[1], 0)
        # Row 0 of a window has no image, so its product is the bias: the class token less that
        self.start = (vit.cls_token.detach().float() - embed.bias.detach().float()).half()
        self.vit, self.fast = vit, use_fast_vit(vit, fp16_scores=False, fused=self.fused)
        del vit.patch_embed
        self.graphs = SmallShapeGraphs(
            self.forward, pixels=_GRAPH_PIXELS, size=self._pixels, one_shape=True, enabled=cuda_graphs
        )

    def _pixels(self, rows: torch.Tensor) -> int:
        return rows.shape[0] * (rows.shape[1] - 1) * self.patch**2

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        """`slide_seg.patch_rows` -> the scores `slide_seg.labels` takes."""
        side = round((rows.shape[1] - 1) ** 0.5)
        x = self.fast.pos_embed(side, side).repeat(rows.shape[0], 1, 1)  # a copy: the products add to it
        x[:, :1] += self.start
        x = self.fused.gemm(rows, *self.embed, res=x, out=x, image=True)
        return self.fused.gemm(self.vit.norm(self.fast.run_blocks(x, None)), *self.head)

    def __call__(self, image: torch.Tensor, win: slide_seg.Windows) -> torch.Tensor:
        """The scores of all windows of an image `[B, 3, H, W]`, RGB in 0..1 or uint8 levels."""
        mean, std = self.norm
        return self.graphs(slide_seg.patch_rows(image, win, self.embed[0].shape[1], mean=mean, std=std))
