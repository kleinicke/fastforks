"""Deformable attention of RF-DETR's and LW-DETR's decoders in one `detr_ops` launch (the same module attributes)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import linear
from fastforks.kernels import detr_ops

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_PARTS = "weight", "bias"


def sampled(
    self: Any,  # noqa: ANN401 - a deformable attention module
    query: torch.Tensor,
    ref: torch.Tensor,
    memory: torch.Tensor,
    shapes: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Deformable attention of `[B, Q, C]` queries around their boxes `[B, Q, 1, 4]` in the flattened `memory`.

    Softmax, sampling points and bilinear sums in one launch, in float32 (PyTorch's grid here is float16).
    """
    n = self.n_heads * self.n_levels * self.n_points
    y = linear(query, self.points_w, self.points_b, every=True)
    value = linear(memory, self.value_proj.weight, self.value_proj.bias, every=True)
    tok, dh, levels, start = self.d_model, self.d_model // self.n_heads, [], 0
    for h, w in shapes:
        levels.append(detr_ops.Level(value[:, start:], h, w, self.n_points, value.stride(0), dh, 1, w * tok, tok))
        start += h * w
    ref = ref.contiguous()
    out = detr_ops.sample(y[..., : 2 * n], y[..., 2 * n :], ref, self.points_scale, levels, 0.5, self.n_heads, dh)
    return self.output_proj(out)


def use_fast_sampling(net: torch.nn.Module, forward: Callable[..., Any]) -> None:
    """Run the deformable attentions of a float16 `net` by `forward`, which calls `sampled`."""
    for m in net.modules():
        a: Any = m
        if hasattr(m, "sampling_offsets"):
            w, b = (torch.cat((getattr(a.sampling_offsets, k), getattr(a.attention_weights, k))) for k in _PARTS)
            scale = b.new_full((a.n_levels * a.n_points,), 1 / a.n_points)
            for name, value in (("points_w", w), ("points_b", b), ("points_scale", scale)):
                m.register_buffer(name, value.detach(), persistent=False)
            override(m, forward)
