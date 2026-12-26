"""Rotary attention over repeated frame grids with trailing object pointers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Iterable


def rotate_projection_(projection: torch.Tensor, phase: torch.Tensor, spatial: int) -> None:
    """Rotate a disposable [batch, tokens, channels] projection in place, keeping pointer rows intact."""
    period, pairs = phase.shape
    # Only the active prefix needs an fp32 workspace and the result goes back to the projection storage.
    # The product runs in SAM's [batch, heads, tokens, pairs] x [tokens, pairs] layout: CPU builds round a
    # differently broadcast complex product 1 ulp apart, so this keeps fp32 results bit-identical to SAM.
    rows = projection[:, :spatial].unflatten(-1, (-1, pairs, 2))
    values = torch.view_as_complex(rows.float())
    frames = spatial // period
    values.transpose(1, 2).mul_(phase if frames == 1 else phase.repeat(frames, 1))
    if rows.dtype != torch.float32:
        rows.copy_(torch.view_as_real(values))


def fold_values(layer: torch.nn.Module, out: str) -> None:
    """Fold a narrow memory's value projection `layer.v_proj` into the output projection `out`.

    The attention weights of a query sum to 1, so `out(P v_proj(m)) = out(v_proj(P m))`: a memory 64 wide needs no
    projection to the 256 columns of the keys. Self-attention, whose values are not narrower, stays as it is.
    """
    value, proj = layer.get_submodule("v_proj"), layer.get_submodule(out)
    assert isinstance(value, torch.nn.Linear)  # noqa: S101
    assert isinstance(proj, torch.nn.Linear)  # noqa: S101
    if value.in_features >= value.out_features:
        return
    w = proj.weight.float()
    fold = torch.nn.Linear(value.in_features, proj.out_features, device=w.device, dtype=proj.weight.dtype)
    with torch.no_grad():
        fold.weight.copy_(w @ value.weight.float())
        fold.bias.copy_(w @ value.bias.float() + proj.bias.float())
    setattr(layer, out, fold)
    layer.v_proj = torch.nn.Identity()


def add_linear(proj: Any, x: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:  # noqa: ANN401
    """`residual + proj(x)` of a Linear in one fused GEMM (kernels mode)."""
    from fastforks._optimize.conv_ops import linear  # noqa: PLC0415 - kernels mode only

    return linear(x, proj.weight, proj.bias, res=residual)


def memory_layers(
    x: torch.Tensor,
    memory: torch.Tensor,
    memory_pos: torch.Tensor,
    layers: Iterable[tuple[Any, ...]],
    *rope: object,
    pointers: int,
) -> torch.Tensor:
    """The pre-norm layers of the SAM 2 / 3 memory attention, batch first, residual sums and ReLU in the GEMMs.

    `layers`: norm, self-attention, norm, cross-attention, norm and both Linears of each layer. The attentions take
    `(q, k, v, *rope, pointers, residual)`. The keys with their position encoding are the same in every layer.
    """
    from fastforks._optimize.conv_ops import RELU, linear  # noqa: PLC0415 - kernels mode only

    keys = (memory + memory_pos).contiguous()
    for norm1, self_attn, norm2, cross_attn, norm3, linear1, linear2 in layers:
        q = norm1(x)
        x = self_attn(q, q, q, *rope, 0, x)
        x = cross_attn(norm2(x), keys, memory, *rope, pointers, x)
        y = linear(norm3(x), linear1.weight, linear1.bias, act=RELU)
        x = add_linear(linear2, y, x)
    return x


def spatial_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, phase: torch.Tensor, pointers: int = 0
) -> torch.Tensor:
    """Consume fresh Q and K projections, rotate all spatial rows and attend to the full memory bank.

    The query is one grid. Keys contain one or more matching grids followed by unrotated pointer tokens.
    Projection widths are the head count times twice the width of the complex phase table.
    """
    rotate_projection_(q, phase, q.shape[1])
    rotate_projection_(k, phase, k.shape[1] - pointers)
    width = phase.shape[1] * 2
    q, k, v = (t.unflatten(-1, (-1, width)).transpose(1, 2) for t in (q, k, v))
    if q.shape[0] != k.shape[0]:
        # Keep fused SDPA eligible when all SAM 3.1 buckets share the first query.
        q = q.expand(k.shape[0], -1, -1, -1).contiguous()
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
