"""SAM 3 CUDA decoder for single-image inference with fixed learned queries."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.kernels import compute_capability
from fastforks._core.patch import override

from .net.sam3 import DetrDecoder, encode_boxes, inverse_sigmoid
from .params import GRID

if TYPE_CHECKING:
    from .net.sam3 import DetrDecoderLayer


class _InitialQueries(torch.nn.Module):
    """Image-independent inputs to the first refinement step, kept with the loaded decoder."""

    ref: torch.Tensor
    pos: torch.Tensor
    ex: torch.Tensor
    ey: torch.Tensor

    def __init__(self, decoder: DetrDecoder) -> None:
        super().__init__()
        ref = decoder.reference_points.weight[None].sigmoid()
        pos = F.pad(decoder.ref_point_head(encode_boxes(ref)), (0, 0, 1, 0))
        ex, ey = decoder.rpb_axes(ref, GRID, GRID)
        # Keep two 450 KiB axes instead of the full 16 MiB pairwise attention bias.
        self.register_buffer("ref", ref, persistent=False)
        self.register_buffer("pos", pos, persistent=False)
        self.register_buffer("ex", ex, persistent=False)
        self.register_buffer("ey", ey, persistent=False)

    def bias(self, dtype: torch.dtype) -> torch.Tensor:
        """Sum in float32, round on store and leave a zero row for the presence token."""
        b, heads, queries, _ = self.ex.shape
        bias = torch.empty(b, heads, 1 + queries, GRID * GRID, device=self.ex.device, dtype=dtype)
        bias[:, :, 0].zero_()
        torch.add(self.ey[..., None], self.ex[..., None, :], out=bias[:, :, 1:].unflatten(-1, (GRID, GRID)))
        return bias


def _decode(  # noqa: PLR0913, PLR0917 - DetrDecoder.forward signature
    decoder: DetrDecoder,
    vision: torch.Tensor,
    pos: torch.Tensor,
    prompt: torch.Tensor,
    hw: tuple[int, int],
    prompt_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reuse the initial query positions and convert shared attention inputs once for all six layers."""
    if (
        vision.shape[0] != 1
        or hw != (GRID, GRID)
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.get_float32_matmul_precision() != "highest"
    ):
        return DetrDecoder.forward(decoder, vision, pos, prompt, hw, prompt_bias)
    initial = cast("_InitialQueries", decoder.initial)
    ref = initial.ref
    h = torch.cat((decoder.presence_token.weight, decoder.query_embed.weight))[None]
    dtype = cast("DetrDecoderLayer", decoder.layers[0]).vision_cross_attn.q_proj.weight.dtype
    key = (vision + pos).to(dtype)
    vision, prompt = vision.to(dtype), prompt.to(dtype)
    prompt_bias = None if prompt_bias is None else prompt_bias.to(dtype)
    out = ref
    for i, layer in enumerate(decoder.layers):
        if i == 0:
            qpos, bias = initial.pos, initial.bias(dtype)
        else:
            qpos = F.pad(decoder.ref_point_head(encode_boxes(ref)), (0, 0, 1, 0))
            bias = decoder.rpb(ref, *hw)
        h = layer(h, qpos, prompt, vision, key, bias, prompt_bias)
        del bias
        out = decoder.output_layer_norm(h[:, 1:])
        ref = (decoder.box_head(out) + inverse_sigmoid(ref)).sigmoid()
    presence = decoder.presence_head(decoder.presence_layer_norm(h[:, :1])).squeeze(-1).clamp(-10.0, 10.0)
    return out, ref, presence


@torch.no_grad()
def prepare_decoder(decoder: DetrDecoder) -> None:
    """Prepare fixed, non-checkpoint state once after loading the CUDA weights."""
    device = decoder.reference_points.weight.device
    if device.type != "cuda" or torch.get_float32_matmul_precision() != "highest":
        return
    if sys.platform == "linux" and compute_capability(device) == (12, 0):
        # The 14400 x 2 by 2 x 256 GEMM runs faster with contiguous rows in the right operand.
        for axis in (decoder.box_rpb_embed_x, decoder.box_rpb_embed_y):
            weight = axis.layer1.weight
            weight.data = weight.t().contiguous().t()
    with torch.autocast("cuda", enabled=False):
        decoder.add_module("initial", _InitialQueries(decoder))
    override(decoder, _decode)
