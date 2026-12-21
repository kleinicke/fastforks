"""Window attention on raster tokens (`fastforks.kernels.dat_interaction.window_attention`), for the kernels runners.

The kernel reads the QKV projection of the un-windowed tokens. It rolls, partitions, adds the position bias, masks the
shifted zones (-100, SwinIR's `calculate_mask`) and rolls back inside the attention. The SDPA path copies the tokens
into windows and back. At shifted blocks of large inputs it also attends the border windows a second time
(`_border_attention`).

- `position_table` reads a gathered `[nH, N, N]` bias back into its table by relative offset.
- `supported` holds the kernel's limits.
- `attach(block)` keeps the table of a Swin block (SwinIR, HAT, DRCT's first per group) where the kernel covers it;
  `attached(block)` says whether it did.
- `residual_attention(block, normalized, x, size)` returns the new tokens `x + proj(attention(qkv(normalized)))`.

HAT-S 512 x 512: 517 -> 485 ms, 826 / 1066 -> 757 / 926 MB allocated / reserved (results/2026-12-21_swin_winattn.md).
"""

from __future__ import annotations

from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import WeightsError
from fastforks.kernels import dat_interaction

_ATTR = "_token_table"


def supported(d: int, window: tuple[int, int]) -> bool:
    """Whether the kernel covers head size `d`, windows `(hs, ws)`: even `d` <= 32, 64 to 256 tokens, `ws % 8 == 0`."""
    n = window[0] * window[1]
    return d % 2 == 0 and 0 < d <= 32 and n % 64 == 0 and n <= 256 and window[1] % 8 == 0  # noqa: PLR2004 - kernel limits


def position_table(bias: torch.Tensor, window: tuple[int, int]) -> torch.Tensor:
    """The float32 `[heads, (2 hs - 1) (2 ws - 1)]` position bias by relative offset of a `[heads, N, N]` bias."""
    hs, ws = window
    t = torch.arange(hs * ws, device=bias.device)
    i, j = t // ws, t % ws
    rel = (i[:, None] - i[None] + hs - 1) * (2 * ws - 1) + j[:, None] - j[None] + ws - 1
    table = bias.new_zeros((bias.shape[0], (2 * hs - 1) * (2 * ws - 1)), dtype=torch.float32)
    table[:, rel.flatten()] = bias.flatten(1).float()
    if not torch.equal(table[:, rel], bias.float()):  # the bias depends on the offset only (upstream's index)
        msg = "Window position bias is not a function of the relative offset"
        raise WeightsError(msg)
    return table


def attach(block: nn.Module) -> bool:
    """Keep the position table of `block` for `residual_attention`; False (nothing attached) where the kernel misses it.

    The block needs fp16 CUDA `attn.qkv` / `attn.proj` and the gathered `attn.bias` (`relative_bias`); cosine attention
    (Swin V2) is not covered.
    """
    attn = getattr(block, "attn", None)
    qkv, proj = getattr(attn, "qkv", None), getattr(attn, "proj", None)
    bias = getattr(attn, "bias", None)
    window, shift = getattr(block, "window_size", None), getattr(block, "shift_size", None)
    if not (
        isinstance(qkv, nn.Linear)
        and isinstance(proj, nn.Linear)
        and isinstance(bias, torch.Tensor)
        and isinstance(window, int)
        and isinstance(shift, int)
        and getattr(attn, "logit_scale", None) is None
        and qkv.weight.is_cuda
        and qkv.weight.dtype == torch.float16
    ):
        return False
    heads, c = bias.shape[0], proj.in_features
    if not (
        qkv.out_features == 3 * c
        and c % heads == 0
        and supported(c // heads, (window, window))
        and 0 <= shift < window
        and bias.shape == (heads, window**2, window**2)
    ):
        return False
    dat_interaction.load(qkv.weight.device)
    setattr(block, _ATTR, position_table(bias, (window, window)))
    return True


def attached(block: nn.Module) -> bool:
    """Whether `attach` kept a table for `block`."""
    return hasattr(block, _ATTR)


def residual_attention(
    block: nn.Module, normalized: torch.Tensor, x: torch.Tensor, size: tuple[int, int]
) -> torch.Tensor:
    """New fp16 tokens `x + proj(window_attention(qkv(normalized)))` `[B, H W, C]`; `size` `(H, W)` in whole windows."""
    table: torch.Tensor = getattr(block, _ATTR)
    attn = block.get_submodule("attn")
    qkv, proj = cast("nn.Linear", attn.qkv), cast("nn.Linear", attn.proj)
    (h, w), b, c = size, x.shape[0], proj.in_features
    window, shift = getattr(block, "window_size"), getattr(block, "shift_size")  # noqa: B009 - ints, not submodules
    # 2-D tokens: a strided `normalized` (HAT's padded norm, a view) keeps the bias in the GEMM (3-D: a separate add)
    packed = F.linear(normalized.flatten(0, -2), qkv.weight, qkv.bias).view(b, h, w, 3, c).permute(3, 0, 1, 2, 4)
    out = normalized.new_empty((b, h, w, c))
    dat_interaction.window_attention(packed, table, out, (window, window), (shift, shift), getattr(attn, "scale"))  # noqa: B009
    # `packed` held through the projection: its output carved from the freed QKV block left HAT 512 x 512 at
    # 1498 MB reserved instead of 1390 (results/2026-12-21_swin_winattn.md)
    return F.linear(out.view(b, h * w, c), proj.weight, proj.bias).add_(x)
