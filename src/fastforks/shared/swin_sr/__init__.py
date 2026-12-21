"""Shared parts of the Swin super-resolution networks (SwinIR, Swin2SR, HAT, DAT).

`DropPath`, `to_2tuple`, `trunc_normal_` replace the timm / BasicSR helpers the vendored networks import (inference
only). `shift_mask` is SwinIR's `SwinTransformerBlock.calculate_mask` (the 0 / -100 shifted-window mask), made on the
device once per size. `relative_bias` gathers a block's relative position bias once, `window_attention` is the window
attention as one `scaled_dot_product_attention` call with that bias (+ the mask) as its additive mask. `pad_heads`
zero-pads a block's head dimension to a multiple of 8 in its `qkv` / `proj` weights at load: SwinIR's 30 (180 / 6,
240 / 8) keeps the fused attention kernels out and SDPA falls back to its math path, which materialises the scores
(2.1 GB and 28 ms per block of a 520 x 520 image, SwinIR-M; padded: 0.6 GB, 5 ms). The scores are unchanged (zero
rows of q and k), the extra output channels meet zero columns of `proj`. `attention` is the SDPA call itself, padding
the head size at run time where the weights are not padded (HAT, DAT) and copying strided inputs. `patch_embed` is
`PatchEmbed.forward` with contiguous tokens. `checkpoint_upsampler` reads a checkpoint's reconstruction layers
(`load(path)`). `roll` is `torch.roll` over two dims in one pass. `token_attention` runs a block's window attention on
the raster tokens in one kernel (`fastforks.kernels.dat_interaction`; the kernels runners).

The hand-written MLX ports (imported on their own, they need mlx): `mlx_net` holds the Swin layers (window attention,
the blocks, the groups, the row-banded tails) of SwinIR, Swin2SR, HAT, DRCT and DAT, `mlx_cnn` the 3 x 3 convolution
of the super-resolution CNNs (RRDBNet, SPAN, Compact; the `conv_mlx` Winograd kernel in kernels mode).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._torch import DropPath as DropPath
    from ._torch import attention as attention
    from ._torch import checkpoint_upsampler as checkpoint_upsampler
    from ._torch import pad_heads as pad_heads
    from ._torch import patch_embed as patch_embed
    from ._torch import patch_unembed as patch_unembed
    from ._torch import relative_bias as relative_bias
    from ._torch import roll as roll
    from ._torch import shift_mask as shift_mask
    from ._torch import shifted_window_regions as shifted_window_regions
    from ._torch import stripe_pixelshuffle as stripe_pixelshuffle
    from ._torch import to_2tuple as to_2tuple
    from ._torch import trunc_normal_ as trunc_normal_
    from ._torch import window_attention as window_attention

_TORCH = frozenset(
    [
        "DropPath",
        "attention",
        "checkpoint_upsampler",
        "pad_heads",
        "patch_embed",
        "patch_unembed",
        "relative_bias",
        "roll",
        "shift_mask",
        "shifted_window_regions",
        "stripe_pixelshuffle",
        "to_2tuple",
        "trunc_normal_",
        "window_attention",
    ]
)


def __getattr__(name: str) -> object:
    """The torch helpers (`_torch`), imported at first use: `mlx_net` imports this package without torch."""
    if name in _TORCH:
        from . import _torch  # noqa: PLC0415 - imports torch

        return getattr(_torch, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
