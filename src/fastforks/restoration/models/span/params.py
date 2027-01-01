"""SPAN's load options and the caps of its `stable` option (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAPS = Path(__file__).with_name("caps.npz")  # written by tools/span_caps.py


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`."""

    scale: int  # 4 or 2
    channels: int  # feature channels (48 in the release models)
    norm: bool  # subtract the DIV2K mean and multiply by 255 (neosr trains without: a `no_norm` key)
    stable: bool  # cap the values inside the blocks (`caps`)


def caps(params: Params, bias: np.ndarray) -> np.ndarray | None:
    """`[2, 6, 48]` float32: the lower and upper caps of each block's last convolution, per channel.

    A SPAN block multiplies its features by a function of themselves, and nothing limits them: on sharp, fine texture
    the values of the released models grow from block to block until the output is coloured noise (float32 as well). The
    caps are the range of shrunken photos (the training data), a quarter wider, and hold that back.

    None with `stable=False` and for any other weights than the released ones, whose ranges are unknown.

    Args:
        params: The model's parameters.
        bias: The first convolution's fused bias, which tells the released weights from others (also from a file).
    """
    if not params.stable:
        return None
    with np.load(CAPS) as z:
        ref = f"span-x{params.scale}"
        known = z.get(f"{ref}/bias")
        if known is None or bias.shape != known.shape or not np.allclose(bias, known, rtol=2e-3, atol=1e-4):
            return None
        return z[ref]
