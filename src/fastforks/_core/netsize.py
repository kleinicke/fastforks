"""A guard for resizes that scale the shorter side of an image up to a network input size."""

from __future__ import annotations

from fastforks._core.errors import InputError

MAX_PIXELS = 1 << 25  # 33.5 Mpx: far beyond any network input here
_UPSCALE = 4  # a large image the resize keeps at its size, or shrinks, is not this guard's business


def check_network_size(h: int, w: int, nh: int, nw: int) -> tuple[int, int]:
    """`(nh, nw)`, the network size of an `h x w` image; `InputError` where a very thin image blows it up.

    An aspect-preserving "shorter side to N" resize of an 8 x 4000 strip asks for 518 x 259000 pixels, which swaps
    the machine or runs out of memory long before the network could answer.
    """
    n = nh * nw
    if n > MAX_PIXELS and n > _UPSCALE * h * w:
        msg = (
            f"a {h}x{w} image would be resized to {nh}x{nw} for the network ({n / 1e6:.0f} Mpx, limit "
            f"{MAX_PIXELS / 1e6:.0f}): its shorter side is scaled up to the model's input size; "
            "crop or pad the thin image"
        )
        raise InputError(msg)
    return nh, nw
