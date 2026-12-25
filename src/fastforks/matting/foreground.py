"""The colours of a cut-out: what the foreground looks like in pixels it shares with the background.

A photo's pixel is `alpha * foreground + (1 - alpha) * background`. Put on a new background with its photo colour, hair
and soft edges keep a rim of the old background. The estimate is "blur fusion" (Forte, "Approximate Fast Foreground
Colour Estimation", ICIP 2021), as BiRefNet and BEN2 use it: the alpha-weighted mean colours of foreground and
background around the pixel, then the correction that makes both mix to the photo; first in windows of 90 pixels, then
of 6.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

_WINDOWS = (90, 6)
_EPS = 1e-5  # of a window's weight


def estimate(image: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """The foreground colours `[..., 3, H, W]` in `[0, 1]` of `image` `[..., 3, H, W]` with `alpha` `[..., H, W]`."""
    a = alpha.unsqueeze(-3).float()
    image = image.float()
    fg = bg = image
    for size in _WINDOWS:
        fg_near = _mean(fg, a, size)
        bg = _mean(bg, 1 - a, size)
        fg = (fg_near + a * (image - a * fg_near - (1 - a) * bg)).clamp(0, 1)
    return fg


def _mean(x: torch.Tensor, weight: torch.Tensor, size: int) -> torch.Tensor:
    """The weighted mean of `x` in the `size` x `size` window around every pixel (cut off at the image's border)."""
    return _sum(x * weight, size) / (_sum(weight, size) + _EPS * size * size)


def _sum(x: torch.Tensor, size: int) -> torch.Tensor:
    """Sums over `size` x `size` windows, from running sums: the time does not depend on `size`."""
    for _ in range(2):  # along the rows, then along the columns (as rows: much faster on the CPU)
        c = x.cumsum(-1)
        before = torch.zeros_like(c[..., :1]).expand(*c.shape[:-1], size // 2 + 1)
        total = torch.cat((before, c, c[..., -1:].expand(*c.shape[:-1], size - size // 2 - 1)), -1)
        x = (total[..., size:] - total[..., :-size]).transpose(-1, -2).contiguous()
    return x
