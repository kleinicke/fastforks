"""`conv(nearest_2x(x))` as one stride-2 transposed conv of `x`; that conv as one 2x2 conv (fastforks).

Nearest 2x upsampling then a 3x3 conv (padding 1), along one axis: output row 2m reads input rows m - 1 (tap w0) and
m (w1 + w2), row 2m + 1 reads m (w0 + w1) and m + 1 (w2). That is a stride-2, padding-1 transposed conv with 4 taps,
each the sum of the conv taps marked in `_UP_TAPS`: 4 instead of 9 multiply-adds per output pixel and input channel,
and no upsampled input map.

A stride-2 4x4 padding-1 transposed conv in turn is one 2x2 conv (padding 1) with 4x the output channels, one group per
output parity (`parity_weight`), followed by a gather (`kernels.sr_ops.deconv_gather`): cuDNN's data-gradient kernels
for the transposed conv reach a quarter of the tensor-core rate at some geometries (256 -> 64 channels at 544 x 960:
13.3 ms vs 3.2 ms for the parity conv, RTX 5060 Ti).
"""

from __future__ import annotations

import torch

_UP_TAPS = ((0, 0, 1), (0, 1, 1), (1, 1, 0), (1, 0, 0))  # fixed: deconv tap k = sum of the conv taps marked 1


def up_deconv_weight(w: torch.Tensor) -> torch.Tensor:
    """The `[C, K, 4, 4]` stride-2 padding-1 transposed-conv weight of `conv(nearest_2x(x))` for a 3x3 conv weight `w`.

    The taps are summed in float64 and rounded once to `w`'s dtype.
    """
    a = torch.tensor(_UP_TAPS, dtype=torch.float64, device=w.device)
    return torch.einsum("ya,xb,oiab->ioyx", a, a, w.double()).to(w.dtype)


_PARITY_TAPS = ((3, 1), (2, 0))  # tap of the 4x4 kernel for output parity a and 2x2 offset d: 3 - a - 2d


def parity_weight(w: torch.Tensor) -> torch.Tensor:
    """The channels-last `[4K, C, 2, 2]` 2x2-conv weight of a `[C, K, 4, 4]` stride-2 padding-1 transposed conv.

    Output channel `(2a + b) K + o` holds parity `(a, b)` (`y[2i + a, 2j + b]` = the 2x2 conv at `(i + a, j + b)`):
    `V[(a, b, o), c, dy, dx] = w[c, o, 3 - a - 2dy, 3 - b - 2dx]`. Same values, only rearranged.
    """
    c, k = w.shape[:2]
    t = torch.tensor(_PARITY_TAPS, device=w.device)
    v = w[:, :, t][:, :, :, :, t]  # [C, K, a, dy, b, dx]
    return v.permute(2, 4, 1, 0, 3, 5).reshape(4 * k, c, 2, 2).contiguous(memory_format=torch.channels_last)
