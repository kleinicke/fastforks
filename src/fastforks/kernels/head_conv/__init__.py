"""Fused ReLU + 3x3 convolution to one float32 channel from a float16 NHWC map (`head_conv.cu`; fp32 math).

`head3x3_c{8,16,32,64}_h` (via `head3x3`): a logit head (`Conv2d(C, 1, 3, padding=1)`) on `relu?(x)` without the
float32 copy of the map, optionally with the residual epilogue of MatAnyone's mask decoder. Used by
`fastforks.matting.models.matanyone`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from fastforks._core import kernels
from fastforks._core.kernels import cubin_library

if TYPE_CHECKING:
    import torch

CHANNELS = (8, 16, 32, 64)
# p: pointer, i: int32 (must match the extern "C" kernels in head_conv.cu)
SIGNATURES = {f"head3x3_c{c}_h": "ppppp" + "iiiiiiii" for c in CHANNELS}
RESIDUAL = {None: 0, "add": 1, "sigmoid": 2}  # epilogue: conv, last + conv, last + (sigmoid(conv) - 0.5) * 2
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def head3x3(  # noqa: PLR0913 - the kernel's operands
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    relu: bool,
    last: torch.Tensor | None = None,
    residual: str | None = None,
) -> None:
    """`out = epilogue(conv3x3(relu?(x), weight) + bias)` for a dense channels-last fp16 `x` `[N, C, H, W]`.

    `weight` / `bias` are the conv's (float32 `[1, C, 3, 3]` in any layout / dense `[1]` or None), `out` (and
    `last`, for a residual) dense float32 with N * H * W elements. The caller checks dtypes, layouts, C in `CHANNELS`
    and 16-byte alignment of `x`.
    """
    n, c, h, w = x.shape
    args = (x, weight, bias, last, out, n, h, w, int(relu), RESIDUAL[residual], *weight.stride()[1:])
    load(x.device).launch(f"head3x3_c{c}_h", *kernels.linear(n * h * w), *args)
