"""OCR kernels: RGB image tensors to BGR bytes, depthwise 9x9 convolution on NCHW fp16 maps."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {"bgr_bytes": "ppll", "dw_nchw_k9": "ppppiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def levels(image: torch.Tensor) -> torch.Tensor:
    """Reorder RGB planes and round normalized inputs to eight-bit levels."""
    if image.dtype == torch.uint8:
        return image.flip(1)
    x = image.float().contiguous()
    out = torch.empty_like(x, dtype=torch.uint8)
    load(x.device).launch("bgr_bytes", *linear(x.numel()), x, out, x.shape[2] * x.shape[3], x.numel())
    return out


def depthwise9(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """`conv2d(x, w, bias, padding=4, groups=C)` for fp16 NCHW `x` and depthwise 9x9 weights `[C, 1, 9, 9]`."""
    n, c, h, wd = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    grid = ((wd + 63) // 64, (h + 31) // 32, n * c)
    b = None if bias is None else bias.reshape(c).contiguous()
    load(x.device).launch("dw_nchw_k9", grid, (256, 1, 1), x, w.contiguous(), b, out, c, h, wd)
    return out
