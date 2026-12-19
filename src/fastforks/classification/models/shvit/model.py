"""SHViT: the timm network with the variant's weights, run through `fastforks._optimize`."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, cast

from fastforks._core.patch import base_type
from fastforks.shared import libnet

if TYPE_CHECKING:
    import torch

    from fastforks._core.runner import Context


@functools.cache
def _rows_gemm() -> type[torch.nn.Module]:
    import torch  # noqa: PLC0415 - CUDA kernels only: the MLX import path stays torch-free
    import torch.nn.functional as F  # noqa: PLC0415

    class RowsGemm(torch.nn.Module):
        """A 1x1 stride-1 Conv2d as one GEMM over the channels-last pixel rows (cuBLAS takes any channel count)."""

        w: torch.Tensor
        b: torch.Tensor | None

        def __init__(self, conv: torch.nn.Conv2d) -> None:
            super().__init__()
            self.register_buffer("w", conv.weight.detach().reshape(conv.out_channels, conv.in_channels).contiguous())
            self.register_buffer("b", None if conv.bias is None else conv.bias.detach())

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """`[B, C, H, W]` (channels-last) -> `[B, K, H, W]` (channels-last)."""
            return F.linear(x.permute(0, 2, 3, 1), self.w, self.b).permute(0, 3, 1, 2)

    return RowsGemm


def _gemm_misaligned_pointwise(net: torch.nn.Module) -> int:
    """Replace the fp16 1x1 convs whose C or K is not a multiple of 8 (left to cuDNN by the fused-conv pass)."""
    import torch  # noqa: PLC0415 - see `_rows_gemm`

    rows_gemm = _rows_gemm()
    n = 0
    for mod in list(net.modules()):
        for name, c in list(mod.named_children()):
            conv = cast("torch.nn.Conv2d", c)  # checked by `base_type` first
            if (
                base_type(c) is torch.nn.Conv2d
                and conv.kernel_size == (1, 1)
                and conv.stride == (1, 1)
                and conv.padding == (0, 0)
                and conv.groups == 1
                and conv.weight.dtype == torch.half
                and (conv.in_channels % 8 or conv.out_channels % 8)
            ):
                setattr(mod, name, rows_gemm(conv))
                n += 1
    return n


class Kernels(libnet.CNNKernels):
    """CNN kernels; the stage-3 1x1 convs with 308 / 66 channels (s2) run as cuBLAS GEMMs on the pixel rows.

    cuDNN pads and transposes those misaligned convs on every call: on the Orin 7 of them took 2.6 of the 5.4 ms GPU
    time of a 224 crop (`nchwToNhwc` + padding), the GEMMs a few microseconds each.
    """

    def __init__(self, ctx: Context) -> None:
        """Build the CNN kernels network, then move the misaligned 1x1 convs to GEMMs."""
        super().__init__(ctx)
        if ctx.device.type == "cuda":
            _gemm_misaligned_pointwise(self.net)


RUNNERS = {
    "portable": libnet.Portable,
    "kernels": Kernels,
    "portable_mlx": libnet.Mlx,
    "kernels_mlx": libnet.Mlx,
}
