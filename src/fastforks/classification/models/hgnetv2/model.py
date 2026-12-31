"""HGNetV2: the timm network with the variant's weights, run through `fastforks._optimize`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastforks._core.patch import override
from fastforks.shared import libnet

if TYPE_CHECKING:
    import torch

    from fastforks._core.runner import Context


def _stem(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - timm's `StemV2`
    """`StemV2.forward`; the "SAME" max pool ignores its padding, as PaddleClas (and timm from 1.0.32) computes it.

    Older timm pads the pool with zeros, which win over the negative values that B0 to B3 have there. One forward for
    every timm version. Padding both ends and dropping the first row and column pads the far ends without a copy.
    """
    import torch  # noqa: PLC0415 - the MLX import path stays torch-free
    import torch.nn.functional as F  # noqa: PLC0415

    x = self.stem1(x)
    x1 = F.max_pool2d(x, 2, 1, 1)[..., 1:, 1:]
    x2 = self.stem2b(F.pad(self.stem2a(F.pad(x, (0, 1, 0, 1))), (0, 1, 0, 1)))
    return self.stem4(self.stem3(torch.cat([x1, x2], dim=1)))


class _Network:
    def network(self, ctx: Context) -> torch.nn.Module:
        """The timm network with the stem of `_stem`."""
        net: Any = libnet.build(ctx)
        override(net.stem, _stem)
        return net


class Portable(_Network, libnet.Portable):
    """Plain PyTorch."""


class Kernels(_Network, libnet.CNNKernels):
    """Our kernels."""


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": libnet.Mlx,
    "kernels_mlx": libnet.Mlx,
}
