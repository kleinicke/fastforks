"""CoAtNet: the timm network with the variant's weights, run through `fastforks._optimize`."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from fastforks.shared import libnet

if TYPE_CHECKING:
    import torch

    from fastforks._core.runner import Context


_ARCH = "coatnet_0_rw_224.sw_in1k"


# coatnet_2 (in12k) drifts past the golden tolerance (logits mean |diff| 0.008) with fused convs: keep its native convs.
_NATIVE_CONVS = frozenset({"coatnet_2_rw_224.sw_in12k_ft_in1k", "coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k"})


# High-contrast patterns push the second MBConv stage past 65,504 in both CUDA modes.
_RMLP_224 = "coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k"
_RMLP_384 = "coatnet_rmlp_2_rw_384.sw_in12k_ft_in1k"


def _network(ctx: Context) -> torch.nn.Module:
    net = libnet.build(ctx)
    arch = ctx.params.arch
    if arch in {_RMLP_224, _RMLP_384} and ctx.device.type == "cuda" and ctx.dtype == "float16":
        from torch import nn  # noqa: PLC0415

        from fastforks._optimize.fold import Float32Block  # noqa: PLC0415

        blocks = net.get_submodule("stages.1.blocks")
        if not isinstance(blocks, nn.Sequential):
            msg = "CoAtNet expected a sequential MBConv stage"
            raise TypeError(msg)
        if arch == _RMLP_224:
            # Only the negative tail before SiLU overflows at 224 px.
            for block in blocks[4:]:
                block.set_submodule("norm2", Float32Block(block.get_submodule("norm2")))
        else:
            # At 384 px, values up to 3.05e6 persist through the squeeze-and-excitation layers.
            net.set_submodule("stages.1.blocks", nn.Sequential(*list(blocks[:3]), Float32Block(blocks[3:])))
    return net.eval()


class Portable(libnet.Portable):
    """Preserve the high-range MBConv activations in CUDA fp16 inference."""

    network = staticmethod(_network)


class Kernels(libnet.CNNKernels):
    """CoAtNet warms each fixed crop and batch on its first eager request; fused convs except the sensitive variants."""

    network = staticmethod(_network)
    _graph_capture_warmup = False

    @property
    def fuse_convs(self) -> bool:
        """Fuse convolutions unless the variant's architecture is in `_NATIVE_CONVS`."""
        return self.ctx.params.arch not in _NATIVE_CONVS

    def _probe_batchnorm(self, net: torch.nn.Module, /) -> bool:
        ctx = self.ctx
        if (
            sys.platform == "linux"
            and ctx.mode == "kernels"
            and ctx.device.type == "cuda"
            and ctx.dtype == "float16"
            and ctx.variant.ref == f"{_ARCH}@1"
            and ctx.params.arch == _ARCH
            and ctx.user_weights is None
            and ctx.user_state is None
        ):
            lib = libnet.timm()
            arch = lib.models.maxxvit.MaxxVit
            if (
                lib.__version__ == "1.0.30"
                and isinstance(net, arch)
                and getattr(net.forward, "__func__", None) is arch.forward
            ):
                return False  # this fixed architecture's hook probe folds zero pairs; FX still fuses them
        return True


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": libnet.Mlx,
    "kernels_mlx": libnet.Mlx,
}
