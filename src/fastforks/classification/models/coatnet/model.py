"""CoAtNet: the timm network with the variant's weights, run through `fastforks._optimize`."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from fastforks.shared import libnet

if TYPE_CHECKING:
    import torch


_ARCH = "coatnet_0_rw_224.sw_in1k"


# coatnet_2 (in12k) drifts past the golden tolerance (logits mean |diff| 0.008) with fused convs: keep its native convs.
_NATIVE_CONVS = frozenset({"coatnet_2_rw_224.sw_in12k_ft_in1k", "coatnet_rmlp_2_rw_224.sw_in12k_ft_in1k"})


class Kernels(libnet.CNNKernels):
    """CoAtNet warms each fixed crop and batch on its first eager request; fused convs except the sensitive variants."""

    _graph_capture_warmup = False

    @property
    def fuse_convs(self) -> bool:  # ty: ignore[invalid-method-override]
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
    "portable": libnet.Portable,
    "kernels": Kernels,
    "portable_mlx": libnet.Mlx,
    "kernels_mlx": libnet.Mlx,
}
