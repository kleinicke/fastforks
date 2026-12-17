"""Perception Encoder runners: timm's network walked by `fastforks.shared.libnet.features`.

On Apple MPS, kernels is the portable network with the interleaved RoPE as a Metal kernel (`vit_metal`). On Apple MLX
the network is written by hand (`mlx.py`, `mlx_features`).
"""

from fastforks.shared import mlx_wrap
from fastforks.shared.libnet import features

from .params import Params


class Portable(features.Portable):
    """PyTorch inference with optional block streaming."""

    Params = Params


class Kernels(features.TowerKernels):
    """Fused CUDA inference with optional block streaming."""

    Params = Params

    def _flash_min_tokens(self, head_dim: int) -> int | None:
        """Use longer sequences on the small encoders and on the 96-wide Giant."""
        if head_dim not in (64, 96):
            return None
        # On Tiny the smaller head count favors SDPA until a 48 by 64 patch grid.
        if head_dim == 64 and self.hidden_size == 192:  # noqa: PLR2004 - Tiny
            return 3072
        return 1024 if self.hidden_size in (768, 1024) else 2048


class MetalKernels(features.MetalKernels):
    """Metal RoPE with resident weights."""

    Params = Params


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "kernels_mps": MetalKernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=(), methods=("_forward",))}
