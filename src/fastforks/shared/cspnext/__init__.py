"""CSPNeXt (mmdetection 3.3.0, arch P5), the backbone of RTMDet and RTMPose, inference only.

A 3-conv stem (stride 2), then four stages, each a 3 x 3 stride-2 conv and a `CSPLayer`; the last stage has an SPP
bottleneck (max pools 5, 9, 13) before it. A `CSPLayer` splits into a main branch (1 x 1 conv, `CSPNeXtBlock`s: 3 x 3
conv, then 5 x 5 depthwise + 1 x 1 pointwise, residual) and a 1 x 1 shortcut, concatenates them, applies channel
attention (global average pool, 1 x 1 conv with bias, hard sigmoid, multiply; backbone only) and a final 1 x 1 conv.

Every conv is followed by BatchNorm (eps 1e-5) and SiLU; `fold_bn` folds the BatchNorm of a reference state dict into
the convs, so the modules here have none. Depth and width scale with `deepen` / `widen`; `depthwise` (RTMDet nano)
replaces the 3 x 3 convs outside the stem by depthwise + 1 x 1. The module names are mmdet's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# (in, out, blocks, identity shortcut in the blocks); the last stage also has the SPP bottleneck
STAGES = (
    (64, 128, 3, True),
    (128, 256, 6, True),
    (256, 512, 6, True),
    (512, 1024, 3, False),
)  # fixed: CSPNeXt P5 at 1.0
SPP_POOLS = (5, 9, 13)  # fixed: architecture (SPP bottleneck kernels of the last stage)
DW_KERNEL = 5  # fixed: architecture (CSPNeXtBlock depthwise kernel)
BN_EPS = 1e-5  # fixed: architecture (SyncBN default of the configs)

if TYPE_CHECKING:
    from ._torch import SPP as SPP
    from ._torch import Attention as Attention
    from ._torch import Block as Block
    from ._torch import ConvAct as ConvAct
    from ._torch import CSPLayer as CSPLayer
    from ._torch import CSPNeXt as CSPNeXt
    from ._torch import Separable as Separable
    from ._torch import blocks_of as blocks_of
    from ._torch import conv3 as conv3
    from ._torch import fold_bn as fold_bn

_TORCH = frozenset(
    [
        "ConvAct",
        "Separable",
        "conv3",
        "Block",
        "Attention",
        "CSPLayer",
        "SPP",
        "blocks_of",
        "CSPNeXt",
        "fold_bn",
    ]
)


def __getattr__(name: str) -> object:
    """The torch modules (`_torch`), imported at first use: `mlx_net` imports this package without torch."""
    if name in _TORCH:
        from . import _torch  # noqa: PLC0415 - imports torch

        return getattr(_torch, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
