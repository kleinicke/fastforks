"""MiDaS v3.1 DPT-BEiT-L shared by MiDaS (`dpt_beit_large_512`) and ZoeDepth: see `_torch` for the PyTorch network.

The torch building blocks are imported at first use (`__getattr__`), so `mlx_net` imports this package without torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._torch import HEAD_SCALE as HEAD_SCALE
    from ._torch import DPTDepthModel as DPTDepthModel
    from ._torch import dpt_beit_large as dpt_beit_large
    from ._torch import load as load
    from ._torch import scale_head as scale_head
    from ._torch import use_sdpa_attention as use_sdpa_attention

__all__ = ["HEAD_SCALE", "DPTDepthModel", "dpt_beit_large", "load", "scale_head", "use_sdpa_attention"]

_TORCH = frozenset(__all__) | {"UNUSED", "_INDEX"}


def __getattr__(name: str) -> object:
    """The torch building blocks (`_torch`), imported at first use."""
    if name in _TORCH:
        from . import _torch  # noqa: PLC0415 - imports torch

        return getattr(_torch, name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
