"""RF-DETR's architecture fields and fixed sizes (no PyTorch: the MLX runners read them), and its network's loader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .net import RFDETR

VIT_DIM, VIT_HEADS, DEPTH = 384, 6, 12  # fixed: DINOv2-small
GLOBAL_BLOCKS = (3, 6, 9)  # fixed: the blocks that attend over all windows
OUT_BLOCKS = (2, 5, 8, 11)  # fixed: the blocks whose outputs the projector joins
DIM = 256  # fixed: `hidden_dim`
SA_HEADS, CA_HEADS, POINTS = 8, 16, 2  # fixed: heads of the decoder's self- and cross-attention, points per head


@dataclass(frozen=True)
class Arch:
    """What differs between the RF-DETR checkpoints."""

    patch_size: int
    num_windows: int
    resolution: int
    dec_layers: int
    num_queries: int
    num_select: int
    num_classes: int
    num_keypoints: int
    segmentation_head: bool


def network(a: Arch) -> RFDETR:
    """The network without its weights."""
    from .net import RFDETR  # noqa: PLC0415 - PyTorch

    return RFDETR(a).eval()


def loaded(ctx: Any) -> RFDETR:  # noqa: ANN401 - a detection or pose `Context`
    """The network with the checkpoint of `ctx`: float32 on the CPU, or float16 from our converted file."""
    from fastforks._core.checkpoint import Inert  # noqa: PLC0415 - PyTorch

    from .net import used  # noqa: PLC0415

    net = network(ctx.params)
    state = ctx.state_dict(key="model", strip="", extra={("argparse", "Namespace"): Inert})
    net.load_state_dict(used(state, ctx.params.num_queries))
    return net
