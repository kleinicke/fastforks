"""EdgeTAM on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The RepViT trunk and neck are `mlx_net`; the input, the prompt side and the mask resize are SAM 2's (`sam2.mlx`). The
weights come from the conversion cache; `model` (PyTorch) is imported only for a first load, which converts the
checkpoint, or if the cached structure does not suffice.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastforks.promptable_segmentation.models.sam2.mlx import MlxPortable as Sam2Mlx

from .params import Params

if TYPE_CHECKING:
    from fastforks.promptable_segmentation._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


class MlxPortable(Sam2Mlx):
    """Apple MLX (`device="mlx"`): the RepViT trunk (`mlx_net`) and SAM 2's MLX prompt side (conversion cache)."""

    Params = Params
    video = False
    layout = "edgetam-mlx-v1"

    def _sources(self) -> tuple[Path, ...]:
        """The SAM 2 heads' files plus the RepViT trunk, its shared blocks and this family's network."""
        from fastforks.shared.libnet import mlx_cnn  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        mine = (Path(mlx_net.__file__), Path(mlx_cnn.__file__), Path(__file__), Path(__file__).with_name("model.py"))
        return (*super()._sources(), *mine)

    def _real_net(self, ctx: Context) -> Any:  # noqa: ANN401 - the upstream network with its weights
        from .model import _net  # noqa: PLC0415 - imports torch: a first load

        return _net(ctx)

    def _skeleton_net(self, ctx: Context) -> Any:  # noqa: ANN401 - the same network, no weights
        from .model import EdgeTam  # noqa: PLC0415 - imports torch: the torch skeleton

        return EdgeTam(ctx.params)

    def _mlx_encoder(self, net: Any, tokens: int) -> Any:  # noqa: ANN401, ARG002 - the prompt side's token grid
        """The folded RepViT trunk and neck of `net` on MLX (`mlx_net.MlxEncoder`)."""
        from fastforks.promptable_segmentation.models.sam2.mlx_net import neck_of  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        return mlx_net.MlxEncoder(net.image_encoder.trunk.body, neck_of(net), self.ctx.dtype)


RUNNERS = {"portable_mlx": MlxPortable}
