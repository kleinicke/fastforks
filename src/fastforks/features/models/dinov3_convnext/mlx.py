"""DINOv3 ConvNeXt on Apple MLX, NumPy in and out: imports no torch from a warm conversion cache."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.features._runner import Runner

from .params import SIZES, Params

if TYPE_CHECKING:
    from fastforks.features._runner import Context

_LAYOUT = "dinov3-convnext-v1"


class Mlx(Runner):
    """The channels-last MLX trunk (`libnet.mlx_cnn.dino_convnext_forward`), its arrays from the conversion cache."""

    arrays = "numpy"
    batch = None
    Params = Params
    num_prefix_tokens = 1

    def __init__(self, ctx: Context) -> None:
        """Convert (or read from the cache) the verified checkpoint."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.libnet import mlx_cnn  # noqa: PLC0415 - imports mlx

        def skeleton() -> Any:  # noqa: ANN401 - a torch module
            from .model import ConvNext  # noqa: PLC0415 - imports torch

            return ConvNext(ctx.params.arch)

        def real() -> Any:  # noqa: ANN401 - a torch module
            import torch  # noqa: PLC0415 - a first conversion only

            from fastforks._core.checkpoint import load_strict  # noqa: PLC0415

            with torch.device("meta"):
                net = skeleton()
            load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint", assign=True)
            return net

        def make(net: Any) -> SimpleNamespace:  # noqa: ANN401
            return SimpleNamespace(forward=mlx_cnn.dino_convnext_forward(net, ctx))

        built = mlx_port.recorded(
            ctx, _LAYOUT, make, real=real, skeleton=skeleton, sources=(Path(mlx_cnn.__file__), Path(__file__))
        )
        self.forward = built.forward
        self.hidden_size, self.num_layers = SIZES[ctx.params.arch][1][-1], len(SIZES[ctx.params.arch][0])

    def __call__(self, image: np.ndarray, layers: tuple[int, ...]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Normalised pooled and stride-32 grid tokens."""
        del layers
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        x = mx.array(np.ascontiguousarray(image.transpose(0, 2, 3, 1))).astype(getattr(mx, self.ctx.dtype))
        last = np.array(self.forward(x))
        return {"last_hidden_state": last, "pooler_output": last[:, 0]}


RUNNERS = {"portable_mlx": Mlx, "kernels_mlx": Mlx}
