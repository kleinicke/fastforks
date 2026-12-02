"""ConvNeXt features on Apple MLX, NumPy in and out: imports no torch from a warm conversion cache."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.features._runner import Runner
from fastforks.shared import libnet

if TYPE_CHECKING:
    from fastforks.features._runner import Context

_LAYOUT = "convnext-features-v1"


class Mlx(Runner):
    """The channels-last MLX backbone (`libnet.mlx_cnn.convnext_forward`), its arrays from the conversion cache."""

    arrays = "numpy"
    batch = None
    Params = libnet.Params
    num_prefix_tokens = 0

    def __init__(self, ctx: Context) -> None:
        """Convert (or read from the cache) the verified timm network."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.libnet import mlx_cnn  # noqa: PLC0415 - imports mlx

        def real() -> Any:  # noqa: ANN401 - a torch module
            from .model import _network  # noqa: PLC0415 - imports torch: a first conversion only

            return _network(ctx)

        def skeleton() -> Any:  # noqa: ANN401 - a torch module
            from fastforks.shared.libnet import skeleton as build  # noqa: PLC0415 - imports torch

            net: Any = build(ctx)
            net.reset_classifier(0)
            return net

        def make(net: Any) -> SimpleNamespace:  # noqa: ANN401
            return SimpleNamespace(
                forward=mlx_cnn.convnext_forward(net, ctx), hidden=net.num_features, layers=len(net.stages)
            )

        built = mlx_port.recorded(
            ctx,
            _LAYOUT,
            make,
            real=real,
            skeleton=skeleton,
            sources=(Path(mlx_cnn.__file__), Path(__file__)),
        )
        self.forward, self.hidden_size, self.num_layers = built.forward, built.hidden, built.layers

    def __call__(self, image: np.ndarray, layers: tuple[int, ...]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Last-stage tokens and pooled embedding of a normalised `[B, 3, H, W]` batch."""
        del layers
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        x = mx.array(np.ascontiguousarray(image.transpose(0, 2, 3, 1))).astype(getattr(mx, self.ctx.dtype))
        tokens, pooled = self.forward(x)
        return {"last_hidden_state": np.array(tokens), "pooler_output": np.array(pooled)}


RUNNERS = {"portable_mlx": Mlx, "kernels_mlx": Mlx}
