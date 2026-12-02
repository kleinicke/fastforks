"""Marigold V2 on Apple MLX, NumPy in and out: imports no PyTorch.

The VAE and the transformer (`mlx_net`) read the lean checkpoint lazily, NF4 kept packed; the antialiased resize of the
input, the seeded noise (`params.randn`: PyTorch's CPU generator in NumPy) and the RoPE tables are NumPy, the resize of
the depth back to the input size runs on the GPU. `model.py` keeps the torch runners.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.depth._runner import Runner

from .params import LATENT_CHANNELS, VAE_SCALE, Params, prepare, randn

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the VAE and the transformer in `mx` operations, NF4 kept packed.

    `stream` (default) reads the transformer blocks from the weight file one block ahead per call instead of keeping
    the 8.5 GB resident.
    """

    arrays = "numpy"
    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Open the checkpoint in MLX (the VAE and constants resident; the blocks too with `stream=False`)."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - needs the mlx extra

        self.net = mlx_net.Net(ctx.weights()[0], stream=ctx.params.stream)
        self.noise: tuple[tuple[int, ...], np.ndarray] | None = None

    def _noise(self, shape: tuple[int, ...]) -> np.ndarray:
        """The seeded noise of `shape`, redrawn when the shape changes."""
        if self.noise is None or self.noise[0] != shape:
            self.noise = (shape, randn(shape, self.ctx.params.seed))
        return self.noise[1]

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        intrinsics: np.ndarray | None,  # noqa: ARG002 - unused
    ) -> dict[str, np.ndarray]:
        """Affine-invariant log depth of one image."""
        from fastforks.shared import mlx_bilinear  # noqa: PLC0415 - imports mlx

        x = prepare(image, self.ctx.params.long_side)
        b, h, w = x.shape[0], x.shape[-2] // VAE_SCALE, x.shape[-1] // VAE_SCALE
        d = self.net(x, self._noise((b, LATENT_CHANNELS, h, w)))  # [1, H, W, 1]
        size = tuple(image.shape[-2:])
        if tuple(d.shape[1:3]) != size:
            d = mlx_bilinear.resize(d, size)
        return {"depth": np.array(d[..., 0], copy=False)}


RUNNERS = {"portable_mlx": MlxPortable}
