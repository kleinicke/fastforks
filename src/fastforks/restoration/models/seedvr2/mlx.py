"""SeedVR2 on Apple MLX: NumPy in and out, no torch (`mlx_net`, weights read straight from the checkpoints).

An array runner (`Runner.arrays = "numpy"`): the antialiased bicubic resize, both seeded noises (`fastforks.shared.
torch_rng`: PyTorch's CPU generator in NumPy) and the window plans are NumPy; the transformer and the VAE are `mx`
operations. `model.py` keeps the torch runners.

Weights are read block by block from the bf16 checkpoints into the run dtype, or with `quant = "nf4"` the blocks' linear
weights are quantised to NF4 as on CUDA. `stream` (default on) keeps the blocks that fit in `MLX_RESIDENT_SHARE` of
unified memory and reads the others from the weight file per call.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks.restoration._runner import Runner
from fastforks.shared.mlx_resize import antialias_host
from fastforks.shared.torch_rng import Generator

from .params import CONFIGS, LATENT, SPATIAL, Params

if TYPE_CHECKING:
    from fastforks.restoration._runner import Context

__all__ = ["MLX_RESIDENT_SHARE", "RUNNERS", "MlxPortable"]

MLX_RESIDENT_SHARE = 0.25  # fixed: MLX memory budget, see below
"""MLX `stream=True`: share of unified memory the transformer blocks may keep resident; the rest are read per call."""


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the transformer and VAE in `mx` operations (`mlx_net`)."""

    arrays = "numpy"
    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Read the checkpoints into MLX."""
        super().__init__(ctx)
        if ctx.params.quant != "none":
            print(f"{ctx.variant.ref}: quant={ctx.params.quant!r}, transformer block weights quantised at load")  # noqa: T201
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared.mlx_weights import DTYPES  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        p = ctx.params
        if p.keep:
            msg = f"keep={p.keep} applies to CUDA streaming only; on MLX `stream` keeps what fits in unified memory"
            raise ValueError(msg)
        dit, vae = ctx.weights()
        resident = int(MLX_RESIDENT_SHARE * mx.device_info()["memory_size"])
        if p.quant == "none" and p.stream:
            print(  # noqa: T201
                f"{ctx.variant.ref}: stream=True, transformer blocks beyond {resident / 2**30:.1f} GiB are read from "
                "the weight file per call"
            )
        elif p.quant == "none":
            _require_mlx_ram(ctx.variant.ref, (dit, vae), DTYPES[ctx.dtype].size)
        self.net = mlx_net.Net(
            dit, vae, CONFIGS[p.variant], DTYPES[ctx.dtype], quant=p.quant == "nf4", stream=p.stream, resident=resident
        )
        self.key: tuple[int, int, int] | None = None
        self.eps = self.z = np.empty(0, np.float32)

    def _noise(self, size: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        """The posterior noise `[1, 16, t, h, w]`, then the diffusion noise `[t, h, w, 16]`, from one seeded stream."""
        if size != self.key:
            g = Generator(self.ctx.params.seed)
            self.eps = g.randn((1, LATENT, *size))
            self.z = g.randn((*size, LATENT))
            self.key = size
        return self.eps, self.z

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The restored frame `[1, 3, H, W]` in `[0, 1]` -> `scale x` the (padded) input size."""
        s = self.ctx.params.scale
        h, w = image.shape[-2] * s, image.shape[-1] * s
        x = np.clip(antialias_host(np.ascontiguousarray(image, np.float32), (h, w), "bicubic"), 0.0, 1.0)
        eps, z = self._noise((1, h // SPATIAL, w // SPATIAL))
        y = self.net(x * np.float32(2.0) - np.float32(1.0), eps, z)
        return {"image": np.clip(y, -1.0, 1.0) * np.float32(0.5) + np.float32(0.5)}


def _require_mlx_ram(ref: str, paths: tuple[str | Path, ...], itemsize: int) -> None:
    """Fail clearly when the resident weights (the bf16 checkpoints in the run dtype) exceed 80 % of unified memory.

    Without the check a 7 B transformer in bf16 (16.5 GB) on a 16 GB Mac pages the weights to swap on every call.
    """
    from fastforks._core.mlx import mx  # noqa: PLC0415

    need = sum(Path(p).stat().st_size for p in paths) * itemsize // 2
    ram = int(mx.device_info()["memory_size"])
    if need > 0.8 * ram:
        msg = (
            f"{ref}: the weights need {need / 2**30:.1f} GiB resident in MLX, but this Mac has {ram / 2**30:.0f} GiB "
            'of unified memory: pass quant="nf4" (the transformer blocks in 4 bit, ~3.5x smaller) or use a Mac with '
            "more memory"
        )
        raise MemoryError(msg)


RUNNERS = {"portable_mlx": MlxPortable}
