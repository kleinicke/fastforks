"""nnFoundation on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import OptionsError, WeightsError
from fastforks.volume._runner import EncoderRunner

from .params import Params, res_enc_l

if TYPE_CHECKING:
    from fastforks.volume._runner import Context

__all__ = ["RUNNERS"]


def _normalise(x: np.ndarray) -> np.ndarray:
    """`model.normalise` in NumPy: float64 mean and std per channel, then float32 subtract and divide (same bits)."""
    out = np.empty(x.shape, np.float32)
    with np.errstate(all="ignore"):  # a volume with inf / NaN voxels gives NaN maps, as in torch
        for c in range(x.shape[0]):
            d = x[c].astype(np.float64)
            mean = d.mean()
            d -= mean
            d *= d
            std = max(float(np.sqrt(d.mean())), 1e-8)
            del d
            np.subtract(x[c], np.float32(mean), out=out[c])
            out[c] /= np.float32(std)
    return out


def _padded(x: np.ndarray, arch: str, multiple: int, max_size: int | None) -> np.ndarray:
    """`model._padded` in NumPy: `[1, C, *padded]` of `[C, D, H, W]`, zeros at the far end (ViT: the fixed size)."""
    target = [max_size or 0] * 3 if arch == "vit" else [-(-n // multiple) * multiple for n in x.shape[1:]]
    pads = [(0, 0), *((0, t - n) for n, t in zip(x.shape[1:], target, strict=True))]
    return (np.pad(x, pads) if any(p for _, p in pads) else x)[None]


class MlxPortable(EncoderRunner):
    """The encoder in MLX operations (`mlx_net`: no exported graph), CNN or ViT by the variant."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the MLX encoder from the conversion cache (the checkpoint and PyTorch only on a miss)."""
        super().__init__(ctx)
        if ctx.params.stream:
            msg = "stream=True requires CUDA for nnFoundation layer transfers"
            raise OptionsError(msg)
        from fastforks._core.mlx import convert_cached, request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.arch = arch = ctx.params.arch
        if arch == "cnn":
            plan = res_enc_l()
            self.strides, self.widths, self.multiple = (1, 2, 4, 8, 16, 32), plan.features, 32

            def build_cnn() -> tuple[dict, dict]:
                from . import model  # noqa: PLC0415 - imports torch: a miss only

                weights = ctx.state_dict(0, key="network_weights", strip="")
                sd = model._encoder_keys(weights, ("encoder.",), "encoder.")  # noqa: SLF001
                return mlx_net.prepare_cnn(sd, plan), {}

            arrays = convert_cached(
                ctx, mlx_net.CNN_LAYOUT, build_cnn, dtype=ctx.dtype, fp32=mlx_net.fp32_cnn, sources=mlx_net.SOURCES
            ).arrays
            self.net: Any = mlx_net.MlxResEnc(arrays, plan, ctx.dtype)
        elif arch == "vit":
            self.strides, self.widths, self.multiple, self.max_size = (8,), (1056,), 8, 192
            heads, depth = 16, 40

            def build_vit() -> tuple[dict, dict]:
                from . import model  # noqa: PLC0415 - imports torch: a miss only

                weights = ctx.state_dict(0, key="network_weights", strip="")
                sd = model._encoder_keys(weights, ("down_projection.", "eva."))  # noqa: SLF001
                rope = model._rope(192 // 8, round(1056 // heads / 1.5))  # noqa: SLF001
                return mlx_net.prepare_vit(sd, rope, heads, depth), {}

            arrays = convert_cached(
                ctx, mlx_net.VIT_LAYOUT, build_vit, dtype=ctx.dtype, fp32=mlx_net.fp32_vit, sources=mlx_net.SOURCES
            ).arrays
            self.net = mlx_net.MlxPrimus(arrays, ctx.dtype, size=192, patch=8, heads=heads, depth=depth)
        else:
            msg = f"{ctx.variant.ref}: unknown nnFoundation arch {arch!r}"
            raise WeightsError(msg)
        request_cache(self, 256)

    def __call__(self, volume: np.ndarray) -> dict[str, tuple[np.ndarray, ...]]:  # ty: ignore[invalid-method-override] - an array runner
        """Feature maps of one float32 `[C, D, H, W]` volume, cropped to the input."""
        x = _padded(_normalise(volume), self.arch, self.multiple, self.max_size)
        return {"features": tuple(self.net(x, volume.shape[1:]))}


RUNNERS = {"portable_mlx": MlxPortable}
