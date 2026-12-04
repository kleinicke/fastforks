"""HQ-SAM on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The ViT image encoder and the HQ feature are `shared.mlx_sam`. The prompt encoder, mask decoder and mask resize are
`mlx_sam_heads`', the preprocessing and prompt scaling `_sam_mlx.SamArrays`'. The weights come from the conversion
cache; `model` (PyTorch) is imported only for a first load, which converts the checkpoint, or if the cached structure
does not suffice.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastforks.promptable_segmentation._sam_mlx import SamArrays

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.promptable_segmentation._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]

LAYOUT = "sam-hq-mlx-v1"  # the MLX builders' version (the conversion cache's layout tag)
SOURCES = (
    Path(__file__).parents[3] / "shared" / "mlx_sam.py",
    Path(__file__).parents[3] / "shared" / "mlx_sam_heads.py",
    Path(__file__),
    Path(__file__).with_name("model.py"),  # the network's structure
)


class MlxPortable(SamArrays):
    """Apple MLX: the image encoder and HQ feature (`mlx_sam`) and the prompt side (`mlx_sam_heads`)."""

    Params = Params
    NECK = "float32"  # the neck's two convolutions (a measured choice: `mlx_sam`'s docstring)

    def __init__(self, ctx: Context) -> None:
        """The MLX networks from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks._core.mlx import DTYPES  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port, mlx_sam, mlx_sam_heads  # noqa: PLC0415 - import mlx

        dtype = DTYPES[ctx.dtype]

        def make(net: Any) -> tuple[Any, mlx_sam_heads.MlxPrompts, mlx_sam_heads.MlxDecoder]:  # noqa: ANN401
            neck = DTYPES[self.NECK]
            prompts = mlx_sam_heads.MlxPrompts(net.prompt_encoder)
            decoder = mlx_sam_heads.MlxDecoder(net.mask_decoder, prompts.dense_pe)
            return (
                mlx_sam.MlxSamEncoder(net.image_encoder, dtype, hq=net.mask_decoder, neck_dtype=neck),
                prompts,
                decoder,
            )

        def real() -> object:
            from .model import _sam  # noqa: PLC0415 - imports torch: a first load

            return _sam(ctx)

        def skeleton() -> object:
            import torch  # noqa: PLC0415 - the torch skeleton

            from fastforks._core.deferred_init import skipped_init  # noqa: PLC0415 - imports torch

            from .model import Sam  # noqa: PLC0415 - imports torch

            # Unfilled CPU tensors, not the meta device: the vendored modules would import `torch._dynamo` there.
            with torch.device("cpu"), skipped_init():
                return Sam(ctx.params)

        self.mlx, self.mlx_prompts, self.mlx_decoder = mlx_port.recorded(
            ctx, f"{LAYOUT}-{self.NECK}", make, real=real, skeleton=skeleton, sources=SOURCES
        )

    def embed(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Image embedding `[1, 256, 64, 64]` and HQ feature `[1, 32, 256, 256]`, float32."""
        embedding, hq = self.mlx(self.pixels(image, self.ctx.params.image_size))
        return {"image_embeddings": self.twins.host(embedding), "hq_features": self.twins.host(hq)}


RUNNERS = {"portable_mlx": MlxPortable}
