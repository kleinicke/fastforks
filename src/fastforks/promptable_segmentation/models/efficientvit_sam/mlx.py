"""EfficientViT-SAM on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The image encoder is `mlx_net`, the prompt encoder, mask decoder and mask resize are `mlx_sam_heads`', the
preprocessing and prompt scaling `_sam_mlx.SamArrays`'. The weights come from the conversion cache; `model` (PyTorch)
is imported only for a first load, which converts the checkpoint, or if the cached structure does not suffice.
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

LAYOUT = "efficientvit-sam-mlx-v1"  # the MLX builders' version (the conversion cache's layout tag)
SOURCES = (
    Path(__file__).with_name("mlx_net.py"),
    Path(__file__).parents[3] / "shared" / "mlx_sam_heads.py",
    Path(__file__).parents[3] / "kernels" / "conv_mlx" / "ops.py",  # the Winograd-domain weights
    Path(__file__),
    Path(__file__).with_name("model.py"),  # the network's structure
)


class MlxPortable(SamArrays):
    """Apple MLX: the image encoder (`mlx_net`) and the prompt side (`mlx_sam_heads`)."""

    dtypes = ("float32",)
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX networks from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port, mlx_sam_heads  # noqa: PLC0415 - import mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def make(net: Any) -> tuple[mlx_net.MlxEncoder, mlx_sam_heads.MlxPrompts, mlx_sam_heads.MlxDecoder]:  # noqa: ANN401
            encoder = mlx_net.MlxEncoder(net.image_encoder, net.image_encoder.norm, ctx.dtype)
            prompts = mlx_sam_heads.MlxPrompts(net.prompt_encoder)
            return encoder, prompts, mlx_sam_heads.MlxDecoder(net.mask_decoder, prompts.dense_pe)

        def real() -> object:
            from .model import _sam  # noqa: PLC0415 - imports torch: a first load

            return _sam(ctx)

        def skeleton() -> object:
            import torch  # noqa: PLC0415 - the torch skeleton

            from fastforks._core.deferred_init import skipped_init  # noqa: PLC0415 - imports torch

            from .model import Sam  # noqa: PLC0415 - imports torch

            with torch.device("cpu"), skipped_init():
                return Sam(ctx.params)

        self.mlx, self.mlx_prompts, self.mlx_decoder = mlx_port.recorded(
            ctx, LAYOUT, make, real=real, skeleton=skeleton, sources=SOURCES
        )

    def embed(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Image embedding `[1, 256, 64, 64]` float32."""
        x = self.pixels(image, self.ctx.params.input_size, keep_if_long=True)
        return {"image_embeddings": self.twins.host(self.mlx(x))}


RUNNERS = {"portable_mlx": MlxPortable}
