"""PP-OCRv5 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The pipeline is `model.Portable`'s (`fastforks.ocr._mlx_host.read`, bit-exact to the torch steps, its pixel steps on
the GPU); both networks are `mlx_net`'s, their arrays from the conversion cache.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

from fastforks.ocr._runner import MAX_CANDIDATES, Runner

from .params import Params

if TYPE_CHECKING:
    from fastforks.ocr._runner import Context

REC_BATCH = 6  # fixed: PaddleX OCR pipeline `TextRecognition.batch_size`


class MlxPortable(Runner):
    """Both PP-OCRv5 networks written in MLX operations (`mlx_net`), from the conversion cache."""

    arrays = "numpy"
    Params = Params
    dtypes = ("float32", "float16")
    batch = None
    max_candidates = MAX_CANDIDATES  # DB contours scored per page

    def __init__(self, ctx: Context) -> None:
        """Build both MLX networks (the checkpoints only on a cache miss); no PyTorch network is kept."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        det_program, det_params, rec_program, rec_params, rec_config = ctx.weights()
        chars = json.loads(rec_config.read_text(encoding="utf-8"))["PostProcess"]["character_dict"]
        self.chars = ["", *chars, " "]  # blank, the dictionary, the space (`use_space_char`)
        server, classes = ctx.params.server, len(self.chars)

        def real(kind: str, program: object, params: object, n: int = 0) -> object:
            from .model import _net  # noqa: PLC0415 - imports torch: a first conversion only

            return _net(kind, program, params, server=server, classes=n)  # ty: ignore[invalid-argument-type]

        def skeleton(kind: str, n: int = 0) -> object:
            from .net import build  # noqa: PLC0415 - imports torch: only without a stored structure

            return build(kind, server, n)[0]

        self.det = mlx_port.recorded(
            ctx,
            f"{mlx_net.LAYOUT}-det",
            lambda net: mlx_net.Detector(net, ctx.dtype),
            real=lambda: real("det", det_program, det_params),
            skeleton=lambda: skeleton("det"),
            sources=mlx_net.SOURCES,
        )
        self.rec = mlx_port.recorded(
            ctx,
            f"{mlx_net.LAYOUT}-rec",
            lambda net: mlx_net.Recognizer(net, ctx.dtype),
            real=lambda: real("rec", rec_program, rec_params, classes),
            skeleton=lambda: skeleton("rec", classes),
            sources=mlx_net.SOURCES,
        )
        request_cache(self, 128)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray | list[str]]:  # ty: ignore[invalid-method-override] - an array runner
        """Text lines of a `[1, 3, H, W]` RGB image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.ocr import _mlx_host  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        dtype = getattr(mx, self.ctx.dtype)
        return _mlx_host.read(
            image,
            lambda x: np.array(self.det(x.astype(dtype)))[0],
            lambda x: self.rec(x.astype(dtype)),
            self.chars,
            batch=REC_BATCH,
            box_threshold=p.box_threshold,
            unclip_ratio=p.unclip_ratio,
            max_candidates=self.max_candidates,
        )


RUNNERS = {"portable_mlx": MlxPortable}
