"""PP-OCRv6 on Apple MLX, NumPy in and out: imports no PyTorch.

The pipeline is `fastforks.ocr._mlx_host.read` (its pixel steps on the GPU, the DB boxes and CTC decoding on the CPU);
both networks are `mlx_net.Program`s over the Paddle programs read in NumPy (`prog.Program`), the weights from the
conversion cache (the checkpoints only on a miss).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.ocr._runner import Runner

from .params import Params, dictionary

if TYPE_CHECKING:
    from pathlib import Path

    from fastforks.ocr._runner import Context

REC_BATCH = 6  # fixed: PaddleX OCR pipeline `TextRecognition.batch_size`


class MlxPortable(Runner):
    """Both PP-OCRv6 networks written in MLX operations (`mlx_net`)."""

    arrays = "numpy"
    Params = Params
    dtypes = ("float32", "float16")
    batch = None
    max_candidates = 3000  # fixed: the models' `inference.yml` `max_candidates`

    def __init__(self, ctx: Context) -> None:
        """Parse both programs once and build their MLX operators."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.paddle_params import read, skeleton  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415 - imports mlx
        from .prog import Program  # noqa: PLC0415

        det_program, det_params, rec_program, rec_params, rec_config = ctx.weights()
        self.chars = ["", *dictionary(rec_config), " "]  # blank, the dictionary, the space (`use_space_char`)

        def net(kind: str, program: Path, params: Path) -> mlx_net.Program:
            return mlx_port.cached(
                ctx,
                f"{mlx_net.LAYOUT}-{kind}",
                lambda prog: mlx_net.Program(prog, ctx.dtype),
                real=lambda: Program(program, read(program, params)),
                skeleton=lambda: Program(program, skeleton(program)),
                sources=mlx_net.SOURCES,
            )

        self.det = net("det", det_program, det_params)
        self.rec = net("rec", rec_program, rec_params)
        request_cache(self, 128)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray | list[str]]:  # ty: ignore[invalid-method-override] - an array runner
        """Text lines of a `[1, 3, H, W]` RGB image."""
        from fastforks.ocr import _mlx_host  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        return _mlx_host.read(
            image,
            lambda x: np.array(self.det(x))[0, 0],
            self.rec,
            self.chars,
            batch=REC_BATCH,
            box_threshold=p.box_threshold,
            unclip_ratio=p.unclip_ratio,
            max_candidates=self.max_candidates,
        )


RUNNERS = {"portable_mlx": MlxPortable}
