"""PP-OCRv6 runners: the PP-OCRv5 pipeline with the v6 networks (`net.Program` replays the Paddle inference graph).

The pipeline is PaddleOCR 3.7's `PaddleOCR` (PaddleX `OCR`) as for PP-OCRv5, with its pipeline settings (det box
threshold 0.6, unclip ratio 1.5, short side at least 64); only the DB candidate limit comes from the model (3000).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastforks.kernels import ocr_levels
from fastforks.ocr._runner import Runner
from fastforks.ocr.models.ppocrv5 import model as v5
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.paddle_params import read

from .net import Program

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import torch

    from fastforks.ocr._runner import Context


@dataclass(frozen=True)
class Params:
    """Card `[options]`.

    Attributes:
        box_threshold: Minimum mean detector score inside a box (PaddleX `text_det_box_thresh`).
        unclip_ratio: Box growth (PaddleX `text_det_unclip_ratio`): offset = area * ratio / perimeter.
    """

    box_threshold: float
    unclip_ratio: float


_DET_GRAPH_PIXELS = 1 << 20


def dictionary(config: Path) -> list[str]:
    """The `character_dict` of a model's `inference.yml` (one single-character entry per line, plain or quoted)."""
    lines = config.read_text(encoding="utf-8").split("\n")  # not splitlines: U+0085 / U+2028 may be characters
    start = lines.index("  character_dict:") + 1
    chars = []
    for line in lines[start:]:
        if not line.startswith("  - "):
            break
        v = line[4:]
        chars.append(v[1:-1].replace("''", "'") if v.startswith("'") else v)
    return chars


def _net(program: Path, params: Path) -> Program:
    return Program(program, read(program, params)).eval()


class Portable(v5.Portable):
    """The PP-OCRv6 networks in plain PyTorch, float32 or float16."""

    Params = Params
    max_candidates = 3000  # fixed: the models' `inference.yml` `max_candidates`

    def __init__(self, ctx: Context) -> None:
        """Build both networks."""
        Runner.__init__(self, ctx)
        det_program, det_params, rec_program, rec_params, rec_config = ctx.weights()
        self.chars = ["", *dictionary(rec_config), " "]  # blank, the dictionary, the space (`use_space_char`)
        self.dtype = ctx.torch_dtype
        self.det = _net(det_program, det_params).to(ctx.device, self.dtype)
        self.rec = _net(rec_program, rec_params).to(ctx.device, self.dtype)

    def _detect(self, x: torch.Tensor) -> torch.Tensor:
        """Detector map `[h, w]` of the normalised input `[1, 3, h, w]`."""
        return self.det(x.to(self.dtype))[0, 0]


class Kernels(Portable):
    """`Portable` with the image levels kernel and CUDA graphs of the networks."""

    module = Runner.module
    _levels = staticmethod(ocr_levels.levels)

    def __init__(self, ctx: Context) -> None:
        """Capture graphs per input shape."""
        super().__init__(ctx)
        self.det_graphs = SmallShapeGraphs(super()._detect, pixels=_DET_GRAPH_PIXELS)
        self.rec_graphs = SmallShapeGraphs(super()._recognise, pixels=2**22)

    def _detect(self, x: torch.Tensor) -> torch.Tensor:
        return self.det_graphs(x)

    def _recognise(self, x: torch.Tensor) -> torch.Tensor:
        return self.rec_graphs(x)

    def _page_recogniser(self, page: torch.Tensor, /) -> Callable[[torch.Tensor], torch.Tensor]:
        if page.shape[0] * page.shape[-2] * page.shape[-1] <= _DET_GRAPH_PIXELS:
            return self._recognise
        self.rec_graphs.release()  # retire recognition graphs before the large detector allocates its activations
        return super()._recognise

    def release_graphs(self) -> None:
        """Release captured activation buffers."""
        self.det_graphs.release()
        self.rec_graphs.release()


class _MlxPortable(Portable):
    """Apple MLX: both networks run by `mlx_net.Program` (the exported operators written in MLX, NHWC)."""

    compiled_methods = ()
    module = Runner.module  # the MLX networks are not exportable

    def __init__(self, ctx: Context) -> None:
        """Parse both programs once and build their MLX operators; no PyTorch network is kept."""
        Runner.__init__(self, ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        det_program, det_params, rec_program, rec_params, rec_config = ctx.weights()
        self.chars = ["", *dictionary(rec_config), " "]
        self.dtype = ctx.torch_dtype
        self.det = mlx_net.Program(_net(det_program, det_params), ctx.dtype)
        self.rec = mlx_net.Program(_net(rec_program, rec_params), ctx.dtype)
        request_cache(self, 128)

    def _detect(self, x: torch.Tensor) -> torch.Tensor:
        from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415 - imports mlx

        return to_torch(self.det(to_mx(x.float())))[0, 0]

    def _recognise(self, x: torch.Tensor) -> torch.Tensor:
        from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415 - imports mlx

        return to_torch(self.rec(to_mx(x.float())))


RUNNERS = {"portable": Portable, "kernels": Kernels, "portable_mlx": _MlxPortable}
# no graph-port runners: `torch.export` cannot trace `net.Program` (its shapes are data-dependent), so there is no graph port
