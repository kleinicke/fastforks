"""PP-OCRv6 runners: the PP-OCRv5 pipeline with the v6 networks (`net.Program` replays the Paddle inference graph).

The pipeline is PaddleOCR 3.7's `PaddleOCR` (PaddleX `OCR`) as for PP-OCRv5, with its pipeline settings (det box
threshold 0.6, unclip ratio 1.5, short side at least 64); only the DB candidate limit comes from the model (3000).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.half import fp16_accumulate
from fastforks.kernels import fvm_conv, ocr_levels
from fastforks.ocr import _crop
from fastforks.ocr._runner import Runner
from fastforks.ocr.models.ppocrv5 import model as v5
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.paddle_params import read

from .net import Program
from .params import Params, dictionary

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fastforks.ocr._runner import Context


_DET_GRAPH_PIXELS = 1 << 20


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
    """`Portable` with the image levels and depthwise 9x9 kernels, 1x1 convs as matmuls and CUDA graphs of the networks.

    In float16 both networks run channels-last with their convolutions on fvm_conv (`Program.fvm_convs`).

    The recogniser's GEMMs accumulate in fp16 (2x the GeForce tensor rate; medium -10 ms at 1080x1920, texts equal).
    """

    module = Runner.module
    _levels = staticmethod(ocr_levels.levels)
    _crop_quads = staticmethod(_crop.crop_quads_kernel)
    _labels = staticmethod(ocr_levels.min_labels)

    def _rec_lines(self, lines: list[torch.Tensor], widths: list[int], width: int) -> torch.Tensor:
        # float16 lines straight in the channels-last recogniser's layout: no cast or layout pass per batch
        half = self.dtype == torch.float16
        return ocr_levels.rec_lines(lines, widths, width, self.dtype, channels_last=half)

    def _det_input(self, bgr: torch.Tensor) -> torch.Tensor:
        # float16 pages straight in the channels-last detector's layout (no layout pass before its stem)
        return v5.det_page(bgr, self.dtype, channels_last=self.det.memory_format == torch.channels_last)

    def __init__(self, ctx: Context) -> None:
        """Route the 1x1 convolutions to cuBLAS and capture graphs per input shape."""
        super().__init__(ctx)
        for net in (self.det, self.rec):
            net.pointwise_as_matmul()  # ty: ignore[call-non-callable]
            net.pointwise_epilogues()  # ty: ignore[call-non-callable]
        self.rec.channels_last()  # ty: ignore[call-non-callable]
        if self.dtype == torch.float16 and ctx.device.type == "cuda":
            fvm_conv.load(ctx.device)
            self.det.channels_last()  # the depthwise 9x9 on fvm_conv too: medium 27.7 -> 19.4 ms at 1088x1920  # ty: ignore[call-non-callable]
            for net in (self.det, self.rec):
                net.fvm_convs()  # ty: ignore[call-non-callable]
                net.se_gates()  # ty: ignore[call-non-callable]
                net.nhwc_concats()  # ty: ignore[call-non-callable]
                net.residual_adds()  # ty: ignore[call-non-callable]
        else:
            self.det.depthwise9_kernel()  # ty: ignore[call-non-callable]
        self._rec_bias = self.rec.logits_head()  # the bias, softmax and greedy step in one pass (`_ctc_best`)  # ty: ignore[call-non-callable]
        self.det_graphs = SmallShapeGraphs(super()._detect, pixels=_DET_GRAPH_PIXELS)
        self.rec_graphs = SmallShapeGraphs(self._recognise_fp16, pixels=2**22)

    def _detect(self, x: torch.Tensor) -> torch.Tensor:
        return self.det_graphs(x)

    def _recognise(self, x: torch.Tensor) -> torch.Tensor:
        return self.rec_graphs(x)

    def _ctc_best(self, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return super()._ctc_best(out) if self._rec_bias is None else ocr_levels.softmax_best(out, self._rec_bias)

    def _page_recogniser(self, page: torch.Tensor, /) -> Callable[[torch.Tensor], torch.Tensor]:
        if page.shape[0] * page.shape[-2] * page.shape[-1] <= _DET_GRAPH_PIXELS:
            return self._recognise
        self.rec_graphs.release()  # retire recognition graphs before the large detector allocates its activations
        return self._recognise_fp16

    def _recognise_fp16(self, x: torch.Tensor) -> torch.Tensor:
        with fp16_accumulate():
            return super()._recognise(x)

    def release_graphs(self) -> None:
        """Release captured activation buffers."""
        self.det_graphs.release()
        self.rec_graphs.release()


RUNNERS = {"portable": Portable, "kernels": Kernels}
# no graph-port runners: `torch.export` cannot trace `net.Program` (data-dependent shapes)
