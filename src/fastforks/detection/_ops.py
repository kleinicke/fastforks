"""torchvision's detection operators (NMS, ROIAlign), from the optional `torchvision` extra.

Upstream detectors (detectron2) call these exact operators, so a family uses them rather than a re-implementation;
their results (box order after NMS, pooled features) are then those of upstream on every device.
"""

from __future__ import annotations

import functools
import sys
import threading
from importlib.machinery import SourceFileLoader
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core.errors import MissingDependencyError, install_hint
from fastforks._core.lazy import import_torchvision

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_NMS_WHEELS = frozenset(("0.29.1+cu130", "0.29.2+cu132"))  # tested wheels using torchvision/_C_stable.so
_NMS_LOCK = threading.Lock()


@functools.cache
def ops() -> ModuleType:
    """`torchvision.ops`.

    Raises:
        MissingDependencyError: torchvision is not installed.
    """
    try:
        return import_torchvision("torchvision.ops")  # optional dependency (extra `torchvision`)
    except ImportError as e:
        msg = (
            f"detection models need torchvision's NMS / ROIAlign operators;"
            f" torchvision is not installed or cannot be imported ({e}): {install_hint('torchvision')}"
        )
        raise MissingDependencyError(msg) from e


@functools.cache
def _native_cuda_nms() -> Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None:
    """Resolve the tested wheel's operator directly, or let torchvision handle any other installation."""
    cuda = torch.version.cuda
    if "torchvision" in sys.modules or cuda is None:
        return None
    try:
        wheel = distribution("torchvision")
        spec = find_spec("torchvision")
        if (
            wheel.version not in _NMS_WHEELS
            or spec is None
            or spec.origin is None
            or not isinstance(spec.loader, SourceFileLoader)
            or Path(spec.origin).resolve() != Path(str(wheel.locate_file("torchvision/__init__.py"))).resolve()
        ):
            return None
        path = str(Path(spec.origin).with_name("_C_stable.so").resolve(strict=True))
        if hasattr(torch.ops.torchvision, "nms") and path not in torch.ops.loaded_libraries:
            return None  # a different registration may already own this namespace
        if path not in torch.ops.loaded_libraries:
            torch.ops.load_library(path)
        version = torch.ops.torchvision._cuda_version()  # noqa: SLF001 - torchvision's own CUDA version query
        if (
            version < 12000  # noqa: PLR2004 - torchvision's encoded CUDA version starts at 12.0
            or version // 1000 != int(cuda.split(".", maxsplit=1)[0])
            or not torch._C._dispatch_has_kernel_for_dispatch_key("torchvision::nms", "CUDA")  # noqa: SLF001
        ):
            return None
        nms = torch.ops.torchvision.nms.default
    except (PackageNotFoundError, AttributeError, ImportError, OSError, RuntimeError, ValueError):
        return None
    else:
        return nms


def cuda_nms(boxes: torch.Tensor, scores: torch.Tensor, threshold: float) -> torch.Tensor:
    """Single-class NMS, deferring torchvision's Python import on the supported CUDA wheels."""
    if (
        sys.platform == "linux"
        and boxes.is_cuda
        and boxes.device == scores.device
        and boxes.dtype == scores.dtype == torch.float32
        and "torchvision" not in sys.modules
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not torch.jit.is_scripting()
    ):
        with _NMS_LOCK:
            direct = _native_cuda_nms()
        if direct is not None:
            return direct(boxes, scores, threshold)
    return ops().nms(boxes, scores, threshold)


SPLIT = 10000  # fixed: mmcv `batched_nms` `split_thr`: from this many boxes on, NMS runs in several calls


def classwise_nms(boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor, iou: float) -> torch.Tensor:
    """Indices that class-wise NMS keeps, best score first (mmcv `batched_nms`: boxes shifted by their class).

    Below `SPLIT` boxes one NMS call; from there on one call per run of whole classes with at most `SPLIT` boxes (a
    larger class alone): the same boxes survive, and the operator's memory and time, which grow with the square of
    the box count, stay bounded. Measured on COCO at the reference's score threshold 0.001 (about 90 000 candidates
    an image, RTX 5060 Ti): the whole call 95 ms and 5 to 7 GB reserved with one NMS call, 20 ms and under 1.2 GB so.
    """
    shifted = boxes + (labels.to(boxes) * (boxes.max() + 1))[:, None]
    if boxes.shape[0] < SPLIT:
        return cuda_nms(shifted, scores, iou)
    counts = torch.bincount(labels).tolist()
    keep, lo, n = [], 0, 0
    for c in range(len(counts) + 1):
        k = counts[c] if c < len(counts) else SPLIT + 1  # past the last class: flush
        if n and n + k > SPLIT:
            m = ((labels >= lo) & (labels < c)).nonzero()[:, 0]
            keep.append(m[cuda_nms(shifted[m], scores[m], iou)])
            lo, n = c, 0
        n += k
    kept = torch.cat(keep).sort().values
    return kept[scores[kept].argsort(descending=True, stable=True)]


def batched_nms(boxes: torch.Tensor, scores: torch.Tensor, labels: torch.Tensor, iou: float) -> torch.Tensor:
    """`batched_nms` of torchvision; on CUDA without importing torchvision, which takes 0.8 s."""
    if boxes.is_cuda and boxes.numel():
        return classwise_nms(boxes, scores, labels, iou)
    return ops().batched_nms(boxes, scores, labels, iou)
