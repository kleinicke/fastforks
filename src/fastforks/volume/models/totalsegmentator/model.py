"""TotalSegmentator runners: TotalSegmentator 2.18.0 (v2 weights) and 3.1.0 (v3 weights) inference on the GPU.

The pipeline of `totalsegmentator.nnunet.nnUNet_predict_image` for the open tasks: the RAS-canonical image (the caller's
`[D, H, W]` from `fastforks.volume.read_nifti`) resampled to the task spacing as `change_spacing` does it (scipy
`zoom`, order 1, corner-aligned, truncated to int32), nnU-Net v2 (`fastforks.volume._nnunet_runner`, fold 0, step 0.8,
no mirroring) per part, the parts merged into one label map (later parts win), and an order-0 corner-aligned zoom back
to the input grid. Not reproduced: the split of > 512 x 512 x 900 voxel volumes into three z chunks (it bounds
upstream's CPU memory for the full logits, which are never held here), and the optional crops / statistics / extra
outputs.

The v3 models (`input_resampling = "cubic"`) follow TotalSegmentator 3.1.0 instead: nnU-Net's preprocessing on the
input grid (crop to nonzero, CT normalisation), then a cubic spline zoom to the plans spacing on all three axes
(`totalsegmentator.predictor.resample_cubic`: grid mode, not clipped), and the logits mapped back with plain trilinear
interpolation before the argmax (`nnUNetPredictorStreaming(force_trilinear=True)`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.errors import CardError
from fastforks._core.runner import host
from fastforks.volume import _nnunet_runner as nn_runner
from fastforks.volume._mlx import port as mlx_port
from fastforks.volume._nnunet_runner import weight_names

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fastforks.volume._nnunet import Plan, Predictor
    from fastforks.volume._runner import Context

__all__ = ["RUNNERS", "Params", "weight_names", "zoom_linear", "zoom_nearest"]


@dataclass(frozen=True)
class Params(nn_runner.Params):
    """`fastforks.volume._nnunet_runner.Params` + TotalSegmentator's resampling and class list.

    Attributes:
        spacing: TotalSegmentator 2's resampling to this isotropic spacing (mm) first, or 0: none.
        classes: Label file (one name per line, line k = label k) of the merged map, or `None`: the single part's.
        cuda_windows: Window batch for single-network CUDA inference in kernels mode.
        input_resampling: TotalSegmentator 3's `input_resampling`: `"cubic"` resamples the normalised image to each
            part's plans spacing and its logits back (module docstring); `"plans"`: the plans' own resampling.
    """

    spacing: float = 0.0
    classes: str | None = None
    cuda_windows: int = 2
    input_resampling: str = "plans"

    def __post_init__(self) -> None:
        """Reject an unknown input resampling, or one combined with TotalSegmentator 2's spacing change.

        Raises:
            CardError: Either.
        """
        if self.input_resampling not in {"plans", "cubic"} or (self.input_resampling == "cubic" and self.spacing):
            msg = f"input_resampling {self.input_resampling!r} (spacing {self.spacing}): 'plans', or 'cubic' alone"
            raise CardError(msg)


# TotalSegmentator 3.1.0: `CubicInput.resampling_fn_data` and `force_trilinear=True` (no separate z) for the logits.
CUBIC = (("resample_cubic", {}), ("resample_torch_fornnunet", {"is_seg": False, "force_separate_z": False}))


def zoom_linear(x: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """`scipy.ndimage.zoom(x, order=1)` to `shape` (corner-aligned) in float64, truncated to integers like `int32`."""
    src = x.cpu() if x.device.type == "mps" else x  # MPS has no float64
    y = F.interpolate(src[None, None].double(), size=tuple(shape), mode="trilinear", align_corners=True)[0, 0]
    return y.trunc_().float().to(x.device)


def zoom_nearest(x: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
    """`scipy.ndimage.zoom(x, order=0)` to `shape`: index `floor(o * (n - 1) / (m - 1) + 0.5)` per axis."""
    source = x.shape
    # Independent axis selections commute. Shrink first and apply the largest expansion last.
    axes = sorted(enumerate(shape), key=lambda item: item[1] / source[item[0]])
    for axis, m in axes:
        n = source[axis]
        if n == m:
            continue
        scale = (n - 1) / (m - 1) if m > 1 else 0.0
        idx = torch.floor(torch.arange(m, dtype=torch.float64) * scale + 0.5).long().clamp_(0, n - 1)
        x = x.index_select(axis, idx.to(x.device))
    return x


class Portable(nn_runner.Portable):
    """`fastforks.volume._nnunet_runner.Portable` with TotalSegmentator's spacing change and class list."""

    Params = Params

    def _names(self, labels: Sequence[Mapping[int, str]]) -> dict[int, str]:
        p: Params = self.ctx.params
        if p.classes is None:
            return super()._names(labels)
        lines = (Path(__file__).parent / p.classes).read_text(encoding="utf-8").splitlines()
        return {k: n for k, n in enumerate(lines, start=1) if n}

    def _predictor(self, plan: Plan, nets: list[torch.nn.Module], mirror: tuple[int, ...]) -> Predictor:
        if self.ctx.params.input_resampling == "cubic":
            plan = replace(plan, resample_data=CUBIC[0], resample_logits=CUBIC[1])
        return super()._predictor(plan, nets, mirror)

    @host
    def __call__(self, volume: torch.Tensor, spacing: Sequence[float]) -> dict[str, torch.Tensor]:
        """Labels of one volume on its grid."""
        p: Params = self.ctx.params
        shape = tuple(volume.shape[1:])
        x, sp = volume, tuple(spacing)
        if p.spacing:
            sp32 = np.asarray(spacing, dtype=np.float32)
            if not np.array_equal(sp32, np.full(3, p.spacing)):
                zoom = sp32.astype(np.float64) / p.spacing
                new = tuple(round(n * float(z)) for n, z in zip(shape, zoom, strict=True))
                x = torch.stack([zoom_linear(c, new) for c in volume])
                sp = (p.spacing,) * 3
        out = self.segment(x, sp)
        if tuple(out.shape) != shape:
            out = zoom_nearest(out, shape)
        return {"labels": out}


class Kernels(Portable, nn_runner.Kernels):
    """`fastforks.volume._nnunet_runner.Kernels` with TotalSegmentator's spacing change and class list."""

    def __init__(self, ctx: Context) -> None:
        """Limit the workspace alongside the resident networks of the multi-part CT model."""
        super().__init__(ctx)
        windows = 1 if len(self.parts) > 1 else self.ctx.params.cuda_windows
        for part in self.parts:
            part.batch = windows


RUNNERS = {"portable": Portable, "kernels": Kernels, "portable_mlx": mlx_port(Portable)}

# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_port(Portable, hand=False)}
