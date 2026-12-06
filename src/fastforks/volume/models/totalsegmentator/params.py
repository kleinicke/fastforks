"""TotalSegmentator's load parameters (no torch: the MLX route reads them)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks._core.errors import CardError
from fastforks.volume import _nnunet_params as nn_params

__all__ = ["CUBIC", "Params"]


@dataclass(frozen=True)
class Params(nn_params.Params):
    """`fastforks.volume._nnunet_params.Params` + TotalSegmentator's resampling and class list.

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
