"""AnyCalib parameters and the network input size (torch-free: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt


@dataclass(frozen=True)
class Params:
    """Card / variant `params`.

    Attributes:
        resolution: Network input pixels (sides rounded to multiples of `edge`).
        edge: Patch size.
        ar_min: Lower clamp of the network input's aspect ratio (H / W).
        ar_max: Upper clamp.
        gn_iters: Gauss-Newton steps.
        cuda_graphs: Option: kernels replays the network and the camera fit from a CUDA graph.
    """

    resolution: int
    edge: int
    ar_min: float
    ar_max: float
    gn_iters: int
    cuda_graphs: bool


def target_size(h: int, w: int, p: Params) -> tuple[int, int]:
    """Upstream `compute_target_size(RESOLUTION, clamp(h / w, *AR_RANGE))`: (height, width)."""
    ar = max(p.ar_min, min(h / w, p.ar_max))
    tw = sqrt(p.resolution / ar)
    th = ar * tw
    return round(th / p.edge) * p.edge, round(tw / p.edge) * p.edge
