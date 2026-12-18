"""DTU samples and depth metrics shared by the public evaluator and standalone engine benchmarks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

SCANS = (1, 9, 24, 33, 75)
MM_NEAR, MM_FAR = 425.0, 935.0  # DTU depth range
D125, MM2, MM4 = 1.25, 2.0, 4.0


def sample(
    directory: Path, scan: int, *, ref_view: int = 24, sources: int = 7, depth_range: bool = True
) -> tuple[np.ndarray, dict, np.ndarray]:
    """Load the reference view followed by its most co-visible sources in camera order."""
    with np.load(directory / f"scan{scan}" / "cache_640x512.npz") as data:
        ids = [ref_view, *data["pairs"][ref_view][:sources].tolist()]
        kw = {"intrinsics": data["K"][ids], "cam_to_world": data["c2w"][ids]}
        if depth_range:
            kw["depth_range"] = (MM_NEAR, MM_FAR)
        return data["images"][ids], kw, data["depth_gt"][ref_view].copy()


def metrics(pred: np.ndarray, gt: np.ndarray, *, calibrated: bool) -> dict[str, float]:
    """Score only valid pixels, preserving metric scale for models given calibrated cameras."""
    if pred.shape != gt.shape:
        msg = f"Depth shape {pred.shape} differs from DTU ground truth {gt.shape}"
        raise ValueError(msg)
    v = gt > 0
    if not v.any():
        msg = "DTU depth has no valid pixels"
        raise ValueError(msg)
    pr, g = pred[v].astype(np.float64), gt[v].astype(np.float64)
    pr = np.where(np.isfinite(pr) & (pr > 0), pr, 1e-6)
    if not calibrated:
        pr = pr * np.median(g) / np.median(pr)  # per-image median scaling
    err = np.abs(pr - g)
    out = {"absrel": float((err / g).mean()), "d125": float((np.maximum(pr / g, g / pr) < D125).mean() * 100)}
    if calibrated:
        out.update(mae_mm=float(err.mean()), med_mm=float(np.median(err)), le2mm=float((err < MM2).mean() * 100),
                   le4mm=float((err < MM4).mean() * 100))  # fmt: skip
    return out
