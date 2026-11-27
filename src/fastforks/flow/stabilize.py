"""Video stabilisation: a shaky video -> a steady one, by smoothing the camera path and warping every frame.

Steps: optical flow between consecutive frames (`neuflow-v2`) on a grid of points -> similarity (or affine,
homography) RANSAC per frame pair -> the camera path (frame t -> frame 0) -> Gaussian smoothing over time -> each
frame warped from its path to the smooth one -> one fixed zoom that hides the borders, within a crop budget (where
the smooth path would need more, it is pulled towards the shaky one, smoothly over time). The code is plain PyTorch
on the flow model's device; rolling-shutter wobble and moving objects that fill most of the frame are not handled.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as tf

from fastforks._core.errors import InputError
from fastforks._core.outputs import short_repr
from fastforks.matching.homography import estimate_homography
from fastforks.tracking.filters import smooth_path

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from fastforks._core.image import ImageLike
    from fastforks.depth._api import Clip
    from fastforks.flow._api import FlowModel

__all__ = ["StabilizedVideo", "stabilize"]

Motion = Literal["similarity", "affine", "homography"]

_POINTS = 1500  # flow samples per frame pair
_MARGIN = 0.04  # of the frame size: no samples this close to the border (flow is unreliable there)
_THRESHOLD = 1.0  # RANSAC inlier threshold, pixels of the working size
_MIN_SHARE = 0.2  # a frame pair's motion needs this share of agreeing flow samples, else: still
_BATCH = 8  # frame pairs per flow call, frames per warp
_BISECT = 30
_EDGE = 1e-3  # pixels a sample may lie outside the frame and still count as covered


@dataclass(frozen=True)
class StabilizedVideo:
    """A stabilised video and the camera paths it was made from (on the CPU: it grows with the video length).

    Transforms are `3 x 3` matrices on pixel coordinates `(x, y, 1)` of the input size (pixel centres at integers).

    Attributes:
        frames: `[T, 3, H, W]` uint8 RGB at the input size (`frames.float() / 255` for float images).
        mask: `[T, H, W]` bool: pixels a frame covers; False (black) where the warp shows the frame's border, which
            only happens with `max_crop=None` or where the budget did not suffice.
        warps: `[T, 3, 3]` float64, output pixel -> input pixel of the same frame (`x_in ~ warps[t] x_out`).
        path: `[T, 3, 3]` float64, the estimated camera path: frame `t` pixel -> frame 0 pixel.
        smoothed: `[T, 3, 3]` float64, the steady path the frames were warped to (before the zoom).
        zoom: The zoom applied to every frame (1: none; `1 / (1 - max_crop)` at most).
        inliers: `[T - 1]` float32, the share of flow samples that agree with the motion from frame `t` to `t + 1`
            (0 where fewer than 20 % did and the camera was taken as still).
    """

    frames: torch.Tensor
    mask: torch.Tensor
    warps: torch.Tensor
    path: torch.Tensor
    smoothed: torch.Tensor
    zoom: float
    inliers: torch.Tensor

    __repr__ = short_repr


def stabilize(  # noqa: PLR0913 - the video and the options
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
    *,
    smoothing: float = 15.0,
    max_crop: float | None = 0.1,
    motion: Motion = "similarity",
    flow: str | FlowModel = "neuflow-v2",
    max_size: int | None = 960,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> StabilizedVideo:
    """Stabilise a shaky video: the camera path is smoothed over time and every frame warped onto the smooth path.

    ```python
    out = flow.stabilize("clip/frames")  # a folder, a list of frames or a [T, H, W, 3] / [T, 3, H, W] batch
    out.frames  # [T, 3, H, W] uint8, zoomed by out.zoom (at most 1 / (1 - max_crop)) so no border shows
    out.path, out.smoothed  # the shaky and the steady camera path, [T, 3, 3] pixel transforms to frame 0
    ```

    Args:
        frames: The frames in time order (paths, PIL, numpy HWC, torch CHW; one size), a `[T, H, W, 3]` /
            `[T, 3, H, W]` batch or a folder of images (sorted by name).
        smoothing: Standard deviation of the Gaussian path smoothing in frames (> 0): larger is steadier and needs a
            larger crop; 15 is half a second at 30 frames per second.
        max_crop: Largest share of the width and height that may be cut away (0 to 0.5) to hide the borders the
            warps expose; where the smooth path needs more, it is pulled towards the shaky one. None: no zoom, the
            full smooth path, black borders (see `mask`).
        motion: Frame-to-frame camera motion: `"similarity"` (shift, rotation, zoom; robust), `"affine"` or
            `"homography"` (also perspective; for a camera turning in front of a far or flat scene).
        flow: Optical flow model id or a loaded `FlowModel`.
        max_size: Longest side the frames are scaled down to for the flow (None: full size); the output keeps the
            input size.
        mode: Backend of a flow model loaded from an id.
        device: Device of a flow model loaded from an id (default: the best available); the frames are warped there.

    Returns:
        The `StabilizedVideo`.

    Raises:
        InputError: Fewer than two frames, frames of different sizes, `smoothing <= 0`, `max_crop` outside
            `[0, 0.5)` or an unknown `motion`.
    """
    from fastforks import flow as task  # noqa: PLC0415 - the task module imports this one
    from fastforks.depth._api import Clip  # noqa: PLC0415 - the frame loader of `DepthModel.video`

    if not (smoothing > 0 and math.isfinite(smoothing)):
        msg = f"smoothing must be a positive number of frames, got {smoothing}"
        raise InputError(msg)
    if max_crop is not None and not 0 <= max_crop < 0.5:  # noqa: PLR2004
        msg = f"max_crop must be in [0, 0.5) or None, got {max_crop}"
        raise InputError(msg)
    if motion not in ("similarity", "affine", "homography"):
        msg = f"motion must be 'similarity', 'affine' or 'homography', got {motion!r}"
        raise InputError(msg)
    model = task.load(flow, mode=mode, device=device) if isinstance(flow, str) else flow
    clip = Clip(_frames(frames), model.device)
    if clip.shape[0] < 2:  # noqa: PLR2004
        msg = f"a video needs at least 2 frames, got {clip.shape[0]}"
        raise InputError(msg)
    h, w = clip.shape[-2:]
    centre = _shift((w - 1) / 2, (h - 1) / 2)  # centred pixels: rotations and zooms about the frame centre
    steps, inliers = _motions(model, clip, max_size, motion, centre)
    bad = (inliers == 0).nonzero().flatten().tolist()
    if bad:
        warnings.warn(
            f"no camera motion found from frames {bad} to the next; taken as still", UserWarning, stacklevel=2
        )
    path = _accumulate(steps)
    smoothed = _smooth(path, smoothing)
    warp = torch.linalg.solve(path, smoothed)  # centred output pixel -> centred input pixel of the same frame
    half = ((w - 1) / 2, (h - 1) / 2)
    zoom = 1.0
    if max_crop is not None:
        warp = _within_budget(warp, half, 1 / (1 - max_crop), smoothing)
        zoom = min(float(_zoom_needed(warp, half, 1 / (1 - max_crop)).max()), 1 / (1 - max_crop))
    smoothed = _normalise(path @ warp)
    warp = warp @ torch.diag(torch.tensor([1 / zoom, 1 / zoom, 1.0], dtype=torch.float64))
    pixels = centre.inverse() @ torch.stack((warp, path, smoothed)) @ centre
    out, mask = _render(clip, pixels[0])
    return StabilizedVideo(out, mask, _normalise(pixels[0]), pixels[1], pixels[2], zoom, inliers.float())


def _frames(
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
) -> Sequence[ImageLike] | np.ndarray | torch.Tensor:
    if isinstance(frames, (str, Path)) and Path(frames).is_dir():
        from fastforks.matching.sfm import IMAGE_SUFFIXES  # noqa: PLC0415 - heavy module, only for folders

        root = Path(frames)
        return sorted(str(p) for p in root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
    if isinstance(frames, (str, Path, bytes)) or not hasattr(frames, "__len__") or len(frames) == 0:
        msg = f"frames must be a list of frames, a [T, ...] batch or a folder of images, got {frames!r:.80}"
        raise InputError(msg)
    return frames


def _shift(x: float, y: float) -> torch.Tensor:
    """The transform from pixels to pixels relative to `(x, y)`."""
    return torch.tensor([[1, 0, -x], [0, 1, -y], [0, 0, 1]], dtype=torch.float64)


def _normalise(m: torch.Tensor) -> torch.Tensor:
    return m / m[..., 2:, 2:]


def _motions(
    model: FlowModel, clip: Clip, max_size: int | None, motion: Motion, centre: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The camera motion between consecutive frames, from the flow on a grid of points.

    Returns per pair `t, t + 1` the transform from frame `t + 1` to frame `t` (centred pixels, float64 CPU) and the
    share of flow samples agreeing with it (0 and the identity below `_MIN_SHARE`).
    """
    t, _, h, w = clip.shape
    s = 1.0 if max_size is None else min(1.0, max_size / max(h, w))
    size = (max(1, round(h * s)), max(1, round(w * s)))
    step = max(1.0, math.sqrt(size[0] * size[1] / _POINTS))
    ys = torch.arange(size[0] * _MARGIN, size[0] * (1 - _MARGIN), step).round().long()
    xs = torch.arange(size[1] * _MARGIN, size[1] * (1 - _MARGIN), step).round().long()
    yi, xi = (g.flatten().to(model.device) for g in torch.meshgrid(ys, xs, indexing="ij"))
    here = torch.stack((xi, yi), -1).float()  # [N, 2] working pixels in frame t
    there = []
    for start in range(0, t - 1, _BATCH):
        x = clip[list(range(start, min(start + _BATCH, t - 1) + 1))]
        if x.shape[-2:] != size:
            x = tf.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)
        f = model(x[:-1], x[1:]).flow
        f = f[None] if f.dim() == 3 else f  # noqa: PLR2004 - one pair gives [2, h, w]
        there.append(here + f[:, :, yi, xi].mT)
    p2 = torch.cat(there)  # [T - 1, N, 2] the same points in frame t + 1
    p1 = here.expand_as(p2)
    valid = torch.isfinite(p2).all(-1) & (p2 >= 0).all(-1) & (p2[..., 0] <= size[1] - 1) & (p2[..., 1] <= size[0] - 1)
    scale = torch.tensor([size[1] / w, size[0] / h], device=p2.device)
    full = centre.float().to(p2.device)[:2, 2]  # working pixel -> centred input pixel (pixel centres)
    h21 = estimate_homography(
        (p2 + 0.5) / scale - 0.5 + full,
        (p1 + 0.5) / scale - 0.5 + full,
        model=motion,
        threshold=_THRESHOLD / s,
        mask=valid,
    )
    share = (h21.inliers.sum(-1) / valid.sum(-1).clamp(min=1)).cpu()
    ok = h21.ok.cpu() & (share >= _MIN_SHARE)
    steps = h21.H.double().cpu().where(ok[:, None, None], torch.eye(3, dtype=torch.float64))
    return steps, share.where(ok, 0)


def _smooth(path: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian smoothing of the path's matrix entries, mirrored through the end frames (odd reflection).

    The reflection keeps a steady pan straight up to the first and last frame (renormalised weights would pull
    the ends towards the middle and need a larger crop there); the end frames themselves keep their position.
    """
    t = len(path)
    r = min(math.ceil(3 * sigma), t - 1)
    x = path.reshape(t, 9)
    ext = torch.cat((2 * x[:1] - x[1 : r + 1].flip(0), x, 2 * x[-1:] - x[t - 1 - r : t - 1].flip(0)))
    return _normalise(smooth_path(ext, sigma)[r : r + t].reshape(t, 3, 3))


def _accumulate(steps: torch.Tensor) -> torch.Tensor:
    """`[T, 3, 3]` frame t -> frame 0 from the `[T - 1]` transforms frame t + 1 -> frame t."""
    path = [torch.eye(3, dtype=torch.float64)]
    for m in steps:
        path.append(_normalise(path[-1] @ m))
    return torch.stack(path)


def _fits(warp: torch.Tensor, half: tuple[float, float], zoom: torch.Tensor) -> torch.Tensor:
    """`[T]` bool: the output frame zoomed by `zoom` maps inside the input frame (centred pixels)."""
    hw, hh = half
    corners = torch.tensor([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=torch.float64)
    c = torch.cat((corners[None] / zoom[:, None, None], torch.ones(len(zoom), 4, 1, dtype=torch.float64)), -1)
    q = c @ warp.mT
    xy = q[..., :2] / q[..., 2:]
    return ((q[..., 2] > 0) & (xy[..., 0].abs() <= hw + 1e-6) & (xy[..., 1].abs() <= hh + 1e-6)).all(-1)


def _zoom_needed(warp: torch.Tensor, half: tuple[float, float], most: float) -> torch.Tensor:
    """`[T]` the smallest zoom in `[1, most]` that hides the frame border; inf where `most` does not suffice."""
    ones = torch.ones(len(warp), dtype=torch.float64)
    lo, hi = ones.clone(), ones * most
    for _ in range(_BISECT):
        mid = (lo + hi) / 2
        ok = _fits(warp, half, mid)
        lo, hi = lo.where(ok, mid), mid.where(ok, hi)
    hi = ones.where(_fits(warp, half, ones), hi)
    return hi.where(_fits(warp, half, ones * most), math.inf)


def _within_budget(warp: torch.Tensor, half: tuple[float, float], most: float, sigma: float) -> torch.Tensor:
    """Warps pulled towards the identity (the shaky path) where the zoom `most` does not hide the border.

    Per frame the largest share `l` of the correction that fits, then the minimum over 3 sigma and a Gaussian of
    `sigma`, so the pull changes smoothly and stays below every frame's own limit: `I + l (warp - I)`.
    """
    eye = torch.eye(3, dtype=torch.float64)
    t = len(warp)
    limit = torch.full((t,), most, dtype=torch.float64)
    full = _fits(warp, half, limit)
    if full.all():
        return warp
    lo, hi = torch.zeros(t, dtype=torch.float64), torch.ones(t, dtype=torch.float64)
    for _ in range(_BISECT):
        mid = (lo + hi) / 2
        ok = _fits(eye + mid[:, None, None] * (warp - eye), half, limit)
        lo, hi = mid.where(ok, lo), hi.where(ok, mid)
    share = lo.where(~full, 1.0)
    r = min(math.ceil(3 * sigma), t - 1)
    share = -tf.max_pool1d(-share[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
    share = smooth_path(share, sigma)
    return eye + share[:, None, None] * (warp - eye)


def _render(clip: Clip, warps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Every frame resampled through its warp (output pixel -> input pixel).

    Returns uint8 `[T, 3, H, W]` and the coverage `[T, H, W]`, on the CPU.
    """
    t, _, h, w = clip.shape
    dev = clip.device
    ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    base = torch.stack((xs, ys, torch.ones_like(xs)), -1).reshape(-1, 3).float()
    to_grid = torch.tensor([2 / max(w - 1, 1), 2 / max(h - 1, 1)], device=dev)
    frames = torch.empty((t, 3, h, w), dtype=torch.uint8)
    mask = torch.empty((t, h, w), dtype=torch.bool)
    for start in range(0, t, _BATCH):
        end = min(start + _BATCH, t)
        q = base @ warps[start:end].float().to(dev).mT
        xy = q[..., :2] / q[..., 2:]
        inside = (
            (q[..., 2] > 0) & (xy >= -_EDGE).all(-1) & (xy[..., 0] <= w - 1 + _EDGE) & (xy[..., 1] <= h - 1 + _EDGE)
        )
        grid = (xy * to_grid - 1).view(end - start, h, w, 2)
        img = tf.grid_sample(clip[list(range(start, end))], grid, mode="bilinear", align_corners=True)
        img = img * inside.view(-1, 1, h, w)
        frames[start:end] = (img * 255).round().clamp(0, 255).to(torch.uint8).cpu()
        mask[start:end] = inside.view(-1, h, w).cpu()
    return frames, mask
