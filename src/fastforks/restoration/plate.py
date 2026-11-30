"""Clean plate: several photos of one place with people or cars passing -> the empty background, and the movers.

Steps: every photo is aligned with the reference (matches + homography RANSAC for a hand-held camera; or none for a
tripod, a webcam or a camera trap), then per pixel the median over the photos that cover it is the background; each
photo's foreground is where it differs from that median by more than the photos' own noise (robust threshold,
opening, parts of a least size), and a second median without the foregrounds gives the plate. Pixels no photo shows
empty are marked `uncertain` (fill them with an inpainting model). Plain PyTorch; the code is our own.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.restoration import _stack as st

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np
    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.matching._api import MatchingModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["CleanPlate", "clean_plate"]

_CHUNK = 64 * 2**20  # elements per median chunk (the median sorts N values per pixel)
_MIN_THRESHOLD = 0.04  # the least colour difference that counts as foreground (shadows, light changes below)
_MAD = 4.0  # ... and at least this many robust standard deviations of the differences
_MIN_AREA = 2e-4  # foreground parts smaller than this share of the photo are dropped


@dataclass(frozen=True)
class CleanPlate:
    """The background of a set of photos and their moving foregrounds.

    Attributes:
        image: `[3, H, W]` float32 in `[0, 1]`, the background in the reference photo's pixels.
        masks: `[N, H, W]` bool, each photo's foreground (what is not background) in the reference's pixels.
        boxes: Per photo a `[K, 4]` float32 tensor of foreground boxes `(x0, y0, x1, y1)` in reference pixels.
        coverage: `[H, W]` int32, how many photos show the background at each pixel.
        uncertain: `[H, W]` bool, pixels no photo (or a single one) shows as background: a guess; inpaint them.
        homographies: `[N, 3, 3]` float64 from reference pixels to each photo's pixels; NaN for photos left out.
        inliers: `[N]` int64 matches that fit each photo's homography (the reference: -1, `align="none"`: 0).
        used: `[N]` bool, the photos in the plate.
        reference: Index of the reference photo.
        seconds: Seconds per stage.
    """

    image: torch.Tensor
    masks: torch.Tensor
    boxes: list[torch.Tensor]
    coverage: torch.Tensor
    uncertain: torch.Tensor
    homographies: torch.Tensor
    inliers: torch.Tensor
    used: torch.Tensor
    reference: int
    seconds: dict[str, float]

    __repr__ = short_repr


def clean_plate(  # noqa: PLR0913 - the photos and the options
    images: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
    *,
    align: Literal["homography", "none"] = "homography",
    reference: int | None = None,
    exclude: torch.Tensor | np.ndarray | None = None,
    matcher: str | MatchingModel = "aliked-lightglue",
    max_size: int | None = 1600,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> CleanPlate:
    """The empty background of photos of one place with things passing (tourists, traffic, a camera trap).

    ```python
    out = restoration.clean_plate("square/")  # a folder, a list or a [N, ...] batch of one size
    out.image  # [3, H, W] the place without the people
    out.masks, out.boxes  # [N, H, W] what moved in each photo, its boxes
    out.uncertain  # [H, W]: no photo showed it empty; e.g. inpaint with restoration's LaMa
    ```

    Args:
        images: The photos (paths, PIL, numpy HWC or torch CHW; one size), a `[N, ...]` batch or a folder (at
            least 3 for a median that can outvote a passer-by; each pixel should be empty in more than half).
        align: `"homography"` (hand-held from one standpoint, or a flat scene: matches + RANSAC) or `"none"` (a
            tripod, webcam or camera trap; no model is loaded).
        reference: Index of the photo whose pixels the result is in; None: the middle one.
        exclude: Optional `[N, H, W]` masks (bool, or float > 0.5) of what to leave out of each photo, in its own
            pixels (e.g. people from a segmentation model): for things that stay in most photos.
        matcher: Matching model id or a loaded `MatchingModel` for the alignment.
        max_size: Longest side the photos are matched at (None: full size); the plate keeps the full size.
        mode: Backend of a matcher loaded from an id.
        device: Device of the plate and of a matcher loaded from an id (default: CUDA when there is one).

    Returns:
        The `CleanPlate`. Photos that cannot be aligned are left out with a `UserWarning`.

    Raises:
        InputError: Fewer than two photos, photos of different sizes, `exclude` of the wrong shape, an unknown
            `align` or no photo aligning.
    """
    t0 = time.perf_counter()
    stack = st.load_stack(images, st.device_of(device, matcher))
    n, _, h, w = stack.shape
    ref = st.reference_index(reference, n, (n - 1) // 2)
    skip = _exclude(exclude, n, (h, w), stack.device)
    t1 = time.perf_counter()
    al = st.align_stack(stack, ref, align, matcher, mode=mode, max_size=max_size, allowed=("homography", "none"))
    al.seconds["load"] = t1 - t0
    t2 = time.perf_counter()
    keep = al.valid & al.used.to(stack.device)[:, None, None]
    if skip is not None:
        moved = skip.clone()
        for i in range(n):
            if i != ref and bool(al.used[i]) and align != "none":
                moved[i] = st.warp(skip[i, None].expand(3, -1, -1).float(), al.homographies[i], (h, w))[0][0] > 0.5  # noqa: PLR2004
        keep = keep & ~moved
    first = _median(al.frames, keep)
    fg = _foreground(al.frames, first, keep)
    clean = keep & ~fg
    plate = _median(al.frames, clean)
    coverage = clean.sum(0)
    plate = torch.where(torch.isfinite(plate), plate, first)
    plate = torch.where(torch.isfinite(plate), plate, al.frames[ref])  # covered by no photo at all
    masks = _foreground(al.frames, plate, keep) | (al.valid & ~keep & al.used.to(stack.device)[:, None, None])
    boxes = [_boxes(m) for m in masks]
    st.sync(stack.device)
    al.seconds["plate"] = time.perf_counter() - t2
    return CleanPlate(
        plate.clamp(0, 1),
        masks,
        boxes,
        coverage.int(),
        coverage < 2,  # noqa: PLR2004
        al.homographies,
        al.inliers,
        al.used,
        ref,
        al.seconds,
    )


def _exclude(
    exclude: torch.Tensor | np.ndarray | None, n: int, size: tuple[int, int], dev: torch.device
) -> torch.Tensor | None:
    if exclude is None:
        return None
    m = torch.as_tensor(exclude)
    if m.dim() == 4 and m.shape[1] == 1:  # noqa: PLR2004 - [N, 1, H, W]
        m = m[:, 0]
    if tuple(m.shape) != (n, *size):
        msg = f"exclude must be [N, H, W] = {[n, *size]} masks, one per photo, got {list(m.shape)}"
        raise InputError(msg)
    return (m > 0.5).to(dev) if m.is_floating_point() else m.bool().to(dev)  # noqa: PLR2004


def _median(frames: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Per-pixel median `[3, H, W]` over the kept frames (NaN where none is kept), in row chunks."""
    n, c, h, w = frames.shape
    out = torch.empty(c, h, w, device=frames.device)
    rows = max(1, _CHUNK // max(1, n * c * w))
    for r in range(0, h, rows):
        x = frames[:, :, r : r + rows].masked_fill(~keep[:, None, r : r + rows], float("nan"))
        out[:, r : r + rows] = x.nanmedian(0).values
    return out


def _foreground(frames: torch.Tensor, plate: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """`[N, H, W]` pixels that differ from the plate by more than the noise.

    The 3x3 mean difference over a robust threshold, a 3x3 opening and parts of at least `_MIN_AREA`.
    """
    from fastforks.volume._post import connected_components  # noqa: PLC0415

    bg = torch.where(torch.isfinite(plate), plate, 0)
    diff = st.box((frames - bg[None]).abs().mean(1, keepdim=True), 1)[:, 0]
    diff = torch.where(keep & torch.isfinite(plate[0])[None], diff, 0)
    out = torch.zeros_like(keep)
    least = max(1, round(_MIN_AREA * diff[0].numel()))
    for i in range(frames.shape[0]):
        d = diff[i][keep[i]]
        if d.numel() == 0:
            continue
        d = d[:: max(1, d.numel() // 1_000_000)]
        med = d.median()
        thr = max(_MIN_THRESHOLD, float(med + _MAD * 1.4826 * (d - med).abs().median()))
        m = (diff[i] > thr).float()[None, None]
        m = tf.max_pool2d(-tf.max_pool2d(-m, 3, 1, 1), 3, 1, 1)[0, 0] > 0.5  # noqa: PLR2004 - a 3x3 opening
        if not bool(m.any()):
            continue
        parts = connected_components(m[None].cpu(), 26)[0].to(m.device)
        sizes = torch.bincount(parts.flatten().long())
        big = sizes >= least
        big[0] = False
        m = big[parts.long()]
        out[i] = tf.max_pool2d(m.float()[None, None], 5, 1, 2)[0, 0] > 0  # a margin: soft edges, shadows
    return out & keep


def _boxes(mask: torch.Tensor) -> torch.Tensor:
    """`[K, 4]` boxes of the 8-connected parts of a mask."""
    from fastforks.volume._post import connected_components  # noqa: PLC0415

    if not bool(mask.any()):
        return torch.zeros(0, 4)
    parts = connected_components(mask[None].cpu(), 26)[0].long()
    k = int(parts.max())
    h, w = parts.shape
    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    lab = parts.flatten()
    sel = lab > 0
    lab, xs, ys = lab[sel] - 1, xs.flatten()[sel].float(), ys.flatten()[sel].float()
    lo = torch.full((2, k), float("inf")).scatter_reduce(1, lab.expand(2, -1), torch.stack((xs, ys)), "amin")
    hi = torch.full((2, k), float("-inf")).scatter_reduce(1, lab.expand(2, -1), torch.stack((xs, ys)), "amax")
    boxes = torch.stack((lo[0], lo[1], hi[0] + 1, hi[1] + 1), 1)
    return boxes[torch.isfinite(boxes).all(1)].float()
