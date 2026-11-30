"""Burst merge: several noisy photos (or video frames) of one moment -> one clean photo.

Steps: every frame is warped onto the reference (optical flow reference -> frame at a reduced size, with a
forward-backward check; or one homography from matches for a static scene), then each warped pixel is weighted by
how well it agrees with the reference (the difference of 5x5 means against the burst's own noise level: moving
parts, occlusions and flow errors get weight 0 and keep the reference's pixel) and the weighted mean is taken.
Similar in spirit to the robust merges of Hasinoff et al. 2016 (HDR+), on processed RGB frames; plain PyTorch, the
code is our own.
"""

from __future__ import annotations

import statistics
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

    from fastforks._core.image import ImageLike
    from fastforks.flow._api import FlowModel
    from fastforks.matching._api import MatchingModel
else:
    torch = lazy("torch")
__all__ = ["MergedBurst", "merge_burst"]

_RADIUS = 2  # the 5x5 mean the frames are compared on
_CHI2_MEDIAN = 0.79  # median / mean of a chi-square with 3 degrees of freedom over 3 (the channel mean of d^2)
_TOLERANCE = 1.5  # differences up to this times the noise level count fully ...
_FALLOFF = 3.0  # ... above, the weight falls as exp(-(z - tolerance) / falloff)
_FLOOR = (0.5 / 255) ** 2  # the least noise variance of the 5x5 means (8-bit rounding)


@dataclass(frozen=True)
class MergedBurst:
    """A burst merged into one photo.

    Attributes:
        image: `[3, H, W]` float32 in `[0, 1]`, in the reference frame's pixels.
        merged: `[H, W]` float32: how many frames each pixel averages (1 = only the reference: a moving part,
            an occlusion, or no frame agreed); the noise falls by about its square root.
        share: `[N]` float32: the mean weight of each frame (the reference: 1); low for frames that moved a lot or
            could not be aligned.
        reference: Index of the reference frame.
        align: The alignment used.
        seconds: Seconds per stage.
    """

    image: torch.Tensor
    merged: torch.Tensor
    share: torch.Tensor
    reference: int
    align: str
    seconds: dict[str, float]

    __repr__ = short_repr


def merge_burst(  # noqa: PLR0913 - the frames and the options
    images: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
    *,
    align: Literal["flow", "homography", "none"] = "flow",
    reference: int | None = None,
    flow: str | FlowModel = "neuflow-v2",
    matcher: str | MatchingModel = "aliked-lightglue",
    max_size: int | None = 960,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> MergedBurst:
    """Merge a burst of noisy photos (or frames of a video) into one clean photo; moving parts stay sharp.

    ```python
    out = restoration.merge_burst("burst/")  # a folder, a list of frames or a [N, ...] batch of one size
    out.image  # [3, H, W] in [0, 1], the reference frame with less noise
    out.merged  # [H, W]: frames averaged per pixel (1 where only the reference was used)
    ```

    Args:
        images: The frames (paths, PIL, numpy HWC or torch CHW; one size), a `[N, ...]` batch or a folder (at least
            2). Taken within a short time: more frames remove more noise, about `1 / sqrt(N)`.
        align: `"flow"` (optical flow: hand-held, moving people and things), `"homography"` (one transform from
            matches: a static scene far away or flat; robust in strong noise) or `"none"` (a tripod; no model is
            loaded).
        reference: Index of the frame the result shows (moving parts as in it); None: the middle frame.
        flow: Optical flow model id or a loaded `FlowModel` (`align="flow"`).
        matcher: Matching model id or a loaded `MatchingModel` (`align="homography"`).
        max_size: Longest side the flow or the matches are computed at (None: full size; smaller is faster and
            less disturbed by noise); the merge keeps the full size.
        mode: Backend of a model loaded from an id.
        device: Device of the merge and of a model loaded from an id (default: CUDA when there is one).

    Returns:
        The `MergedBurst`. The noise level is measured from the frames themselves; pixels whose frames disagree
        more than it keep the reference (no ghosts, but no denoising there either).

    Raises:
        InputError: Fewer than two frames, frames of different sizes, an unknown `align`, or no frame aligning
            (`"homography"`).
    """
    if align not in ("flow", "homography", "none"):
        msg = f"align must be 'flow', 'homography' or 'none', got {align!r}"
        raise InputError(msg)
    t0 = time.perf_counter()
    stack = st.load_stack(images, st.device_of(device, flow if align == "flow" else matcher), "frames")
    n = stack.shape[0]
    ref = st.reference_index(reference, n, (n - 1) // 2)
    t1 = time.perf_counter()
    if align == "flow":
        from fastforks import flow as task  # noqa: PLC0415 - the task module is heavy

        model = task.load(flow, mode=mode, device=stack.device) if isinstance(flow, str) else flow
        al = st.align_flow(stack, ref, model, max_size)
    else:
        al = st.align_stack(stack, ref, align, matcher, mode=mode, max_size=max_size, allowed=("homography", "none"))
    al.seconds["load"] = t1 - t0
    t2 = time.perf_counter()
    weight = _weights(al.frames, al.valid & al.used.to(stack.device)[:, None, None], ref)
    total = weight.sum(0)
    image = (weight[:, None] * al.frames).sum(0) / total.clamp_min(1e-12)[None]
    st.sync(stack.device)
    al.seconds["merge"] = time.perf_counter() - t2
    share = weight.flatten(1).mean(1).float()
    return MergedBurst(image.clamp(0, 1), total.float(), share.cpu(), ref, align, al.seconds)


def _weights(frames: torch.Tensor, keep: torch.Tensor, ref: int) -> torch.Tensor:
    """`[N, H, W]` robust weight of every aligned frame's pixel (the reference: 1).

    `z = mean_c box(frame - reference)^2 / s^2` with `s^2` the noise variance of the 5x5 means, measured as the
    median over the frames of the median of `z`'s numerator (most pixels of an aligned frame differ only by noise;
    this also covers noise that is not white: JPEG, demosaicking).
    """
    diff = st.box(frames - frames[ref : ref + 1], _RADIUS).square().mean(1)
    n = frames.shape[0]
    medians = []
    for i in range(n):
        if i != ref and bool(keep[i].any()):
            d = diff[i][keep[i]]
            medians.append(float(d[:: max(1, d.numel() // 1_000_000)].median()))
    noise = max(statistics.median(medians) / _CHI2_MEDIAN if medians else _FLOOR, _FLOOR)
    z = diff / noise
    weight = torch.exp(-(z - _TOLERANCE).clamp_min(0) / _FALLOFF) * keep
    weight[ref] = 1
    return weight
