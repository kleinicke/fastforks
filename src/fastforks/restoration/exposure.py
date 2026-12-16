"""Exposure brackets -> one photo: exposure fusion (Mertens et al. 2007) or an HDR radiance merge + tone mapping.

Steps: the brackets are sorted by brightness and each is aligned with its neighbour (matches of the
histogram-equalised photos, homography RANSAC; chained to the middle exposure), the exposure ratios are measured
on the pixels well exposed in both (or given), moving parts are found against the reference (ghosts) and left to
it, then either the photos are fused directly (contrast, saturation and well-exposedness weights, Laplacian pyramid
blend) or merged into linear radiance (hat weights times exposure, Debevec and Malik 1997 with a known response)
and tone-mapped (Reinhard et al. 2002, global). Plain PyTorch on the device; the code is our own.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.restoration import _stack as st
from fastforks.shared.percentile import percentiles

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.matching._api import MatchingModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["MergedExposures", "merge_exposures"]

_LOW, _HIGH = 0.03, 0.95  # encoded values below / above count as under- / over-exposed
_RAMP = 0.12  # the hat weight rises from 0 to 1 over this range of encoded values
_RATIO_PIXELS = 500  # well-exposed pixels two neighbouring brackets must share to measure their ratio
_GHOST = math.log(1.5)  # least luminance log-ratio to the reference at which a pixel counts as moved
_KEY = 0.18  # Reinhard's key value
_SIGMA = 0.2  # Mertens' well-exposedness width


@dataclass(frozen=True)
class MergedExposures:
    """Exposure brackets merged into one photo.

    Attributes:
        image: `[3, H, W]` float32 sRGB in `[0, 1]`: the fused photo (`"fusion"`) or the tone-mapped radiance
            (`"hdr"`), in the reference photo's pixels.
        radiance: `[3, H, W]` float32 linear radiance relative to the reference exposure (1 = the reference's
            white); None for `"fusion"`. `save_hdr` writes it as a Radiance `.hdr` file.
        exposures: `[N]` float64 exposure of every photo relative to the reference (2 = one stop brighter); NaN
            for photos left out.
        ghosts: `[N, H, W]` bool, pixels of each photo left out because they differ from the reference (moved).
        homographies: `[N, 3, 3]` float64 from reference pixels to each photo's pixels; NaN for photos left out.
        inliers: `[N]` int64 matches that fit each photo's homography (the reference: -1, `align="none"`: 0).
        used: `[N]` bool, the photos in the merge.
        reference: Index of the reference photo (the middle exposure unless given).
        method: `"fusion"` or `"hdr"`.
        seconds: Seconds per stage.
    """

    image: torch.Tensor
    radiance: torch.Tensor | None
    exposures: torch.Tensor
    ghosts: torch.Tensor
    homographies: torch.Tensor
    inliers: torch.Tensor
    used: torch.Tensor
    reference: int
    method: str
    seconds: dict[str, float]

    __repr__ = short_repr

    def save_hdr(self, path: str | Path) -> Path:
        """Write `radiance` as a Radiance RGBE `.hdr` file (opened by Photoshop, GIMP, Blender, OpenCV, ...).

        Raises:
            InputError: The merge was an exposure fusion (no radiance).
        """
        if self.radiance is None:
            msg = "an exposure fusion has no radiance to save; use method='hdr'"
            raise InputError(msg)
        return write_hdr(path, self.radiance)


def merge_exposures(  # noqa: PLR0913 - the photos and the options
    images: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
    *,
    method: Literal["fusion", "hdr"] = "fusion",
    exposures: Sequence[float] | None = None,
    response: Literal["srgb", "linear"] = "srgb",
    align: Literal["homography", "similarity", "none"] = "homography",
    reference: int | None = None,
    matcher: str | MatchingModel = "aliked-lightglue",
    max_size: int | None = 1600,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> MergedExposures:
    """Merge photos of one scene taken at different exposures (a bracket) into one photo with detail everywhere.

    ```python
    out = restoration.merge_exposures(["dark.jpg", "mid.jpg", "bright.jpg"])  # exposure fusion
    out.image  # [3, H, W] in [0, 1]
    out = restoration.merge_exposures(paths, method="hdr")  # radiance merge + tone mapping
    out.save_hdr("scene.hdr"); out.exposures  # [N] relative exposures, measured from the pixels
    ```

    Args:
        images: The brackets (paths, PIL, numpy HWC or torch CHW; one size, any order), a `[N, ...]` batch or a
            folder (at least 2 photos).
        method: `"fusion"` (Mertens: the well-exposed parts of each photo blended directly; no radiance, no tone
            mapping, natural looking) or `"hdr"` (linear radiance merge, Reinhard tone mapping; also gives
            `radiance` for `save_hdr`).
        exposures: Relative exposure of every photo (exposure time x ISO / f-number squared, e.g. `[0.25, 1, 4]`
            for -2, 0 and +2 stops); None: measured from the pixels (needs overlapping well-exposed areas between
            neighbouring brackets, as brackets of at most 3 stops have).
        response: How the pixel values relate to light: `"srgb"` (camera JPEGs and PNGs; the sRGB curve is undone,
            the camera's own curve is close to it but not equal) or `"linear"` (linear 16-bit TIFFs from a raw
            converter).
        align: `"homography"` (hand-held: matches + RANSAC), `"similarity"` (shift, rotation and zoom only) or
            `"none"` (a tripod; no model is loaded).
        reference: Index of the photo whose pixels and moving parts the result keeps; None: the middle exposure.
        matcher: Matching model id or a loaded `MatchingModel` for the alignment.
        max_size: Longest side the photos are matched at (None: full size); the merge keeps the full size.
        mode: Backend of a matcher loaded from an id.
        device: Device of the merge and of a matcher loaded from an id (default: CUDA when there is one).

    Returns:
        The `MergedExposures`. Photos that cannot be aligned are left out with a `UserWarning`.

    Raises:
        InputError: Fewer than two photos, photos of different sizes, an unknown option, `exposures` of the wrong
            length or not positive, exposure ratios that cannot be measured, or no photo aligning with the
            reference.
    """
    if method not in ("fusion", "hdr"):
        msg = f"method must be 'fusion' or 'hdr', got {method!r}"
        raise InputError(msg)
    if response not in ("srgb", "linear"):
        msg = f"response must be 'srgb' or 'linear', got {response!r}"
        raise InputError(msg)
    t0 = time.perf_counter()
    stack = st.load_stack(images, st.device_of(device, matcher))
    n = stack.shape[0]
    given = _given(exposures, n)
    if given is not None:
        order = [int(i) for i in np.argsort(given, kind="stable")]
    else:
        order = torch.argsort(st.luminance(stack).mean((-2, -1)), stable=True).tolist()
    ref = st.reference_index(reference, n, order[(n - 1) // 2] if n % 2 else order[n // 2 - 1])
    t1 = time.perf_counter()
    al = st.align_stack(stack, ref, align, matcher, mode=mode, max_size=max_size, order=order, equalise=True)
    al.seconds["load"] = t1 - t0
    t2 = time.perf_counter()
    frames, valid, used = al.frames, al.valid, al.used.to(stack.device)
    lin = st.srgb_to_linear(frames) if response == "srgb" else frames
    weight = _hat(frames) * valid
    if given is not None:
        times = torch.tensor(given / given[ref], dtype=torch.float64)
    else:
        times = _measure(lin, weight, [i for i in order if al.used[i]], ref)
    times = times.where(al.used, float("nan"))
    ghosts = _ghosts(lin, weight, times, ref) & used[:, None, None]
    keep = valid & ~ghosts & used[:, None, None]
    weight = weight * keep
    al.seconds["exposures"] = time.perf_counter() - t2
    t3 = time.perf_counter()
    if method == "fusion":
        image, radiance = _fuse(frames, keep, ref), None
    else:
        radiance = _radiance(lin, weight, times, ref, used)
        image = _tone_map(radiance)
    st.sync(stack.device)
    al.seconds["merge"] = time.perf_counter() - t3
    return MergedExposures(
        image.clamp(0, 1).float(),
        None if radiance is None else radiance.float(),
        times,
        ghosts,
        al.homographies,
        al.inliers,
        al.used,
        ref,
        method,
        al.seconds,
    )


def write_hdr(path: str | Path, radiance: torch.Tensor) -> Path:
    """Write `[3, H, W]` linear radiance as an uncompressed Radiance RGBE file (Greg Ward's shared exponent)."""
    x = radiance.detach().float().clamp_min(0).permute(1, 2, 0).cpu().numpy()
    h, w = x.shape[:2]
    top = x.max(-1)
    mant, expo = np.frexp(top)
    scale = np.where(top > 1e-32, mant * 256 / np.where(top > 1e-32, top, 1), 0)  # noqa: PLR2004
    rgbe = np.zeros((h, w, 4), np.uint8)
    rgbe[..., :3] = np.clip(x * scale[..., None], 0, 255).astype(np.uint8)
    rgbe[..., 3] = np.where(top > 1e-32, np.clip(expo + 128, 0, 255), 0).astype(np.uint8)  # noqa: PLR2004
    path = Path(path)
    with path.open("wb") as f:
        f.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\nEXPOSURE=1.0\n\n-Y {h} +X {w}\n".encode("ascii"))
        f.write(rgbe.tobytes())
    return path


def _given(exposures: Sequence[float] | None, n: int) -> np.ndarray | None:
    if exposures is None:
        return None
    try:
        e = np.asarray([float(x) for x in exposures], dtype=np.float64)
    except (TypeError, ValueError) as err:
        msg = f"exposures must be {n} positive numbers, got {exposures!r:.80}"
        raise InputError(msg) from err
    if e.shape != (n,) or not (np.isfinite(e) & (e > 0)).all():
        msg = f"exposures must be {n} positive numbers (one per photo), got {exposures!r:.80}"
        raise InputError(msg)
    return e


def _hat(frames: torch.Tensor) -> torch.Tensor:
    """`[N, H, W]` weight of each encoded pixel: 0 where a channel clips or the pixel is black, 1 in between."""
    high = ((_HIGH - frames.amax(1)) / _RAMP).clamp(0, 1)
    low = ((frames.mean(1) - _LOW) / _RAMP).clamp(0, 1)
    return high * low


def _measure(lin: torch.Tensor, weight: torch.Tensor, order: list[int], ref: int) -> torch.Tensor:
    """Exposures relative to the reference: the median radiance ratio of neighbouring brackets, chained."""
    times = torch.full((lin.shape[0],), float("nan"), dtype=torch.float64)
    times[ref] = 1.0
    pos = order.index(ref)
    lum = st.luminance(lin)
    step = max(1, math.isqrt(lum.shape[-2] * lum.shape[-1] // 1_000_000))  # <= ~1 M samples
    for path in (order[pos:], order[pos::-1]):
        for a, b in itertools.pairwise(path):
            both = (weight[a] > 0.5) & (weight[b] > 0.5)  # noqa: PLR2004
            both = both[::step, ::step]
            if int(both.sum()) < _RATIO_PIXELS:
                msg = (
                    f"photos {a} and {b} share only {int(both.sum())} well-exposed pixels: their exposure ratio "
                    "cannot be measured (more than about 4 stops apart?); pass exposures="
                )
                raise InputError(msg)
            ratio = lum[b, ::step, ::step][both] / lum[a, ::step, ::step][both].clamp_min(1e-6)
            times[b] = times[a] * float(ratio.median())
    return times


def _ghosts(lin: torch.Tensor, weight: torch.Tensor, times: torch.Tensor, ref: int) -> torch.Tensor:
    """Pixels of each photo whose radiance differs from the reference's where both are well exposed (moved)."""
    n, _, h, w = lin.shape
    t = times.float().to(lin.device).nan_to_num(1.0)
    rad = (st.luminance(lin) / t[:, None, None]).clamp_min(1e-6).log()
    rad = st.box(rad[:, None], 1)[:, 0]  # 3x3 mean: noise
    both = (weight > 0.3) & (weight[ref] > 0.3)  # noqa: PLR2004
    moved = torch.zeros_like(both)
    for i in range(n):
        if i == ref or int(both[i].sum()) < _RATIO_PIXELS:
            continue
        d = rad[i] - rad[ref]
        sel = d[both[i]]
        sel = sel[:: max(1, sel.numel() // 1_000_000)]
        mid = sel.median()
        spread = 1.4826 * (sel - mid).abs().median()  # the camera curve's and the noise's own deviation
        moved[i] = ((d - mid).abs() > max(_GHOST, 5 * float(spread))) & both[i]
    moved = st.dilate(moved, max(2, min(h, w) // 200))
    return moved & (weight[ref] > 0)[None]  # where the reference clips, it has nothing to offer instead


def _fuse(frames: torch.Tensor, keep: torch.Tensor, ref: int) -> torch.Tensor:
    """Mertens' exposure fusion: contrast x saturation x well-exposedness weights, Laplacian pyramid blend."""
    weight = torch.stack([_mertens(f) for f in frames]) * keep  # one frame at a time: N x less temporary memory
    weight[ref] += 1e-10  # where nothing else is valid: the reference
    return st.blend(frames, weight)


def _mertens(frame: torch.Tensor) -> torch.Tensor:
    """`[H, W]` weight of a `[3, H, W]` frame: |3x3 Laplacian| x colour std x Gaussian well-exposedness.

    Written as slices and channel sums: `Tensor.std(0)` and a 3x3 conv are 10x slower on the CPU.
    """
    grey = st.luminance(frame)
    p = tf.pad(grey[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    contrast = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4 * grey).abs()
    d = frame - frame.mean(0)
    saturation = (d * d).sum(0).mul(0.5).sqrt()  # the unbiased std of R, G, B
    e = frame - 0.5
    exposed = torch.exp((e * e).sum(0) * (-0.5 / _SIGMA**2))
    return contrast * saturation * exposed + 1e-12


def _radiance(
    lin: torch.Tensor, weight: torch.Tensor, times: torch.Tensor, ref: int, used: torch.Tensor
) -> torch.Tensor:
    """Radiance `sum w t (x / t) / sum w t` (noise-optimal for shot noise).

    Pixels no exposure weights come from the reference, or from the shortest / longest exposure where the reference
    clips / is black.
    """
    t = times.float().to(lin.device)
    tw = weight * t.nan_to_num(0)[:, None, None]
    num = (tw[:, None] * lin / t.nan_to_num(1)[:, None, None, None]).sum(0)
    den = tw.sum(0)
    ok = t.isfinite() & used
    short = int(torch.where(ok, t, float("inf")).argmin())
    long = int(torch.where(ok, t, float("-inf")).argmax())
    bright = lin[ref].amax(0) > 0.5  # noqa: PLR2004
    fallback = torch.where(bright[None], lin[short] / t[short], lin[long] / t[long])
    fallback = torch.where((weight[ref] > 0)[None], lin[ref], fallback)
    return torch.where(den[None] > 1e-6, num / den.clamp_min(1e-12)[None], fallback)  # noqa: PLR2004


def _tone_map(radiance: torch.Tensor) -> torch.Tensor:
    """Reinhard's global operator on the luminance (key 0.18, white = the 99.5th percentile), sRGB encoded."""
    lum = st.luminance(radiance).clamp_min(1e-8)
    stride = max(1, lum.numel() // 1_000_000)
    sub = lum.flatten()[::stride]
    mean = float(sub.log().mean().exp())
    scaled = lum * (_KEY / mean)
    white = float(percentiles(scaled.flatten()[::stride], 0.995).clamp_min(1e-6))
    mapped = scaled * (1 + scaled / white**2) / (1 + scaled)
    return st.linear_to_srgb(radiance * (mapped / lum)[None])
