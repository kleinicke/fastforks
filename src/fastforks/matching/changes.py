"""Change detection between two photos of the same place: align, compare, threshold, boxes.

```python
from fastforks import matching

ch = matching.detect_changes("before.jpg", "after.jpg")  # homography alignment (ALIKED + LightGlue), DINOv2 features
ch.mask  # [H, W] bool in pixels of `before`: what differs
ch.boxes, ch.box_scores  # [K, 2 x 2] (x0, y0, x1, y1) boxes of the changed regions, largest first
ch.aligned  # `after` warped into the frame of `before`, for display
```

The two photos are aligned by a homography (a camera that stood at the same place, or a planar scene; `align=
"homography"`), by the per-pixel warp of a dense matcher (`align="warp"`: parallax, RoMa) or not at all (`"none"`:
the photos are already aligned). The change score of a pixel is the mean of a feature distance (1 - cosine of the
patch features of a backbone, robust to light and small misalignment) and a photometric difference (after a
per-channel gain match), zero where `after` does not cover `before`. Otsu's threshold of the scores (at least
`min_score`), a 3x3 opening and connected parts above `min_area` give the mask and the boxes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks._core.model import Model
    from fastforks.matching._api import MatchingModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["Changes", "detect_changes"]

Align = Literal["homography", "warp", "none"]
DEFAULT_MATCHERS = {"homography": "aliked-lightglue", "warp": "romav1"}
"""Matchers of `detect_changes` per alignment (both licence-clean: Apache / BSD and MIT / Apache)."""
DEFAULT_FEATURES = "dinov2-vits14"
MIN_HOMOGRAPHY_INLIERS = 15
_PHOTO_FULL = 0.25  # a mean colour difference of this (in [0, 1] levels) scores 1
_FEATURE_FULL = 0.6  # 1 - cosine of this scores 1
_CERTAIN = 0.3  # warp: certainty above which the warp is used as it is; below it is filled from the certain warp
_SEARCH_PX = 1  # the photometric difference is to the closest `after` pixel within this many (working size)
_SEARCH_PATCHES = 1  # the feature distance is to the closest `after` patch within this many
_FILL_STEPS = 4  # warp: the certain warp fills holes up to ~(1 + steps) / 32 of the long side from their edge


@dataclass(frozen=True, repr=False)
class Changes:
    """What differs between two photos, in pixels of the first (`before`).

    Attributes:
        mask: `[H, W]` bool, the changed pixels (only the parts in `boxes`).
        score: `[H, W]` float32 change score in [0, 1] (0 where `after` does not cover `before`).
        valid: `[H, W]` bool, where `after` covers `before` (only there can a change be found).
        aligned: `[3, H, W]` float32 RGB in [0, 1]: `after` warped into the frame of `before` (black outside `valid`).
        boxes: `[K, 4]` float32 `(x0, y0, x1, y1)` pixel boxes of the changed parts (corners: `x1 - x0` is the width),
            largest part first.
        areas: `[K]` int64 pixels of each part.
        box_scores: `[K]` float32 mean score of each part.
        threshold: The score threshold used (Otsu's or the one given).
        align: The alignment: `"homography"`, `"warp"` or `"none"`.
        homography: `[3, 3]` float64 from `before` to `after` pixels (`x_after ~ H x_before`) for `"homography"`.
        matches: Inlier matches of the homography, or the certain pixels of the warp (working size); 0 for `"none"`.
        seconds: Time per stage (`align`, `score`, `regions`).
    """

    mask: torch.Tensor
    score: torch.Tensor
    valid: torch.Tensor
    aligned: torch.Tensor
    boxes: torch.Tensor
    areas: torch.Tensor
    box_scores: torch.Tensor
    threshold: float
    align: str
    homography: np.ndarray | None
    matches: int
    seconds: dict[str, float] = field(default_factory=dict)

    __repr__ = short_repr

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready summary: image size, threshold, alignment and the boxes (no per-pixel maps)."""
        h, w = self.mask.shape
        return {
            "width": w,
            "height": h,
            "align": self.align,
            "homography": None if self.homography is None else self.homography.tolist(),
            "matches": self.matches,
            "threshold": round(self.threshold, 4),
            "changed_fraction": round(float(self.mask.float().mean()), 6),
            "covered_fraction": round(float(self.valid.float().mean()), 6),
            "boxes": [
                {
                    "x0": round(b[0], 1),
                    "y0": round(b[1], 1),
                    "x1": round(b[2], 1),
                    "y1": round(b[3], 1),
                    "area": a,
                    "score": round(s, 4),
                }
                for b, a, s in zip(self.boxes.tolist(), self.areas.tolist(), self.box_scores.tolist(), strict=True)
            ],
            "seconds": {k: round(v, 3) for k, v in self.seconds.items()},
        }


def detect_changes(  # noqa: PLR0913 - the stages' options
    before: ImageLike,
    after: ImageLike,
    *,
    align: Align = "homography",
    matcher: str | MatchingModel | None = None,
    features: str | Model | None = DEFAULT_FEATURES,
    threshold: float | None = None,
    min_score: float = 0.25,
    min_area: float = 0.001,
    max_size: int = 1024,
    feature_size: int = 448,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> Changes:
    """Find what changed between two photos of the same place (see the module docstring).

    Args:
        before: The reference photo; all outputs are in its pixels.
        after: The later photo (any size).
        align: `"homography"` (same standpoint or a planar scene), `"warp"` (a dense matcher's per-pixel warp: other
            standpoints, parallax) or `"none"` (already aligned; `after` is resized to `before`).
        matcher: A matching model id or loaded model; default `aliked-lightglue` for `"homography"`, `romav1` (dense)
            for `"warp"`.
        features: A features model id or loaded model for the feature distance (`features.list_models()`); `None`:
            the photometric difference only (sensitive to light changes).
        threshold: Score threshold in [0, 1]; default Otsu's threshold of the covered scores (at least `min_score`).
        min_score: The lowest automatic threshold: with nothing changed Otsu still splits the noise.
        min_area: Smallest part kept, as a fraction of the image area.
        max_size: The photos are compared at this long side at most (pixels); the outputs are at `before`'s size.
        feature_size: Short side of the features model's input (pixels; patches of 14 px for DINOv2).
        mode: Backend of the models.
        device: Of the models and the maps (default CUDA when there is one).

    Returns:
        The `Changes`.

    Raises:
        InputError: An unknown `align`, too few matches for the alignment, a dense matcher missing for `"warp"`,
            options out of range.
    """
    _check(align, threshold, min_score, min_area, max_size, feature_size)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full1, full2 = (_one(im, dev, name) for im, name in ((before, "before"), (after, "after")))
    b, s1 = _shrink(full1, max_size)
    a, s2 = _shrink(full2, max_size)
    seconds: dict[str, float] = {}
    t0 = time.perf_counter()
    aligned, valid, full_aligned, hom, n_matches = _align(align, matcher, (b, a, full1, full2), (s1, s2), mode, dev)
    _sync(dev)
    seconds["align"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    aligned = torch.where(valid[None], aligned, b)  # no difference where `after` does not see (no border halo)
    score = _photometric(b, aligned, valid)
    if features is not None:
        score = (score + _feature_distance(features, b, aligned, valid, feature_size, mode, dev)) / 2
    score = torch.where(valid, score, 0)
    _sync(dev)
    seconds["score"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    thr = float(threshold) if threshold is not None else max(_otsu(score[valid]), min_score)
    parts, keep_mask = _regions(score, valid, thr, min_area)
    out = _outputs(tuple(full1.shape[-2:]), parts, keep_mask, score, valid)  # ty: ignore[invalid-argument-type]
    seconds["regions"] = time.perf_counter() - t0
    full_aligned = torch.where(out["valid"][None], full_aligned.clamp(0, 1), 0)
    return Changes(
        out["mask"], out["score"], out["valid"], full_aligned, out["boxes"], out["areas"], out["box_scores"], thr,
        align, hom, n_matches, seconds,
    )  # fmt: skip


def _check(  # noqa: PLR0913, PLR0917 - the options of detect_changes
    align: str, threshold: float | None, min_score: float, min_area: float, max_size: int, feature_size: int
) -> None:
    if align not in ("homography", "warp", "none"):
        msg = f"align must be 'homography', 'warp' or 'none', got {align!r}"
        raise InputError(msg)
    if threshold is not None and not 0 <= threshold <= 1:
        msg = f"threshold must be in [0, 1] (a change score) or None for Otsu's, got {threshold!r}"
        raise InputError(msg)
    if not 0 <= min_area < 1 or not 0 <= min_score <= 1 or max_size < 64 or feature_size < 28:  # noqa: PLR2004
        msg = (
            f"need 0 <= min_area < 1, 0 <= min_score <= 1, max_size >= 64 and feature_size >= 28, got {min_area!r},"
            f" {min_score!r}, {max_size!r}, {feature_size!r}"
        )
        raise InputError(msg)


def _align(  # noqa: PLR0913, PLR0917 - the images at both sizes and the model options
    align: str,
    matcher: str | MatchingModel | None,
    images: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    scales: tuple[float, float],
    mode: str,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray | None, int]:
    """`after` in the frame of `before` (working and original size), the covered mask, the homography, matches."""
    from fastforks import matching  # noqa: PLC0415 - the task modules import this one lazily

    b, a, full1, full2 = images
    s1, s2 = scales
    h, w = b.shape[-2:]
    if align == "none":
        aligned = tf.interpolate(a[None], (h, w), mode="bilinear", antialias=True, align_corners=False)[0].clamp(0, 1)
        full_aligned = tf.interpolate(full2[None], full1.shape[-2:], mode="bilinear", antialias=True)[0].clamp(0, 1)
        return aligned, torch.ones(h, w, dtype=torch.bool, device=dev), full_aligned, None, 0
    m = matcher if matcher is not None else DEFAULT_MATCHERS[align]
    model = matching.load(m, mode=mode, device=dev) if isinstance(m, str) else m  # ty: ignore[invalid-argument-type]
    if align == "homography":
        hom, n = _homography(model, b, a)
        aligned, valid = _warp_h(a, hom, (h, w))
        hom = _rescale(hom, s1, s2)  # original pixels of both photos
        full_aligned, _ = _warp_h(full2, hom, tuple(full1.shape[-2:]))  # ty: ignore[invalid-argument-type]
        return aligned, valid, full_aligned, hom, n
    if model.sparse:
        msg = f"align='warp' needs a dense matcher (romav1, romav2, loftr-outdoor), {m!r} is sparse"
        raise InputError(msg)
    warp, valid, n = _dense_warp(model, b, a)
    big = tf.interpolate(warp[None], full1.shape[-2:], mode="bilinear", align_corners=False)[0]
    return _sample(a, warp), valid, _sample(full2, (big + 0.5) / s2 - 0.5), None, n


def _one(image: ImageLike, dev: torch.device, name: str) -> torch.Tensor:
    x = to_rgb_batch(image, dev)
    if x.shape[0] != 1:
        msg = f"{name} must be one photo, got a batch of {x.shape[0]}"
        raise InputError(msg)
    return x[0]


def _shrink(x: torch.Tensor, max_size: int) -> tuple[torch.Tensor, float]:
    """The image at a long side of at most `max_size` and the scale (working / original pixels)."""
    h, w = x.shape[-2:]
    s = min(1.0, max_size / max(h, w))
    if s == 1:
        return x, 1.0
    size = (max(1, round(h * s)), max(1, round(w * s)))
    y = tf.interpolate(x[None], size, mode="bilinear", antialias=True, align_corners=False)[0]
    return y.clamp(0, 1), size[1] / w  # antialiasing overshoots [0, 1] by an ulp


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _homography(model: MatchingModel, b: torch.Tensor, a: torch.Tensor) -> tuple[np.ndarray, int]:
    from fastforks.matching.homography import estimate_homography  # noqa: PLC0415

    result = model(b, a)
    p1, p2 = result.matches() if model.sparse else result.matches(5000)  # ty: ignore[too-many-positional-arguments, unresolved-attribute]
    if len(p1) < MIN_HOMOGRAPHY_INLIERS:
        msg = (
            f"only {len(p1)} matches between the photos: not enough to align them; are they of the same place? "
            "(align='none' compares photos that are already aligned)"
        )
        raise InputError(msg)
    h = estimate_homography(p1, p2, threshold=3.0)
    n = int(h.inliers.sum())
    if n < MIN_HOMOGRAPHY_INLIERS:
        msg = (
            f"only {n} matches fit one homography: the photos are not from one standpoint (or of a plane); "
            "try align='warp'"
        )
        raise InputError(msg)
    return h.H.cpu().double().numpy(), n


def _rescale(hom: np.ndarray, s1: float, s2: float) -> np.ndarray:
    """A homography between working pixels as one between original pixels (pixel centres at integers)."""

    def scale(s: float) -> np.ndarray:  # original -> working: x' = (x + 0.5) s - 0.5
        return np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1]])

    out = np.linalg.inv(scale(s2)) @ hom @ scale(s1)
    return out / out[2, 2]


def _warp_h(image: torch.Tensor, hom: np.ndarray, size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """`image` (the `after` frame) sampled at `H x` for every pixel `x` of the `before` frame; covered mask."""
    from fastforks.stereo.geometry.homography import warp_homography  # noqa: PLC0415

    inv = torch.from_numpy(np.linalg.inv(hom)).to(image.device)
    ones = torch.ones(1, *image.shape[-2:], device=image.device)
    out = warp_homography(torch.cat([image, ones]), inv, size)
    return out[:3].clamp(0, 1), out[3] > 0.999  # noqa: PLR2004 - fully inside; resampling overshoots by an ulp


def _sample(image: torch.Tensor, warp: torch.Tensor) -> torch.Tensor:
    """Bilinear samples of `image` at the pixel coordinates `warp` `[2, H, W]` (zeros outside)."""
    h, w = image.shape[-2:]
    grid = torch.stack([(warp[0] + 0.5) / w * 2 - 1, (warp[1] + 0.5) / h * 2 - 1], -1)[None]
    return tf.grid_sample(image[None].float(), grid.float(), mode="bilinear", align_corners=False)[0].clamp(0, 1)


def _dense_warp(model: MatchingModel, b: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """The warp of `before` into `after` pixels; uncertain pixels (a change, often) take the certain warp around."""
    result = model(b, a)
    warp = result.warp.float().to(b.device)  # ty: ignore[unresolved-attribute]
    h, w = b.shape[-2:]
    if tuple(warp.shape[-2:]) != (h, w):
        msg = f"the matcher gave a {tuple(warp.shape[-2:])} warp for a {h}x{w} image"
        raise InputError(msg)
    cert = torch.ones(h, w, device=b.device) if result.certainty is None else result.certainty.float().to(b.device)  # ty: ignore[unresolved-attribute]
    good = (cert >= _CERTAIN) & _inside(warp, a)
    n = int(good.sum())
    if n < 0.02 * h * w:
        msg = f"only {100 * n / (h * w):.1f} % of the pixels match with certainty: are the photos of the same place?"
        raise InputError(msg)
    k = max(3, (max(h, w) // 16) | 1)  # odd window, 1/16 of the long side
    ys, xs = torch.meshgrid(torch.arange(h, device=b.device), torch.arange(w, device=b.device), indexing="ij")
    ident = torch.stack([(xs + 0.5) * a.shape[-1] / w - 0.5, (ys + 0.5) * a.shape[-2] / h - 0.5]).float()
    wgt = good.float()[None, None]
    num = tf.avg_pool2d((warp - ident)[None] * wgt, k, 1, k // 2, count_include_pad=False)  # the shift: smooth
    den = tf.avg_pool2d(wgt, k, 1, k // 2, count_include_pad=False)
    for _ in range(_FILL_STEPS):  # spread the certain warp over larger uncertain areas
        num = torch.where(den > 0, num, tf.avg_pool2d(num, k, 1, k // 2, count_include_pad=False))
        den = torch.where(den > 0, den, tf.avg_pool2d(den, k, 1, k // 2, count_include_pad=False))
    warp = torch.where(good[None], warp, ident + (num / den.clamp_min(1e-6))[0])
    return warp, (den[0, 0] > 0) & _inside(warp, a), n


def _nearest(dist: Callable[[torch.Tensor], torch.Tensor], a: torch.Tensor, r: int) -> torch.Tensor:
    """Per pixel, the smallest `dist(a shifted)` over shifts of up to `r` pixels (a small misalignment is no change)."""
    h, w = a.shape[-2:]
    pad = tf.pad(a[None], (r, r, r, r), mode="replicate")[0]
    out = dist(a)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            if (dy, dx) != (r, r):
                out = torch.minimum(out, dist(pad[:, dy : dy + h, dx : dx + w]))
    return out


def _inside(warp: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    h, w = image.shape[-2:]
    x, y = warp[0] + 0.5, warp[1] + 0.5  # pixel edges at 0 and the size
    return (x >= 0) & (x <= w) & (y >= 0) & (y <= h)


def _photometric(b: torch.Tensor, a: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean absolute colour difference after a per-channel gain match, 5x5 box-blurred, scaled to [0, 1]."""
    if valid.any():
        gain = (b[:, valid].median(1).values / a[:, valid].median(1).values.clamp_min(1e-3)).clamp(0.25, 4)
        a = (a * gain[:, None, None]).clamp(0, 1)
    d = _nearest(lambda x: (b - x).abs().mean(0), a, _SEARCH_PX)
    d = tf.avg_pool2d(d[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    return (d / _PHOTO_FULL).clamp(0, 1)


def _feature_distance(  # noqa: PLR0913, PLR0917 - the images and the model options
    features: str | Model,
    b: torch.Tensor,
    a: torch.Tensor,
    valid: torch.Tensor,
    size: int,
    mode: str,
    dev: torch.device,
) -> torch.Tensor:
    """1 - cosine of the patch features, upsampled; two patches along the border of the covered area score 0."""
    from fastforks import features as features_task  # noqa: PLC0415

    model = features_task.load(features, mode=mode, device=dev) if isinstance(features, str) else features  # ty: ignore[invalid-argument-type]
    h, w = b.shape[-2:]
    fb, fa = (model(x, size=size).feature_map() for x in (b, a))
    del model
    fb = fb.float()
    d = _nearest(lambda x: 1 - tf.cosine_similarity(fb, x, dim=0), fa.float(), _SEARCH_PATCHES)
    d = (d / _FEATURE_FULL).clamp(0, 1)
    d = tf.interpolate(d[None, None], (h, w), mode="bilinear", align_corners=False)[0, 0]
    r = 2 * max(1, round(h / fb.shape[-2]))  # two patches: a patch and the bilinear spread of its neighbour
    inner = -tf.max_pool2d(-(valid.float()[None, None]), 2 * r + 1, 1, r)[0, 0] > 0.5  # noqa: PLR2004 - eroded
    return torch.where(inner, d.to(b.device), 0)


def _otsu(values: torch.Tensor, bins: int = 256) -> float:
    """Otsu's threshold of scores in [0, 1] (the split that maximises the between-class variance)."""
    if values.numel() < 2:  # noqa: PLR2004
        return 1.0
    hist = torch.histc(values.float(), bins, 0, 1).double()
    p = hist / hist.sum()
    centers = (torch.arange(bins, device=p.device, dtype=torch.float64) + 0.5) / bins
    w0 = p.cumsum(0)
    m = (p * centers).cumsum(0)
    between = (m[-1] * w0 - m) ** 2 / (w0 * (1 - w0)).clamp_min(1e-12)
    between[(w0 <= 0) | (w0 >= 1)] = 0
    return float((int(between.argmax()) + 1) / bins)


def _regions(score: torch.Tensor, valid: torch.Tensor, thr: float, min_area: float) -> tuple[torch.Tensor, list[int]]:
    """8-connected parts of the opened mask, and the labels of those of at least `min_area`."""
    from fastforks.volume._post import connected_components  # noqa: PLC0415

    m = ((score > thr) & valid).float()[None, None]
    m = -tf.max_pool2d(-m, 3, 1, 1)  # erode
    m = tf.max_pool2d(m, 3, 1, 1)[0, 0] > 0.5  # noqa: PLR2004 - dilate: a 3x3 opening
    parts = connected_components(m[None].cpu(), 26)[0]
    sizes = torch.bincount(parts.flatten().long())[1:]
    least = max(1, round(min_area * score.numel()))
    return parts, [i + 1 for i, s in enumerate(sizes.tolist()) if s >= least]


def _outputs(
    size: tuple[int, int], parts: torch.Tensor, keep: list[int], score: torch.Tensor, valid: torch.Tensor
) -> dict[str, torch.Tensor]:
    """The maps at the original size of `before` and the boxes in its pixels."""
    dev = score.device
    lab = parts.to(dev)
    lut = torch.zeros(int(lab.max()) + 1, dtype=torch.long, device=dev)
    for i, k in enumerate(keep, 1):
        lut[k] = i
    lab = lut[lab.long()]

    def up(x: torch.Tensor, how: str) -> torch.Tensor:
        same = tuple(x.shape) == tuple(size)
        return x.float() if same else tf.interpolate(x[None, None].float(), size, mode=how)[0, 0]

    big = up(lab.float(), "nearest").long()
    big_score = up(score, "bilinear").clamp(0, 1)
    boxes, areas, scores = [], [], []
    for i in range(1, len(keep) + 1):
        sel = big == i
        ys, xs = torch.nonzero(sel, as_tuple=True)
        boxes.append([float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1])
        areas.append(int(sel.sum()))
        scores.append(float(big_score[sel].mean()))
    return {
        "mask": big > 0,
        "score": big_score.float(),
        "valid": up(valid.float(), "nearest") > 0.5,  # noqa: PLR2004
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "areas": torch.tensor(areas, dtype=torch.int64),
        "box_scores": torch.tensor(scores, dtype=torch.float32),
    }
