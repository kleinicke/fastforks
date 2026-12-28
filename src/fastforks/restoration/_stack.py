"""Shared steps of the multi-frame photo merges: loading a stack of one size and aligning it to a reference.

`merge_exposures`, `focus_stack`, `merge_burst` and `clean_plate` take several photos of one scene, warp them onto
one reference photo and merge them per pixel. Alignment is a planar transform from matches (a homography or a
similarity, for a hand-held camera; `matching`'s batched RANSAC) or a dense optical flow (bursts with moving parts).
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batch, to_rgb_stack
from fastforks._core.lazy import lazy
from fastforks._core.model import resolve_device
from fastforks._core.small_linalg import linalg

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.flow._api import FlowModel
    from fastforks.matching._api import MatchingModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = []

MIN_INLIERS = 15  # matches that must fit the transform of a frame (as `matching.stitch`)
_THRESHOLD = 3.0  # RANSAC threshold, pixels of the matching size
_DENSE_MATCHES = 5000  # sampled matches of a dense matcher per pair
_FLOW_BATCH = 4  # frame pairs per flow call
_KERNEL = (1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16)


@dataclass
class Aligned:
    """A stack warped onto its reference frame.

    Attributes:
        frames: `[N, 3, H, W]` float32 in `[0, 1]`, every frame resampled into the reference's pixels (the
            reference itself unchanged); frames left out keep their unaligned pixels and are not `used`.
        valid: `[N, H, W]` bool, the reference pixels the frame covers.
        homographies: `[N, 3, 3]` float64 from reference pixels to the frame's pixels (`x_i ~ H x_ref`); identity
            for the reference, `align="none"` and flow alignment, NaN for frames left out.
        inliers: `[N]` int64 matches fitting the transform (the reference: -1); 0 for frames left out.
        used: `[N]` bool, the frames that could be aligned.
        reference: Index of the reference frame.
        seconds: Seconds per stage (`"load"`, `"align"`, then the merge's own stages).
    """

    frames: torch.Tensor
    valid: torch.Tensor
    homographies: torch.Tensor
    inliers: torch.Tensor
    used: torch.Tensor
    reference: int
    seconds: dict[str, float] = field(default_factory=dict)


def load_stack(
    images: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path, device: torch.device, what: str = "photos"
) -> torch.Tensor:
    """The stack as `[N, 3, H, W]` float32 in `[0, 1]` on `device` (grey photos as RGB, alpha dropped).

    Raises:
        InputError: Fewer than two photos, photos of different sizes, an empty folder or a single file path.
    """
    if isinstance(images, (str, Path)):
        root = Path(images)
        if not root.is_dir():
            msg = f"{what} must be a list of images, a [N, ...] batch or a folder, got the path {images}"
            raise InputError(msg)
        from fastforks.matching.sfm import IMAGE_SUFFIXES  # noqa: PLC0415 - heavy module, only for folders

        images = sorted(str(p) for p in root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
        if not images:
            msg = f"no images ({', '.join(IMAGE_SUFFIXES)}) in {root}"
            raise InputError(msg)
    if isinstance(images, (torch.Tensor, np.ndarray)) and images.ndim == 4:  # noqa: PLR2004 - a batch
        stack = to_rgb_batch(images, device)
    else:
        if isinstance(images, bytes) or not hasattr(images, "__len__"):
            msg = f"{what} must be a list of images, a [N, ...] batch or a folder, got {type(images).__name__}"
            raise InputError(msg)

        def check(shapes: list[tuple[int, ...]]) -> None:
            sizes = {shape[-2:] for shape in shapes}
            if len(sizes) > 1:
                msg = f"the {what} must have one size, got {sorted(sizes)} (crop or resize them first)"
                raise InputError(msg)

        frames = list(images)
        stack = to_rgb_stack(frames, device, check) if frames else torch.zeros(0, 3, 1, 1, device=device)
        if len(frames) > 1:  # Every input contributes at least one frame. Only this stack owns its storage.
            return stack.clamp_(0, 1)
    if stack.shape[0] < 2:  # noqa: PLR2004
        msg = f"need at least 2 {what}, got {stack.shape[0]}"
        raise InputError(msg)
    return stack.clamp(0, 1)


def reference_index(reference: int | None, n: int, default: int) -> int:
    if reference is None:
        return default
    if isinstance(reference, bool) or not isinstance(reference, (int, np.integer)) or not -n <= reference < n:
        msg = f"reference must index one of the {n} photos, got {reference!r}"
        raise InputError(msg)
    return int(reference) % n


def align_planar(  # noqa: C901, PLR0913 - the stack, the options and the retries
    stack: torch.Tensor,
    reference: int,
    matcher: MatchingModel,
    *,
    model: str = "homography",
    max_size: int | None = 1600,
    order: Sequence[int] | None = None,
    equalise: bool = False,
) -> Aligned:
    """Warp every frame onto the reference with a planar transform (`"homography"` or `"similarity"`) from matches.

    With an `order` (a permutation of the frames), each frame is matched with its neighbour in it towards the
    reference and the transforms are chained (frames that differ a lot from the reference: other focus or
    exposure); a frame whose link fails is matched with the reference directly. With `equalise`, the matcher sees
    histogram-equalised frames (exposure brackets: a monotone tone change keeps the ranks). Frames that cannot be
    aligned are left out with a `UserWarning`.
    """
    t0 = time.perf_counter()
    n, _, h, w = stack.shape
    small, scale = _shrink(stack, max_size)
    if equalise:
        small = torch.stack([_equalised(x) for x in small])
    links = _links(n, reference, order)
    homs = _homographies(matcher, small, links, model)
    hom = torch.full((n, 3, 3), float("nan"), dtype=torch.float64)
    inliers = torch.zeros(n, dtype=torch.int64)
    hom[reference], inliers[reference] = torch.eye(3, dtype=torch.float64), -1
    retry = []
    for i in _by_distance(links, reference):
        parent = links[i]
        got = homs.get((parent, i))
        if got is not None and bool(torch.isfinite(hom[parent]).all()):
            hom[i], inliers[i] = got[0] @ hom[parent], got[1]
        elif parent != reference:
            retry.append(i)
    if retry:  # a broken chain: match those frames with the reference directly
        direct = _homographies(matcher, small, dict.fromkeys(retry, reference), model)
        for i in retry:
            got = direct.get((reference, i))
            if got is not None:
                hom[i], inliers[i] = got
    used = torch.isfinite(hom).flatten(1).all(1)
    left = [i for i in range(n) if not used[i]]
    if len(left) == n - 1:
        msg = (
            f"none of the {n - 1} other photos could be aligned with photo {reference} (fewer than {MIN_INLIERS} "
            "matches fit one transform); are they of one scene? (align='none' merges photos that are already aligned)"
        )
        raise InputError(msg)
    if left:
        warnings.warn(
            f"photos {', '.join(map(str, left))} could not be aligned with photo {reference} and are left out",
            UserWarning,
            stacklevel=3,
        )
    full = hom.clone()
    full[used] = _rescale(hom[used], scale)
    frames, valid = stack.clone(), torch.zeros(n, h, w, dtype=torch.bool, device=stack.device)
    valid[reference] = True
    for i in np.flatnonzero(used.numpy()):
        if i != reference:
            frames[i], valid[i] = warp(stack[i], full[i], (h, w))
    return Aligned(frames, valid, full, inliers, used, reference, {"align": time.perf_counter() - t0})


def align_stack(  # noqa: PLR0913 - the stack and the options
    stack: torch.Tensor,
    reference: int,
    align: str,
    matcher: str | MatchingModel,
    *,
    mode: str,
    max_size: int | None,
    order: Sequence[int] | None = None,
    equalise: bool = False,
    allowed: tuple[str, ...] = ("homography", "similarity", "none"),
) -> Aligned:
    """`align_planar` with a matcher loaded from an id on the stack's device, or `no_alignment` for `"none"`."""
    if align not in allowed:
        msg = f"align must be {', '.join(repr(a) for a in allowed)}, got {align!r}"
        raise InputError(msg)
    if align == "none":
        return no_alignment(stack, reference)
    from fastforks import matching  # noqa: PLC0415 - the task module is heavy

    model = matching.load(matcher, mode=mode, device=stack.device) if isinstance(matcher, str) else matcher  # ty: ignore[invalid-argument-type]
    return align_planar(stack, reference, model, model=align, max_size=max_size, order=order, equalise=equalise)


def device_of(device: str | torch.device | None, model: object = None) -> torch.device:
    """`device`; by default the device of a loaded model passed in, else CUDA when there is one, else the CPU."""
    if device is None and model is not None and not isinstance(model, str) and hasattr(model, "device"):
        return torch.device(getattr(model, "device"))  # noqa: B009 - any loaded model
    return resolve_device(device)


def no_alignment(stack: torch.Tensor, reference: int) -> Aligned:
    n, _, h, w = stack.shape
    eye = torch.eye(3, dtype=torch.float64).expand(n, 3, 3).clone()
    inliers = torch.zeros(n, dtype=torch.int64)
    inliers[reference] = -1
    valid = torch.ones(n, h, w, dtype=torch.bool, device=stack.device)
    return Aligned(stack, valid, eye, inliers, torch.ones(n, dtype=torch.bool), reference, {"align": 0.0})


def align_flow(stack: torch.Tensor, reference: int, model: FlowModel, max_size: int | None) -> Aligned:
    """Warp every frame onto the reference with the optical flow reference -> frame (at `max_size`, upsampled).

    `valid` keeps the pixels that pass the forward-backward check (Sundaram et al. 2010: the flow back lands near
    the start) and land inside the frame; occluded and badly matched pixels are left to the reference.
    """
    t0 = time.perf_counter()
    n, _, h, w = stack.shape
    dev = stack.device
    small, _ = _shrink(stack, max_size)
    sh, sw = small.shape[-2:]
    others = [i for i in range(n) if i != reference]
    frames, valid = stack.clone(), torch.zeros(n, h, w, dtype=torch.bool, device=dev)
    valid[reference] = True
    ys, xs = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    base = torch.stack((xs, ys)).float()
    scale = torch.tensor([w / sw, h / sh], device=dev)[:, None, None]
    for start in range(0, len(others), _FLOW_BATCH):
        idx = others[start : start + _FLOW_BATCH]
        ref = small[reference].expand(len(idx), -1, -1, -1).to(model.device)
        oth = small[idx].to(model.device)
        both = model(torch.cat((ref, oth)), torch.cat((oth, ref))).flow
        both = (both[None] if both.dim() == 3 else both).float().to(dev)  # noqa: PLR2004 - one pair gives [2, h, w]
        fwd, bwd = both[: len(idx)], both[len(idx) :]
        back = _sample(bwd, base[None, :, :sh, :sw] + fwd)  # the backward flow at the forward target
        err = (fwd + back).square().sum(1)
        ok = err < 0.01 * (fwd.square().sum(1) + back.square().sum(1)) + 0.5
        if (sh, sw) != (h, w):
            fwd = tf.interpolate(fwd, (h, w), mode="bilinear", align_corners=False) * scale
            ok = tf.interpolate(ok[:, None].float(), (h, w), mode="bilinear", align_corners=False)[:, 0] > 0.99  # noqa: PLR2004
        target = base + fwd
        inside = (target[:, 0] >= 0) & (target[:, 0] <= w - 1) & (target[:, 1] >= 0) & (target[:, 1] <= h - 1)
        frames[idx] = _sample(stack[idx], target).clamp(0, 1)
        valid[idx] = ok & inside & torch.isfinite(target).all(1)
    eye = torch.eye(3, dtype=torch.float64).expand(n, 3, 3).clone()
    inliers = torch.zeros(n, dtype=torch.int64)
    inliers[reference] = -1
    used = torch.ones(n, dtype=torch.bool)
    return Aligned(frames, valid, eye, inliers, used, reference, {"align": time.perf_counter() - t0})


def warp(image: torch.Tensor, hom: torch.Tensor, size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """`image` sampled at `hom x` for every output pixel `x` (bicubic) and the mask of pixels fully inside it.

    Bicubic keeps the detail bilinear resampling blurs away: +1.2 dB PSNR of a focus stack with focus breathing.
    """
    from fastforks.stereo.geometry.homography import grid_of  # noqa: PLC0415

    grid = grid_of(hom, size, (image.shape[-2], image.shape[-1]), image.device)
    ones = torch.ones(1, *image.shape[-2:], device=image.device)
    out = tf.grid_sample(torch.cat((image, ones))[None], grid, mode="bicubic", align_corners=False)[0]
    return out[:3].clamp(0, 1), out[3] > 0.999  # noqa: PLR2004 - fully inside; resampling rounds by an ulp


def luminance(x: torch.Tensor) -> torch.Tensor:
    """Rec. 709 luma of `[..., 3, H, W]`."""
    return 0.2126 * x[..., 0, :, :] + 0.7152 * x[..., 1, :, :] + 0.0722 * x[..., 2, :, :]


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    # exp(2.4 log y) rather than y ** 2.4: the same values, 4x faster on the CPU (y >= 0.052, no log of 0)
    curve = torch.exp(torch.log((x.clamp_min(0) + 0.055) / 1.055) * 2.4)
    return torch.where(x <= 0.04045, x / 12.92, curve)  # noqa: PLR2004


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)  # noqa: PLR2004


def bands_for(size: tuple[int, int], most: int = 8) -> int:
    """Pyramid levels of a full-depth blend: down to about 4 pixels on the short side."""
    return max(1, min(most, math.floor(math.log2(max(min(size), 2))) - 2))


def pad_to(x: torch.Tensor, bands: int) -> torch.Tensor:
    """`[B, C, H, W]` padded (edges repeated) to a multiple of `2^bands`."""
    step = 2**bands
    h, w = x.shape[-2:]
    return tf.pad(x, (0, -w % step, 0, -h % step), mode="replicate")


def gaussian_pyramid(x: torch.Tensor, bands: int) -> list[torch.Tensor]:
    out = [x]
    for _ in range(bands):
        out.append(downsample(out[-1]))
    return out


def downsample(x: torch.Tensor) -> torch.Tensor:
    """5-tap binomial blur of `[B, C, H, W]` (edges repeated) at every second pixel: `blur(x)[..., ::2, ::2]`.

    Only the kept pixels are computed, as sums of strided slices (4x faster on the CPU than a depthwise conv).
    """
    b, c, h, w = x.shape
    k0, k1, k2 = _KERNEL[:3]
    p = tf.pad(x.reshape(b * c, 1, h, w), (2, 2, 0, 0), mode="replicate")[:, 0]
    y = (p[..., 0:w:2] + p[..., 4 : w + 4 : 2]) * k0 + (p[..., 1 : w + 1 : 2] + p[..., 3 : w + 3 : 2]) * k1
    y = y + p[..., 2 : w + 2 : 2] * k2
    p = tf.pad(y[:, None], (0, 0, 2, 2), mode="replicate")[:, 0]
    y = (p[:, 0:h:2] + p[:, 4 : h + 4 : 2]) * k0 + (p[:, 1 : h + 1 : 2] + p[:, 3 : h + 3 : 2]) * k1
    y = y + p[:, 2 : h + 2 : 2] * k2
    return y.reshape(b, c, (h + 1) // 2, (w + 1) // 2)


def dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """`[N, H, W]` bool mask grown by a `(2 radius + 1)^2` square (two 1-D maxima: 3x faster than one 2-D)."""
    if radius < 1 or not bool(mask.any()):
        return mask
    k = 2 * radius + 1
    m = tf.max_pool2d(mask[:, None].float(), (1, k), 1, (0, radius))
    return tf.max_pool2d(m, (k, 1), 1, (radius, 0))[:, 0] > 0


def laplacian_pyramid(x: torch.Tensor, bands: int) -> list[torch.Tensor]:
    g = gaussian_pyramid(x, bands)
    return [g[s] - upsample(g[s + 1]) for s in range(bands)] + [g[bands]]


def collapse(pyramid: list[torch.Tensor]) -> torch.Tensor:
    out = pyramid[-1]
    for level in reversed(pyramid[:-1]):
        out = upsample(out) + level
    return out


def upsample(x: torch.Tensor) -> torch.Tensor:
    """Burt-Adelson expand of `[B, C, H, W]` to `2H x 2W` (the inverse of `downsample`; edges repeated).

    Polyphase: the even outputs are `(x[i-1] + 6 x[i] + x[i+1]) / 8`, the odd ones `(x[i] + x[i+1]) / 2`, per
    axis, written into strided slices (bilinear upsampling instead blurs the bands less evenly: 0.006 MEF-SSIM).
    """
    b, c, h, w = x.shape
    p = tf.pad(x, (1, 1, 0, 0), mode="replicate")
    t = x.new_empty(b, c, h + 2, 2 * w)
    mid = p[..., 1:-1]
    t[..., 1:-1, 0::2] = torch.add(p[..., :-2], p[..., 2:]).mul_(0.125).add_(mid, alpha=0.75)
    t[..., 1:-1, 1::2] = torch.add(mid, p[..., 2:]).mul_(0.5)
    t[..., 0, :], t[..., -1, :] = t[..., 1, :], t[..., -2, :]
    out = x.new_empty(b, c, 2 * h, 2 * w)
    mid = t[..., 1:-1, :]
    out[..., 0::2, :] = torch.add(t[..., :-2, :], t[..., 2:, :]).mul_(0.125).add_(mid, alpha=0.75)
    out[..., 1::2, :] = torch.add(mid, t[..., 2:, :]).mul_(0.5)
    return out


def blend(images: torch.Tensor, weights: torch.Tensor, bands: int | None = None) -> torch.Tensor:
    """Laplacian pyramid blend of `[N, 3, H, W]` by per-pixel `[N, H, W]` weights (normalised per pixel).

    The weights' Gaussian pyramid weighs each band (Burt and Adelson 1983; Mertens et al. 2007), one frame at a
    time: the memory is that of two pyramids, not N.
    """
    n, _, h, w = images.shape
    bands = bands_for((h, w)) if bands is None else bands
    norm = weights / weights.sum(0, keepdim=True).clamp_min(1e-12)
    out = None
    for i in range(n):
        lap = laplacian_pyramid(pad_to(images[i : i + 1], bands), bands)
        g = gaussian_pyramid(pad_to(norm[i][None, None], bands), bands)
        terms = [a * b for a, b in zip(lap, g, strict=True)]
        out = terms if out is None else [o + t for o, t in zip(out, terms, strict=True)]
    assert out is not None  # noqa: S101 - n >= 1
    return collapse(out)[0, :, :h, :w]


def box(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Box mean of `[B, C, H, W]` over `(2 radius + 1)^2` pixels (edges repeated)."""
    if radius < 1:
        return x
    k = 2 * radius + 1
    return tf.avg_pool2d(tf.pad(x, (radius,) * 4, mode="replicate"), k, 1)


def gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of `[B, C, H, W]` (edges repeated)."""
    r = max(1, math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    x = tf.conv2d(tf.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return tf.conv2d(tf.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)


def noise_sigma(x: torch.Tensor) -> float:
    """Immerkaer's fast noise estimate (1996) of a `[3, H, W]` image: the standard deviation of white noise."""
    g = luminance(x)[None, None]
    k = torch.tensor([[1.0, -2, 1], [-2, 4, -2], [1, -2, 1]], device=x.device)[None, None]
    r = tf.conv2d(g, k).abs()
    h, w = g.shape[-2:]
    return float(r.sum()) * math.sqrt(math.pi / 2) / (6 * max(w - 2, 1) * max(h - 2, 1))


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _shrink(stack: torch.Tensor, max_size: int | None) -> tuple[torch.Tensor, float]:
    h, w = stack.shape[-2:]
    s = 1.0 if max_size is None else min(1.0, max_size / max(h, w))
    if s == 1:
        return stack, 1.0
    size = (max(1, round(h * s)), max(1, round(w * s)))
    small = tf.interpolate(stack, size=size, mode="bilinear", antialias=True, align_corners=False)
    return small.clamp(0, 1), size[1] / w


def _rescale(hom: torch.Tensor, s: float) -> torch.Tensor:
    """Homographies between working pixels as ones between full-size pixels (pixel centres at integers)."""
    m = torch.tensor([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1]], dtype=torch.float64)
    out = linalg.inv(m) @ hom @ m
    return out / out[:, 2:, 2:]


def _equalised(x: torch.Tensor) -> torch.Tensor:
    """Per-channel histogram equalisation of `[3, H, W]`: values replaced by their rank (ties share the mean rank)."""
    c, h, w = x.shape
    q = (x * 1023).round().long().reshape(c, -1)
    hist = torch.zeros(c, 1024, device=x.device).scatter_add_(1, q, torch.ones_like(q, dtype=torch.float32))
    cdf = hist.cumsum(1) - hist / 2
    return (torch.gather(cdf, 1, q) / (h * w)).reshape(c, h, w)


def _links(n: int, reference: int, order: Sequence[int] | None) -> dict[int, int]:
    """Each frame's partner towards the reference: its neighbour in `order`, or the reference itself."""
    if order is None:
        return {i: reference for i in range(n) if i != reference}
    order = list(order)
    pos = order.index(reference)
    links = {}
    for k, i in enumerate(order):
        if k != pos:
            links[i] = order[k + 1] if k < pos else order[k - 1]
    return links


def _by_distance(links: dict[int, int], reference: int) -> list[int]:
    """The frames in an order where each parent comes first."""
    depth = {}
    for i in links:
        d, j = 0, i
        while j != reference:
            j, d = links[j], d + 1
        depth[i] = d
    return sorted(links, key=lambda i: depth[i])


def _homographies(
    matcher: MatchingModel, small: torch.Tensor, links: dict[int, int], model: str
) -> dict[tuple[int, int], tuple[torch.Tensor, int]]:
    """RANSAC transform `x_child ~ H x_parent` (working pixels) and its inliers of every link that passes."""
    from fastforks.matching._api import SparseMatchingResult  # noqa: PLC0415
    from fastforks.matching.homography import estimate_homography  # noqa: PLC0415

    pairs = [(p, c) for c, p in links.items()]
    if not pairs:
        return {}
    photos = list(small.to(matcher.device).unbind(0))
    found = []
    for (p, c), r in zip(pairs, matcher.match_pairs(photos, pairs), strict=True):
        p1, p2 = r.matches() if isinstance(r, SparseMatchingResult) else r.matches(_DENSE_MATCHES)
        if len(p1) >= MIN_INLIERS:
            found.append((p, c, p1.float(), p2.float()))
    if not found:
        return {}
    m = max(len(f[2]) for f in found)
    dev = found[0][2].device
    pts = torch.zeros(2, len(found), m, 2, device=dev)
    mask = torch.zeros(len(found), m, dtype=torch.bool, device=dev)
    for k, (_, _, p1, p2) in enumerate(found):
        pts[0, k, : len(p1)], pts[1, k, : len(p1)] = p1, p2
        mask[k, : len(p1)] = True
    h = estimate_homography(pts[0], pts[1], model=model, threshold=_THRESHOLD, mask=mask)  # ty: ignore[invalid-argument-type]
    counts = h.inliers.sum(1).cpu()
    out = {}
    for k, (p, c, p1, _) in enumerate(found):
        n = int(counts[k])
        if bool(h.ok[k]) and n >= max(MIN_INLIERS, 8 + 0.3 * len(p1)) and _sane(h.H[k]):
            out[p, c] = (h.H[k].cpu().double(), n)
    return out


def _sane(h: torch.Tensor) -> bool:
    """A transform of photos of one scene: no mirror, no extreme zoom or perspective (a degenerate RANSAC fit)."""
    a = h.double()
    det = float(linalg.det(a[:2, :2]))
    return 1 / 16 < det < 16 and float(a[2, :2].abs().max()) < 0.01  # noqa: PLR2004 - < 1 % per pixel


def _sample(x: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """Bilinear samples of `[B, C, H, W]` at the pixel coordinates `[B, 2, h, w]` (edges repeated)."""
    h, w = x.shape[-2:]
    grid = torch.stack(((at[:, 0] + 0.5) / w * 2 - 1, (at[:, 1] + 0.5) / h * 2 - 1), -1)
    return tf.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
