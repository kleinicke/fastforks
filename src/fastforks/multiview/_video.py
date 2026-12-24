"""Video -> posed scene: sharp overlapping keyframes, a feed-forward model in overlapping windows, Sim(3) chaining."""

from __future__ import annotations

import math
import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

from fastforks._core.errors import InputError
from fastforks._core.image import to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks.multiview._api import MultiViewModel, MultiViewResult, unproject
from fastforks.shared.percentile import percentiles
from fastforks.stereo.pipeline import natural_key

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy as np
    import torch
    import torch.nn.functional as F

    from fastforks._core.image import ImageLike
    from fastforks.multiview._runner import ViewEncoder

else:
    torch = lazy("torch")
    F = lazy("torch.nn.functional")
__all__ = ["keyframes", "video_scene"]

_FRAME_SUFFIXES = (".png", ".jpg", ".jpeg")
_MOTION_SIDE = 128  # long side of the thumbnails whose shift measures the motion
_SHARP_SIDE = 640  # long side at which the Laplacian variance measures the sharpness
_ALIGN_POINTS = 4096  # pixels per overlap view used for the window alignment
_WINDOW = 24  # keyframes per call of a model without a memory of its own


def keyframes(
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | os.PathLike[str],
    *,
    step: float = 0.1,
    max_gap: int = 30,
) -> list[int]:
    """Pick sharp, overlapping frames of a video for reconstruction.

    The image motion (global shift of small thumbnails, by phase correlation) is summed along the video; a new segment
    starts once it reaches `step` of the image size or after `max_gap` frames, and the sharpest frame of each segment
    (variance of the Laplacian) is a keyframe. Runs on the CPU, one frame at a time.

    Args:
        frames: The frames in time order: a sequence of images (paths, PIL, numpy HWC, torch CHW; one size), a
            `[T, H, W, 3]` / `[T, 3, H, W]` batch, or a folder of `.png` / `.jpg` frames (natural order: `2.png` before
            `10.png`). Video files are not decoded: extract the frames first (`ffmpeg -i clip.mp4 frames/%05d.png`).
        step: Motion between keyframes as a fraction of the image's long side (smaller: more keyframes).
        max_gap: Most frames per segment, for motion the shift does not see (e.g. walking forward).

    Returns:
        The keyframe indices, increasing; the first segment starts at frame 0, the last ends at the last frame.

    Raises:
        InputError: No frames, a video file, frames of different sizes, or invalid options.
    """
    seq = _frames(frames)
    if not (math.isfinite(step) and step > 0):
        msg = f"step must be a fraction of the image size > 0, got {step!r}"
        raise InputError(msg)
    if isinstance(max_gap, bool) or not isinstance(max_gap, int) or max_gap < 1:
        msg = f"max_gap must be an int >= 1 (frames), got {max_gap!r}"
        raise InputError(msg)
    picks, best, sharp, moved, start = [], 0, -1.0, 0.0, 0
    prev, size = None, None
    for t in range(len(seq)):
        grey = _grey(seq[t], t, size)
        size = grey.shape
        thumb = _resize(grey, _MOTION_SIDE)
        if prev is not None:
            moved += _shift(prev, thumb) / max(thumb.shape)  # frames smaller than the thumbnails stay as they are
        prev = thumb
        if t > start and (moved >= step or t - start >= max_gap):  # frame t opens the next segment
            picks.append(best)
            sharp, moved, start = -1.0, 0.0, t
        score = _sharpness(_resize(grey, _SHARP_SIDE))
        if score > sharp:
            best, sharp = t, score
    picks.append(best)
    return picks


def video_scene(  # noqa: PLR0913
    model: MultiViewModel,
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | os.PathLike[str],
    *,
    step: float | None = 0.1,
    max_gap: int = 30,
    window: int | None = None,
    overlap: int = 12,
) -> MultiViewResult:
    """Cameras and depth of a video's keyframes, from a feed-forward model run in overlapping windows.

    `keyframes` picks the frames; windows of `window` keyframes, each sharing `overlap` with the one before, go
    through the model; each window is moved into the frame of the first by a similarity transform (scale, rotation,
    translation) fitted to the depth points of the shared keyframes (least squares, refitted without the worst 20 %).
    Shared keyframes keep the earlier window's prediction. The result is in the camera frame of the first keyframe
    and its maps are on the CPU (about 45 MB per 1080p keyframe: pass smaller frames for long videos); save it with
    `result.save_scene(folder, "colmap")` or mesh it with `multiview.fuse(result)`.

    Args:
        model: A multi-view model that estimates the cameras (`vggt-1b`, `mapanything-apache`, `lingbot-map`, ...).
        frames: The frames in time order, as for `keyframes`.
        step: Keyframe spacing, as for `keyframes`; `None` uses every frame.
        max_gap: Most frames between keyframes, as for `keyframes`.
        window: Keyframes per model call (memory grows with it). `None`: 24; all of them (at most 1024) for a model
            made for long videos (`lingbot-map`), which drifts less in one call than in windows.
        overlap: Keyframes shared by consecutive windows (at least 1; more aligns more robustly).

    Returns:
        A `MultiViewResult` with one entry per keyframe: `views` are the frame indices, `depth`, `confidence`, `mask`,
        `intrinsics` and `cam_to_world` from the model (`world_points` is `None`: `multiview.unproject` gives them).

    Raises:
        InputError: A model that needs cameras, invalid frames or options, or windows whose shared keyframes have no
            valid depth in common.
        torch.OutOfMemoryError: Too many keyframes per call for the GPU; the message names `window`.
    """
    r = model._runner  # noqa: SLF001 - the model's own contract
    if not r.per_view or "required" in (r.intrinsics, r.cam_to_world):
        msg = f"{model.variant.ref} needs cameras: video_scene takes a model that estimates them (e.g. vggt-1b)"
        raise InputError(msg)
    window = window if window is not None else r.max_views or _WINDOW  # `max_views`: a causal model with its own memory
    for name, value, low in (("window", window, max(2, r.min_views)), ("overlap", overlap, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            msg = f"{name} must be an int >= {low}, got {value!r}"
            raise InputError(msg)
    if overlap >= window or (r.max_views is not None and window > r.max_views):
        most = "" if r.max_views is None else f" and window <= {r.max_views} ({model.variant.ref})"
        msg = f"need overlap < window{most}, got window={window}, overlap={overlap}"
        raise InputError(msg)
    seq = _frames(frames)
    picks = list(range(len(seq))) if step is None else keyframes(seq, step=step, max_gap=max_gap)
    if len(picks) < r.min_views:
        msg = f"{len(picks)} keyframes, {model.variant.ref} needs {r.min_views}: lower step="
        raise InputError(msg)
    starts = _starts(len(picks), window, overlap)

    frames_at = partial(_window_frames, seq, picks, window)
    predict = _window_predictor(model, starts, len(picks), window, frames_at)
    parts: list[dict[str, torch.Tensor]] = []
    placed: dict[int, tuple[int, int]] = {}  # keyframe -> (part, row)
    first = None
    for lo in starts:
        idx = list(range(lo, min(lo + window, len(picks))))
        res = _window(model, predict, lo, frames_at(lo))
        raw = _window_maps(res)
        shared = idx[: len(placed) - lo]
        # The leading overlap supplies alignment samples. Transfer complete maps only for new views.
        part = {name: value[len(shared) :].to("cpu", copy=value.device.type == "cpu") for name, value in raw.items()}
        part["depth"], part["cam_to_world"] = part["depth"].float(), part["cam_to_world"].double()
        if shared:
            _apply(part, _align(parts, placed, shared, raw, list(range(len(shared)))))
        else:
            first = (res.kind, res.model, res.backend, res.options)
        for row, i in enumerate(idx[len(shared) :]):
            placed[i] = (len(parts), row)
        parts.append(part)
        del res, raw
    assert first is not None  # noqa: S101 - at least one window
    kind, model_ref, backend, options = first
    maps = parts[0] if len(parts) == 1 else {name: torch.cat([p[name] for p in parts]) for name in parts[0]}
    result = MultiViewResult(
        depth=maps["depth"],
        world_points=None,
        confidence=maps.get("confidence"),
        mask=maps.get("mask"),
        intrinsics=maps["intrinsics"],
        cam_to_world=maps["cam_to_world"].float(),
        extras={},
        views=tuple(picks),
        kind=kind,
        model=model_ref,
        backend=backend,
        options=options,
    )
    object.__setattr__(result, "_image", maps["image"])  # not a field: images and colours for save_scene / fuse
    return result


def _window_frames(
    seq: Sequence[ImageLike] | np.ndarray | torch.Tensor, picks: list[int], width: int, lo: int
) -> list[ImageLike]:
    return [seq[i] for i in picks[lo : lo + width]]


class _WindowTokens:
    """Image features for one video, in full encoder batches to preserve its numerical results."""

    def __init__(
        self,
        total: int,
        width: int,
        load: Callable[[int], torch.Tensor],
        encode: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        self.total, self.width = total, width
        self.load, self.encode = load, encode
        self.end = 0
        self.blocks: list[tuple[int, torch.Tensor]] = []

    def window(self, lo: int, resized: torch.Tensor) -> torch.Tensor:
        """Return contiguous per-frame features for the current model window, evicting older views."""
        self.blocks = [(i, t) for i, t in self.blocks if i + len(t) > lo]
        hi = lo + self.width
        if self.end < hi:
            # At the tail, back up to a full batch. Keep only features missing from earlier batches.
            start = min(self.end, self.total - self.width)
            features = self.encode(resized if start == lo else self.load(start))
            self.blocks.append((self.end, features[self.end - start :]))
            self.end = start + self.width
        pieces = [t[max(lo - i, 0) : hi - i] for i, t in self.blocks if i < hi]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def _window_predictor(
    model: MultiViewModel, starts: list[int], total: int, width: int, frames_at: Callable[[int], list[ImageLike]]
) -> Callable[[int, list[ImageLike]], MultiViewResult]:
    runner = model._runner  # noqa: SLF001 - task adapter
    if hasattr(runner, "_ff_eager"):
        # The compile bridge owns the complete call, including the output heads.
        return lambda _lo, frames: model(frames)
    encoded = getattr(runner, "encoded_video_window", None)
    encoder = cast("ViewEncoder", runner)
    if encoded is not None and getattr(runner, "staged", None) is None and (total + width - 1) // width < len(starts):

        def load(start: int) -> torch.Tensor:
            images = model._images(frames_at(start))  # noqa: SLF001
            return encoder.resize(images)[0][None]

        cache = _WindowTokens(total, width, load, encoder.encode_views)

        def predict(lo: int, frames: list[ImageLike]) -> MultiViewResult:
            return model._predict_views(partial(encoded, encode=partial(cache.window, lo)), frames)  # noqa: SLF001

        return predict
    # Some models have independent heads for maps that a stitched scene never uses.
    window_fn = getattr(runner, "video_window", None)
    call = model if window_fn is None else partial(model._predict_views, window_fn)  # noqa: SLF001
    return lambda _lo, frames: call(frames)


def _window(
    model: MultiViewModel,
    predict: Callable[[int, list[ImageLike]], MultiViewResult],
    lo: int,
    frames: list[ImageLike],
) -> MultiViewResult:
    """The result of the window that starts at keyframe `lo`: it has depth and cameras."""
    ref, n = model.variant.ref, len(frames)
    try:
        res = predict(lo, frames)
    except torch.OutOfMemoryError as e:
        advice = f"window={_WINDOW}" if n > _WINDOW else "a smaller window= and overlap="
        msg = f"{ref}: {n} keyframes per call do not fit the GPU: pass {advice} or smaller frames; {e}"
        raise torch.OutOfMemoryError(msg) from e
    if res.depth is None or res.cam_to_world is None or res.intrinsics is None:
        msg = f"{ref} returned no depth with cameras: nothing to chain"
        raise InputError(msg)
    return res


def _frames(frames: object) -> Sequence[ImageLike] | np.ndarray | torch.Tensor:
    """The frames as an indexable sequence (a folder: its image files in natural order)."""
    if isinstance(frames, str | os.PathLike):
        path = Path(frames)
        if not path.is_dir():
            msg = (
                f"{path} is not a folder of frames: video files are not decoded (FFmpeg is LGPL); extract the frames "
                f"first, e.g. `ffmpeg -i {path.name} frames/%05d.png`, and pass the folder"
            )
            raise InputError(msg)
        files = sorted(
            (p for p in path.iterdir() if p.suffix.lower() in _FRAME_SUFFIXES), key=lambda p: natural_key(p.name)
        )
        if not files:
            msg = f"{path} has no {' / '.join(_FRAME_SUFFIXES)} frames"
            raise InputError(msg)
        return [str(p) for p in files]
    if isinstance(frames, bytes) or not hasattr(frames, "__len__") or not hasattr(frames, "__getitem__"):
        msg = f"frames must be a sequence of frames, a [T, ...] batch or a folder, got {type(frames).__name__}"
        raise InputError(msg)
    if len(frames) == 0:  # ty: ignore[invalid-argument-type]
        msg = "video has no frames"
        raise InputError(msg)
    return frames  # ty: ignore[invalid-return-type]


def _grey(frame: ImageLike, t: int, size: torch.Size | None) -> torch.Tensor:
    x = to_rgb_batch(frame, torch.device("cpu"))
    if x.shape[0] != 1 or (size is not None and x.shape[-2:] != size):
        msg = f"video frame {t} has shape {tuple(x.shape)}; frames must be single images of one size"
        raise InputError(msg)
    return (x[0] * torch.tensor([0.299, 0.587, 0.114])[:, None, None]).sum(0)


def _resize(grey: torch.Tensor, side: int) -> torch.Tensor:
    h, w = grey.shape
    f = side / max(h, w)
    if f >= 1:
        return grey
    return F.interpolate(grey[None, None], (max(1, round(h * f)), max(1, round(w * f))), mode="area")[0, 0]


def _sharpness(grey: torch.Tensor) -> float:
    lap = torch.tensor([[0.0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None]
    return float(F.conv2d(grey[None, None], lap).var())


def _shift(a: torch.Tensor, b: torch.Tensor) -> float:
    """Length of the global shift between two thumbnails (pixels), by phase correlation.

    The whitening is regularised: plain `cross / |cross|` boosts the noise of the frequencies a blurred frame lost and
    misplaces the peak between a sharp and a blurred frame.
    """
    h, w = a.shape
    win = torch.hann_window(h, periodic=False)[:, None] * torch.hann_window(w, periodic=False)[None]
    fa, fb = torch.fft.rfft2((a - a.mean()) * win), torch.fft.rfft2((b - b.mean()) * win)
    cross = fa * fb.conj()
    mag = cross.abs()
    corr = torch.fft.irfft2(cross / (mag + 0.1 * mag.mean() + 1e-12), s=(h, w))
    y, x = divmod(int(corr.argmax()), w)
    return math.hypot(y - h if y > h // 2 else y, x - w if x > w // 2 else x)


def _starts(n: int, window: int, overlap: int) -> list[int]:
    """First keyframe of each window; the last window ends at the last keyframe."""
    if n <= window:
        return [0]
    starts = list(range(0, n - window, window - overlap))
    return [*starts, n - window]


def _window_maps(res: MultiViewResult) -> dict[str, torch.Tensor]:
    """The maps used to align or assemble video windows."""
    out = {
        "depth": res.depth,
        "intrinsics": res.intrinsics,
        "cam_to_world": res.cam_to_world,
        "image": res.__dict__["_image"],
        "confidence": res.confidence,
        "mask": res.mask,
    }
    return {name: v for name, v in out.items() if v is not None}


def _points(part: dict[str, torch.Tensor], rows: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """World points of a pixel sample of some views `[R, P, 3]` (float64) and whether each is valid."""
    h, w = part["depth"].shape[-2:]
    v = len(rows)
    stride = max(1, round(math.sqrt(h * w / _ALIGN_POINTS)))
    d = part["depth"][:, ::stride, ::stride][rows].cpu().float()
    k = part["intrinsics"][rows].cpu().double().clone()
    k[:, :2] /= stride  # pixel (y * stride, x * stride) -> (y, x); pixel centres stay at integers
    pts = unproject(d.double(), k, part["cam_to_world"][rows].cpu().double())
    ok = torch.isfinite(d) & (d > 0)
    if "mask" in part:
        ok &= part["mask"][:, ::stride, ::stride][rows].cpu()
    return pts.reshape(v, -1, 3), ok.reshape(v, -1)


def _align(
    parts: list[dict[str, torch.Tensor]],
    placed: dict[int, tuple[int, int]],
    shared: list[int],
    part: dict[str, torch.Tensor],
    rows: list[int],
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Similarity (scale, rotation, translation) moving the window `part` onto the placed keyframes it shares."""
    old, old_ok = zip(*(_points(parts[placed[i][0]], [placed[i][1]]) for i in shared), strict=True)
    src, src_ok = _points(part, rows)
    dst, ok = torch.cat(old), torch.cat(old_ok) & src_ok
    src, dst = src[ok], dst[ok]
    if len(src) < 3:  # noqa: PLR2004 - a similarity needs 3 points
        msg = f"windows share keyframes {shared} without valid depth in both: raise overlap= or lower step="
        raise InputError(msg)
    keep = torch.ones(len(src), dtype=torch.bool)
    for _ in range(2):  # trim twice before the final fit
        s, rot, t = _umeyama(src[keep], dst[keep])
        err = (s * src @ rot.T + t - dst).norm(dim=1)
        keep = err <= percentiles(err, 0.8)
    return _umeyama(src[keep], dst[keep])


def _umeyama(src: torch.Tensor, dst: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Least-squares similarity `dst ~ s * R @ src + t` (Umeyama 1991)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sig, vt = torch.linalg.svd(b.T @ a / len(a))
    e = torch.ones(3, dtype=src.dtype)
    e[2] = torch.sign(torch.linalg.det(u @ vt))
    rot = u @ torch.diag(e) @ vt
    s = float((sig * e).sum() / (a**2).sum(1).mean())
    return s, rot, md - s * rot @ ms


def _apply(part: dict[str, torch.Tensor], sim: tuple[float, torch.Tensor, torch.Tensor]) -> None:
    """Move a window's cameras and depth into the placed frame."""
    s, rot, t = sim
    c2w = part["cam_to_world"].clone()
    c2w[:, :3, :3] = rot @ c2w[:, :3, :3]
    c2w[:, :3, 3] = s * c2w[:, :3, 3] @ rot.T + t
    part["cam_to_world"], part["depth"] = c2w, part["depth"] * s
