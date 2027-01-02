"""Tensor conversions between ComfyUI and fastforks (no ComfyUI import).

ComfyUI passes images as IMAGE `[B, H, W, C]` float32 in `[0, 1]` and masks as MASK `[B, H, W]` float32 in `[0, 1]`;
fastforks takes channel-first images `[3, H, W]` in `[0, 1]` and returns maps on the model's device.
"""

from __future__ import annotations

import difflib
import fractions
import functools
import json
import math
import os
from pathlib import Path, PurePath, PureWindowsPath
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from fastforks.matching.colmap import ColmapModel, read_colmap_model
from fastforks.matting.foreground import estimate
from fastforks.pose import _openpose

if TYPE_CHECKING:
    from collections.abc import Sequence

_RGB = 3
_COLOURS = [  # OpenPose-like limb colours
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85),
]


_PIN_MAX = 64 << 20  # bytes: larger uploads go through pinned chunks of `_CHUNK` (see `_staged`)
_CHUNK = 32 << 20


def upload(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """`x` on `device` as float32; CPU -> CUDA through pinned memory, asynchronously.

    A pageable upload waits for the copy, which empties the GPU's launch queue per image (costly under Windows'
    WDDM). Plain torch, not `fastforks._core.upload`: the pack uses fastforks' public API only.
    """
    if x.device.type == "cpu" and torch.device(device).type == "cuda":
        if x.numel() * x.element_size() <= _PIN_MAX:
            x = x.pin_memory().to(device, non_blocking=True)
        else:
            stream, side = torch.cuda.current_stream(device), _side_stream(device)
            with torch.cuda.stream(side):
                x = _staged(x, device)
                done = torch.cuda.Event()
                done.record(side)
            stream.wait_event(done)
            x.record_stream(stream)
    return x.to(device=device, dtype=torch.float32)


def _staged(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """`x` (CPU) copied to `device` on the current stream in pinned chunks of `_CHUNK` bytes, two in flight.

    torch keeps freed pinned blocks for reuse and has no public call to release them: pinning a batch of 16 1080p
    frames at once left 1 GiB of RAM locked after the node. In chunks the pinned blocks stay at a few `_CHUNK`s and
    the copy keeps the pinned speed; waiting for a chunk waits only for the copies before it on this stream.
    """
    src = x.contiguous().view(-1)
    y = torch.empty(x.shape, dtype=x.dtype, device=device)
    dst, step, flight = y.view(-1), max(1, _CHUNK // x.element_size()), []
    for i in range(0, src.numel(), step):
        if len(flight) == 2:  # noqa: PLR2004 - chunks in flight
            flight.pop(0).synchronize()
        dst[i : i + step].copy_(src[i : i + step].pin_memory(), non_blocking=True)
        flight.append(torch.cuda.Event())
        flight[-1].record()
    return y


def frame(image: torch.Tensor, i: int, device: torch.device) -> torch.Tensor:
    """Image `i` of a ComfyUI IMAGE batch as a fastforks input `[3, H, W]` on `device` (alpha dropped, gray to RGB).

    On CUDA the next image is uploaded meanwhile (`_Ahead`), so a loop over a batch does not wait for each upload.
    """
    x = _AHEAD.take(image, i, i + 1, device)[0]
    if x.shape[-1] == 1:
        x = x.expand(-1, -1, _RGB)
    return x[..., :_RGB].permute(2, 0, 1)


def frames(image: torch.Tensor, start: int, stop: int, device: torch.device) -> torch.Tensor:
    """Images `start:stop` of a ComfyUI IMAGE batch as one fastforks batch `[B, 3, H, W]` on `device` (as `frame`)."""
    x = _AHEAD.take(image, start, stop, device)
    if x.shape[-1] == 1:
        x = x.expand(-1, -1, -1, _RGB)
    return x[..., :_RGB].permute(0, 3, 1, 2)


class _Ahead:
    """Uploads of CPU IMAGE batches to CUDA: the next slice (same length) is prepared while the caller runs this one.

    A worker thread copies the slice to pinned memory and starts its upload on a side stream; the caller's stream waits
    for that copy only when it takes the slice. A frame of 1080p float32 is 25 MB: pinning and uploading it took
    3.4 ms on an RTX 5060 Ti under Windows, in line with the model's work. One slice is held ahead per IMAGE (a stereo
    node reads two), for at most `_HELD` IMAGEs; `drop` frees them (the end of a node's loop).
    """

    _HELD = 4

    def __init__(self) -> None:
        self._pool: Any = None
        self._held: dict[int, tuple[torch.Tensor, int, int, torch.device, Any]] = {}  # by id(IMAGE), which it holds

    def take(self, image: torch.Tensor, start: int, stop: int, device: torch.device) -> torch.Tensor:
        """`image[start:stop]` as float32 on `device`; starts the upload of `image[stop:2 * stop - start]`."""
        device = torch.device(device)
        if image.device.type != "cpu" or device.type != "cuda":
            return upload(image[start:stop], device)
        held = self._held.pop(id(image), None)
        if held is not None and held[0] is image and held[1:4] == (start, stop, device):
            x, event = held[4].result()
            stream = torch.cuda.current_stream(device)
            stream.wait_event(event)
            x.record_stream(stream)  # made on the side stream, used (and freed) on the caller's
        else:
            x = upload(image[start:stop], device)
        nxt = min(stop + (stop - start), image.shape[0])
        if nxt > stop:
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415 - only for CUDA uploads

                self._pool = ThreadPoolExecutor(1, thread_name_prefix="fastforks-upload")
            while len(self._held) >= self._HELD:
                del self._held[next(iter(self._held))]
            job = self._pool.submit(_side_upload, image[stop:nxt], device)
            self._held[id(image)] = (image, stop, nxt, device, job)
        return x

    def drop(self) -> None:
        """Forget the slices held ahead (each upload finishes on the side stream; then its memory is freed)."""
        self._held.clear()


def _side_upload(x: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.cuda.Event]:
    """`x` (CPU) uploaded to `device` on a side stream (pinned as in `upload`) and the event that marks the copy."""
    stream = _side_stream(device)
    with torch.cuda.stream(stream):
        small = x.numel() * x.element_size() <= _PIN_MAX
        y = (x.pin_memory().to(device, non_blocking=True) if small else _staged(x, device)).to(torch.float32)
        event = torch.cuda.Event()
        event.record(stream)
    return y, event


@functools.cache
def _side_stream(device: torch.device) -> torch.cuda.Stream:
    return torch.cuda.Stream(device)


_AHEAD = _Ahead()


def drop_ahead() -> None:
    """Free the upload `frame` / `frames` prepared for a next slice that will not be asked for."""
    _AHEAD.drop()


class Batch:
    """A node's output batch on `device`, filled map by map: `add` copies a map into the next slot and lets go of it.

    So the GPU holds the maps of one model call, not of the whole clip. A map is an image `[3, H, W]` or a mask
    `[H, W]` in `[0, 1]` (clamped), or with `clamp=False` an optical flow `[2, H, W]`. A download goes through pinned
    memory in pieces of at most `_PIN_MAX` bytes, the last one while the next image runs.
    """

    def __init__(self, count: int, device: torch.device | str = "cpu", *, clamp: bool = True) -> None:
        """Room for `count` maps (allocated with the first one, which gives the size)."""
        self._count, self._device, self._clamp = count, device, clamp
        self._out: torch.Tensor | None = None
        self._used = 0
        self._flight: tuple[torch.Tensor, torch.Tensor, torch.cuda.Event] | None = None  # slot, pinned copy, its end

    def add(self, m: torch.Tensor) -> None:
        """Copy the next map (on any device) into the batch as float32, channels last."""
        x = m.detach().float()
        x = x.permute(1, 2, 0) if x.ndim == 3 else x  # noqa: PLR2004 - [C, H, W]
        x = x.clamp(0, 1) if self._clamp else x
        if self._out is None:
            self._out = torch.empty(self._count, *x.shape, device=self._device)
        elif x.shape != self._out.shape[1:]:
            msg = f"the images differ in size: {sorted({tuple(self._out.shape[1:]), tuple(x.shape)})}"
            raise ValueError(msg)
        slot = self._out[self._used]
        self._used += 1
        if x.device.type != "cuda" or slot.device.type != "cpu":
            slot.copy_(x)
            return
        rows = max(1, _PIN_MAX // (x[0].numel() * x.element_size()))
        for part, to in zip(x.split(rows), slot.split(rows), strict=True):
            pinned = torch.empty(part.shape, pin_memory=True).copy_(part, non_blocking=True)
            done = torch.cuda.current_stream(x.device).record_event()
            self._land()
            self._flight = (to, pinned, done)

    def _land(self) -> None:
        if self._flight is not None:
            slot, pinned, done = self._flight
            done.synchronize()
            slot.copy_(pinned)
            self._flight = None

    def result(self) -> torch.Tensor:
        """The batch: IMAGE `[B, H, W, 3]`, MASK `[B, H, W]` or flow `[B, H, W, 2]`, float32."""
        if self._out is None:
            msg = "no images to return"
            raise ValueError(msg)
        self._land()
        return self._out


def to_image(maps: Sequence[torch.Tensor], device: torch.device | str = "cpu", *, clamp: bool = True) -> torch.Tensor:
    """RGB maps of fastforks `[3, H, W]` in `[0, 1]` (one per image, on any device) -> IMAGE `[B, H, W, 3]` float32."""
    out = Batch(len(maps), device, clamp=clamp)
    for m in maps:
        out.add(m)
    return out.result()


def to_mask(maps: Sequence[torch.Tensor], device: torch.device | str = "cpu") -> torch.Tensor:
    """Masks or alpha maps `[H, W]` (bool or float in `[0, 1]`, one per image) -> MASK `[B, H, W]` float32."""
    return to_image(maps, device)


def cut_out(image: torch.Tensor, alpha: torch.Tensor, device: torch.device) -> torch.Tensor:
    """IMAGE `[B, H, W, C]` and its MASK `[B, H, W]` -> RGBA IMAGE `[B, H, W, 4]` where the mask is.

    Half-transparent pixels get the colour of the foreground alone: with the photo's, hair and soft edges keep a rim of
    the old background on a new one. Computed on `device`, one image at a time.
    """
    out = torch.empty(*alpha.shape, 4, device=alpha.device)
    out[..., 3] = alpha
    for i in range(alpha.shape[0]):
        x, a = frame(image, i, device), alpha[i].to(device)
        rgb = torch.where(a > 0, estimate(x, a), x)
        out[i, ..., :3] = rgb.permute(1, 2, 0).to(out.device)
    return out


def from_mask(mask: torch.Tensor, i: int, device: torch.device) -> torch.Tensor:
    """Mask `i` of a MASK batch (or the only one) as `[H, W]` float32 on `device`."""
    m = mask if mask.ndim == 2 else mask[min(i, mask.shape[0] - 1)]  # noqa: PLR2004 - one unbatched mask
    return m.to(device=device, dtype=torch.float32)


def gray_image(maps: torch.Tensor) -> torch.Tensor:
    """Maps `[B, H, W]` as IMAGE `[B, H, W, 3]`: a view, without a copy per channel."""
    return maps.unsqueeze(-1).expand(*maps.shape, _RGB)


def depth_image(
    depth: torch.Tensor | None, inverse_depth: torch.Tensor | None, *, clip: float = 0.0, kind: str | None = None
) -> torch.Tensor:
    """A depth map as a gray RGB map `[3, H, W]`: inverse depth scaled to `[0, 1]` (near = white).

    Uses `inverse_depth` when the model returns it (relative models), else `1 / depth`; non-finite and non-positive
    depths are black. For depth with an unknown shift (`kind` `"affine_invariant"`, or `"affine_invariant_log"`: log
    depth, mostly negative) `1 / depth` does not order the pixels by distance, so `-depth` is shown instead. Each
    image is scaled by its own minimum and maximum, as ControlNet depth preprocessors do; with `clip`, by the `clip`
    and `1 - clip` quantiles of its valid pixels instead, so that a few outliers do not squash the rest of the map to
    one gray (the pixels beyond them saturate to black / white).
    """
    inv = _nearness(depth, inverse_depth, kind)
    lo, hi = _quantiles(inv, torch.isfinite(inv), clip) if clip else _range(inv)
    return _gray(inv, lo, hi).unsqueeze(0).expand(_RGB, *inv.shape)


def depth_clip(
    depth: torch.Tensor | None,
    inverse_depth: torch.Tensor | None,
    *,
    kind: str | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """The maps `[T, H, W]` of a video as IMAGE `[T, H, W, 3]` on `device`: `depth_image` with one scale for the clip.

    One frame at a time: the clip can fill most of the GPU, so that no second copy of it fits.
    """
    maps = depth if inverse_depth is None else inverse_depth
    count = 0 if maps is None else len(maps)

    def near(t: int) -> torch.Tensor:
        return _nearness(*(None if m is None else m[t] for m in (depth, inverse_depth)), kind)

    ranges = [_range(near(t)) for t in range(count)]
    if maps is None or not ranges:
        msg = "the model returned no depth maps"
        raise ValueError(msg)
    lo, hi = torch.stack([r[0] for r in ranges]).amin(), torch.stack([r[1] for r in ranges]).amax()
    out = torch.empty(*maps.shape, _RGB, device=device)
    for t in range(count):
        out[t] = _gray(near(t), lo, hi).unsqueeze(-1).to(device)
    return out


def _nearness(depth: torch.Tensor | None, inverse_depth: torch.Tensor | None, kind: str | None) -> torch.Tensor:
    """A map that is larger for nearer pixels (see `depth_image`)."""
    if inverse_depth is not None:
        return torch.as_tensor(inverse_depth).float()  # the array runners (stereo) return NumPy
    if depth is None:
        msg = "the model returned neither depth nor inverse_depth"
        raise ValueError(msg)
    d = torch.as_tensor(depth).float()
    if kind in ("affine_invariant", "affine_invariant_log"):
        return -d
    return torch.where(torch.isfinite(d) & (d > 0), 1 / d, torch.zeros_like(d))


def _range(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Smallest and largest finite value, without a host sync (none finite: inf, -inf; `_gray` is black then)."""
    valid = torch.isfinite(values)
    return torch.where(valid, values, math.inf).amin(), torch.where(valid, values, -math.inf).amax()


def _gray(values: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    scaled = ((values - lo) / (hi - lo).clamp_min(torch.finfo(torch.float32).tiny)).clamp(0, 1)
    return torch.where(torch.isfinite(values), scaled, 0)


def _quantiles(values: torch.Tensor, valid: torch.Tensor, clip: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The `clip` and `1 - clip` quantiles of the valid values: the `k`-th smallest and largest, `k = floor(clip n)`.

    Read on the device: the invalid values sort last as +inf and `k` is integer arithmetic on the device's count of
    valid ones (`clip` as a fraction: MPS has no float64), so nothing waits for the GPU. With none valid both are inf.
    `sort` runs on every device (`torch.quantile` is capped at 16M elements).
    """
    ordered = torch.where(valid, values, math.inf).flatten().sort().values
    n = valid.sum()
    q = fractions.Fraction(clip).limit_denominator(10**6)
    k = n * q.numerator // q.denominator
    lo = ordered.index_select(0, k.clamp(max=ordered.numel() - 1).view(1))  # a tensor index would read it on the host
    hi = ordered.index_select(0, (n - 1 - k).clamp(min=0).view(1))
    return lo, hi


def normals_image(normals: torch.Tensor) -> torch.Tensor:
    """Camera-frame unit normals `[H, W, 3]` (x right, y down, z forward) -> normal-map colours `[3, H, W]`.

    The usual normal-map convention: red = right, green = up, blue = towards the camera, each `0.5 + 0.5 * n`;
    a surface facing the camera is light blue.
    """
    n = torch.nan_to_num(normals.float())
    n = torch.cat([n[..., :1], -n[..., 1:]], dim=-1)  # y up, z towards the camera (no host-to-device sign tensor)
    return (0.5 + 0.5 * n).clamp(0, 1).permute(2, 0, 1)


def union_mask(masks: torch.Tensor | None, boxes: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """One `[H, W]` float mask covering every instance: its mask if the model returns masks, else its box."""
    h, w = size
    if masks is not None:
        return masks.any(0).float() if len(masks) else torch.zeros(h, w, device=masks.device)
    out = torch.zeros(h, w, device=boxes.device)
    for x0, y0, x1, y1 in boxes.round().long().tolist():
        out[max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)] = 1
    return out


def _floats(values: Sequence[Any], form: str) -> list[float]:
    """`values` as finite floats; else a `ValueError` with the message `form` (it names the node input)."""
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError):
        out = []
    if not out or not all(math.isfinite(v) for v in out):
        raise ValueError(form)
    return out


def points(text: str, name: str = "points") -> list[list[float]]:
    """`"x,y; x,y"` (or a JSON list of `[x, y]`) -> `[[x, y], ...]` in pixels; empty text gives `[]`.

    A malformed `text` raises a `ValueError` that names the node input `name` and shows the expected form.
    """
    text = text.strip()
    if not text:
        return []
    form = f"{name}: write points as 'x,y; x,y' in pixels (e.g. '120,80; 300,210'), got {text!r}"
    try:
        rows = json.loads(text) if text.startswith("[") else [p.split(",") for p in text.replace("\n", ";").split(";")]
    except json.JSONDecodeError as e:
        raise ValueError(form) from e
    if not isinstance(rows, list):
        raise ValueError(form)  # noqa: TRY004 - one message for every malformed value
    rows = [p for p in rows if not (isinstance(p, list) and all(str(v).strip() == "" for v in p))]  # "1,2;" -> 1,2
    if any(not isinstance(p, list) or len(p) != 2 for p in rows):  # noqa: PLR2004 - (x, y)
        raise ValueError(form)
    return [_floats(p, form) for p in rows]


def box(text: str, name: str = "box") -> list[float] | None:
    """`"x0,y0,x1,y1"` in pixels (or a JSON list) -> `[x0, y0, x1, y1]`; empty text gives `None`."""
    text = text.strip().strip("[]").strip()
    if not text:
        return None
    form = f"{name}: write a box as 'x0,y0,x1,y1' in pixels (left, top, right, bottom), got {text!r}"
    values = text.split(",")
    if len(values) != 4:  # noqa: PLR2004 - x0, y0, x1, y1
        raise ValueError(form)
    return _floats(values, form)


# COCO classes of the bodies a pose label set describes; hand and face models take every box (a hand / face detector's)
_ANIMALS = frozenset({"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"})
_PEOPLE = frozenset({"person"})
SUBJECTS: dict[str, frozenset[str]] = {
    "coco-keypoints-17": _PEOPLE,
    "coco-wholebody-133": _PEOPLE,
    "halpe-26": _PEOPLE,
    "mhr-70": _PEOPLE,
    "smpl-24": _PEOPLE,
    "soma-77": _PEOPLE,
    "ap10k-17": _ANIMALS,
}


def subject_boxes(detections: str, i: int, label_set: str) -> list[list[float]] | None:
    """The boxes of image `i` a pose model of `label_set` estimates, from a detection node's JSON; `None`: empty text.

    The JSON is a list (one entry per image) of lists of dicts with `box` and `class_name`. Body models take the
    detections of their subject (people, or the COCO animals for AP-10K); boxes of every class are used if none is
    one, and for hand and face models.
    """
    if not detections.strip():
        return None
    form = (
        "detections: connect the 'detections' output of a Detect node (a JSON list with one list of"
        f" {{box, class_name}} entries per image), got {detections.strip()[:80]!r}"
    )
    try:
        per_image: list[list[dict[str, Any]]] = json.loads(detections)
        if not isinstance(per_image, list) or not per_image:
            raise TypeError  # noqa: TRY301 - one message for every malformed shape
        dets = per_image[min(i, len(per_image) - 1)]
        subject = SUBJECTS.get(label_set)
        picked = [d for d in dets if d.get("class_name") in subject] if subject else []
        return [_floats(d["box"], form) for d in picked or dets]
    except (json.JSONDecodeError, TypeError, KeyError, AttributeError) as e:
        raise ValueError(form) from e


_DENSE = 200  # limbs; a face mesh (GNM: 637 lines) is drawn in thin green lines, as Google draws it
_GREEN = (0, 255, 0)


def draw_pose(  # noqa: PLR0913 - the fields of one image's pose result
    keypoints: torch.Tensor,
    scores: torch.Tensor,
    skeleton: Sequence[tuple[int, int]],
    size: tuple[int, int],
    *,
    threshold: float,
    width: int,
    style: str = "skeleton",
    names: Sequence[str] = (),
    image: torch.Tensor | None = None,
) -> torch.Tensor:
    """Poses on black, `[3, H, W]` in `[0, 1]`: limbs and keypoints scoring at least `threshold`.

    Args:
        keypoints: `[P, K, 2]` pixels.
        scores: `[P, K]`.
        skeleton: Limbs as keypoint index pairs.
        size: `(H, W)`.
        threshold: Minimum keypoint score to draw.
        width: Line width in pixels (`skeleton`).
        style: `openpose` (the pose ControlNet picture) needs the COCO body points; other models get `skeleton`.
        names: The model's keypoint names (`openpose`).
        image: `[3, H, W]` in `[0, 1]` to draw on instead of black (`skeleton`).
    """
    from PIL import Image, ImageDraw  # noqa: PLC0415 - only this node draws

    if style == "openpose" and _openpose.has_body(names):
        whole = len(names) == _openpose.WHOLEBODY
        kp, sc = keypoints.float().cpu().numpy(), scores.float().cpu().numpy()
        drawn = _openpose.draw_pose(kp, sc, size, body=True, hands=whole, face=whole, thr=threshold)
        return torch.from_numpy(drawn.copy()).permute(2, 0, 1).float().div_(255)
    h, w = size
    if image is None:
        canvas = Image.new("RGB", (w, h))
    else:
        canvas = Image.fromarray(image.mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
    draw = ImageDraw.Draw(canvas)
    dense = len(skeleton) >= _DENSE
    dot = max(width // 4, 1) if dense else width
    for kp, sc in zip(keypoints.tolist(), scores.tolist(), strict=True):
        for j, (a, b) in enumerate(skeleton):
            if sc[a] >= threshold and sc[b] >= threshold:
                draw.line(
                    [tuple(kp[a]), tuple(kp[b])], fill=_GREEN if dense else _COLOURS[j % len(_COLOURS)], width=dot
                )
        for (x, y), s in zip(kp, sc, strict=True):
            if s >= threshold:
                draw.ellipse([x - dot, y - dot, x + dot, y + dot], fill=_GREEN if dense else (255, 255, 255))
    return torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)


def pca_image(grid: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """A feature map `[C, h, w]` as an RGB image `[3, H, W]` in `[0, 1]`: its first three principal components.

    Each component is scaled to `[0, 1]` by its 1st to 99th percentile (a few outlier tokens do not wash it out) and the
    map is upsampled (bilinear) to `size = (H, W)`. A constant map gives gray.
    """
    return pca_images(grid[:, None], size)[0]


def pca_images(grid: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """A clip's feature map `[C, T, h, w]` as RGB frames `[T, 3, H, W]`: one PCA over all tokens (shared colours)."""
    c, t, h, w = grid.shape
    x = grid.detach().float().reshape(c, t * h * w).T
    x = x - x.mean(0, keepdim=True)
    k = min(3, c, t * h * w)
    comps = torch.linalg.svd(x, full_matrices=False)[0][:, :k] * torch.linalg.svdvals(x)[:k] if k else x[:, :0]
    out = torch.zeros(t * h * w, 3, device=x.device)
    out[:, :k] = comps
    lo, hi = torch.quantile(out, 0.01, dim=0), torch.quantile(out, 0.99, dim=0)
    out = ((out - lo) / (hi - lo).clamp_min(1e-8)).clamp(0, 1)
    out[:, hi == lo] = 0.5
    return torch.nn.functional.interpolate(out.T.reshape(3, t, h, w).transpose(0, 1), size=size, mode="bilinear")


def draw_quads(image: torch.Tensor, quads: torch.Tensor, *, width: int) -> torch.Tensor:
    """`image` `[3, H, W]` in `[0, 1]` with the polygons `quads` `[N, P, 2]` (pixels) outlined in green."""
    from PIL import Image, ImageDraw  # noqa: PLC0415 - only this node draws

    canvas = Image.fromarray(image.detach().cpu().mul(255).round().byte().permute(1, 2, 0).numpy())
    draw = ImageDraw.Draw(canvas)
    for q in quads.tolist():
        pts = [tuple(p) for p in q]
        draw.line([*pts, pts[0]], fill=(0, 255, 0), width=width)
    return torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)


def draw_boxes(image: torch.Tensor, boxes: torch.Tensor, ids: Sequence[int], *, width: int) -> torch.Tensor:
    """`image` `[3, H, W]` in `[0, 1]` with boxes `[N, 4]` (x1, y1, x2, y2 px) outlined, a colour and label per id."""
    from PIL import Image, ImageDraw  # noqa: PLC0415 - only the tracking node draws

    canvas = Image.fromarray(image.detach().cpu().mul(255).round().byte().permute(1, 2, 0).numpy())
    draw = ImageDraw.Draw(canvas)
    for box, i in zip(boxes.tolist(), ids, strict=True):
        colour = _COLOURS[int(i) % len(_COLOURS)]
        draw.rectangle(box, outline=colour, width=width)
        draw.text((box[0] + width + 1, box[1] + width + 1), str(int(i)), fill=colour)
    return torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)


def draw_matches(  # noqa: PLR0913 - the two images and how to draw their matches
    image1: torch.Tensor,
    image2: torch.Tensor,
    points1: torch.Tensor,
    points2: torch.Tensor,
    inliers: torch.Tensor,
    *,
    max_lines: int,
    width: int,
) -> torch.Tensor:
    """The two images `[3, H, W]` side by side (centred on the taller one, black fill) with the matches as lines.

    Inliers are green, outliers red; `max_lines` of them are drawn (evenly spread over the list, so a sorted list does
    not show only its best part). Points `[N, 2]` are pixels of their image.
    """
    from PIL import Image, ImageDraw  # noqa: PLC0415 - only this node draws

    h = max(image1.shape[1], image2.shape[1])
    w1 = image1.shape[2]
    canvas = torch.zeros(3, h, w1 + image2.shape[2])
    off1, off2 = (h - image1.shape[1]) // 2, (h - image2.shape[1]) // 2
    canvas[:, off1 : off1 + image1.shape[1], :w1] = image1.cpu()
    canvas[:, off2 : off2 + image2.shape[1], w1:] = image2.cpu()
    shown = Image.fromarray(canvas.mul(255).round().byte().permute(1, 2, 0).numpy())
    draw = ImageDraw.Draw(shown)
    n = points1.shape[0]
    keep = range(n) if n <= max_lines else np.linspace(0, n - 1, max_lines).round().astype(int).tolist()
    p1, p2, ok = points1.cpu().tolist(), points2.cpu().tolist(), inliers.cpu().tolist()
    for i in keep:
        colour = (0, 255, 0) if ok[i] else (255, 0, 0)
        draw.line([(p1[i][0], p1[i][1] + off1), (p2[i][0] + w1, p2[i][1] + off2)], fill=colour, width=width)
    return torch.from_numpy(np.array(shown)).permute(2, 0, 1).float().div_(255)


_DEPTH_UNITS = {"m": 1.0, "mm": 1000.0}


def read_depth(path: str | Path, unit: str = "m") -> torch.Tensor:
    """A depth map file as metres `[H, W]` float32.

    Reads `.npy` / `.npz` (first array), `.tif` / `.tiff` (float or integer) or a 16-bit `.png`; `unit` is the unit
    of the stored values (`m` or `mm`). Missing pixels may be 0, NaN or inf: the models decide what
    they accept.
    """
    path = Path(path)
    if unit not in _DEPTH_UNITS:
        msg = f"unit must be one of {', '.join(_DEPTH_UNITS)}, got {unit!r}"
        raise ValueError(msg)
    suffix = path.suffix.lower()
    if suffix in {".npy", ".npz"}:
        data = np.load(path)
        arr = data[data.files[0]] if suffix == ".npz" else data
    elif suffix in {".png", ".tif", ".tiff"}:
        from PIL import Image  # noqa: PLC0415 - only this node reads depth files

        with Image.open(path) as im:
            arr = np.array(im)
    else:
        msg = f"cannot read a depth map from {path.name}: use .npy, .npz, .tif / .tiff or a 16-bit .png"
        raise ValueError(msg)
    if arr.ndim == _RGB and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != _MAP_DIMS:
        msg = f"{path.name} is not a single-channel depth map (shape {tuple(arr.shape)})"
        raise ValueError(msg)
    return torch.from_numpy(arr.astype(np.float32)) / _DEPTH_UNITS[unit]


_MAP_DIMS = 2


PATHS_KEY = "fastforks_paths"  # folders the server's owner opens to path inputs (extra_model_paths.yaml)
_KINDS = {"file": Path.is_file, "folder": Path.is_dir, "file or folder": Path.exists}


def comfy_folders() -> tuple[str, ...]:
    """ComfyUI's input and output folders, then the `fastforks_paths` folders of `extra_model_paths.yaml`."""
    import folder_paths  # noqa: PLC0415 - ComfyUI only

    try:
        extra = folder_paths.get_folder_paths(PATHS_KEY)
    except KeyError:  # none configured
        extra = []
    return str(folder_paths.get_input_directory()), str(folder_paths.get_output_directory()), *map(str, extra)


def _absolute(path: str | Path) -> str:
    """`path` absolute with `..` removed, symlinks kept (a link in the input folder may point to a data disk)."""
    return os.path.normcase(os.path.abspath(path))  # noqa: PTH100 - Path.resolve follows symlinks


def _inside(path: Path, roots: list[str]) -> bool:
    p = _absolute(path)
    for root in roots:
        r = _absolute(root)
        try:
            if os.path.commonpath([p, r]) == r:
                return True
        except ValueError:  # another drive (Windows)
            continue
    return False


def resolve_path(text: str, name: str, *, kind: str = "file", folders: Sequence[str | Path] | None = None) -> Path:
    r"""The `kind` ("file", "folder", "file or folder") the input `name` names, in ComfyUI's input or output folder.

    `text` is relative to the first of `folders` (default: `comfy_folders`) that has it; quotes
    around it (Windows "Copy as path") are removed, and `\` works as a separator on every platform. A path outside
    the folders (absolute, `C:\...`, `~`, or `..` out of them) is refused: a ComfyUI started with `--listen` must
    not read every file of the server. Its owner opens more folders under `fastforks_paths` in `extra_model_paths.yaml`
    (`comfy_folders`).

    Raises:
        ValueError: An empty path, or one outside the folders.
        FileNotFoundError: No such `kind`, naming where it looked.
    """
    roots = [str(f) for f in (comfy_folders() if folders is None else folders)]
    raw = text.strip().strip("\"'").strip()
    if not raw:
        msg = f"{name}: empty; type the name of a {kind} in ComfyUI's input folder ({roots[0]})"
        raise ValueError(msg)
    typed = raw if os.sep == "\\" else raw.replace("\\", "/")
    absolute = bool(PureWindowsPath(raw).drive) or raw.startswith(("/", "\\", "~"))
    candidates = [Path(typed).expanduser()] if absolute else [Path(r) / typed for r in roots]
    if not all(_inside(c, roots) for c in candidates):
        msg = (
            f"{name}: {raw!r} is outside the allowed folders; copy it into {roots[0]} and type the path relative to"
            f" it, or list its folder under `{PATHS_KEY}` in ComfyUI's extra_model_paths.yaml"
        )
        raise ValueError(msg)
    for c in candidates:
        if _KINDS[kind](c):
            return Path(os.path.abspath(c))  # noqa: PTH100 - keeps symlinks
    if found := next((c for c in candidates if c.exists()), None):
        msg = f"{name}: {raw!r} is a {'folder' if found.is_dir() else 'file'}; a {kind} is needed"
        raise FileNotFoundError(msg)
    where = raw if absolute else f"{raw!r} in {' or '.join(roots)}"
    msg = f"{name}: no {kind} {where}"
    raise FileNotFoundError(msg)


def colmap_model(text: str) -> ColmapModel:
    """The COLMAP model in the folder `text` (`resolve_path`). Its image names are paths that the nodes read and write.

    Raises:
        ValueError: As `resolve_path`, or an image name that is absolute or has a `..`: outside the photo folder.
    """
    model = read_colmap_model(resolve_path(text, "model_path", kind="folder"))
    for image in model.images.values():
        name = PureWindowsPath(image.name)  # splits at `/` and `\\`, on every platform
        if name.anchor or ".." in name.parts:
            msg = f"model_path: the model's image name {image.name!r} leaves the photo folder (absolute, or with '..')"
            raise ValueError(msg)
    return model


def output_prefix(text: str, default: str = "fastforks/out") -> PurePath:
    """A `filename_prefix` as a relative path inside ComfyUI's output folder.

    Raises:
        ValueError: An absolute path or `..` (it would write outside the output folder).
    """
    prefix = PurePath(text.strip() or default)
    if prefix.is_absolute() or prefix.drive or ".." in prefix.parts:
        msg = "filename_prefix must stay inside ComfyUI's output folder (no absolute path, no '..')"
        raise ValueError(msg)
    return prefix


def unique_path(folder: str | Path, stem: str, suffix: str = "") -> Path:
    """`folder/stem_00001<suffix>`, the first number whose path does not exist yet; `folder` is created.

    Safe names on every platform: `stem` keeps only letters, digits, `-`, `_` and `.`.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = "".join(c if c.isalnum() or c in "-_." else "_" for c in stem) or "fastforks"
    n = 1
    while (p := folder / f"{stem}_{n:05d}{suffix}").exists():
        n += 1
    return p


def to_json(obj: object) -> str:
    """Tensors and tuples as plain JSON lists (for STRING outputs)."""

    def plain(o: object) -> object:
        if isinstance(o, torch.Tensor):
            return o.tolist()
        msg = f"not JSON serialisable: {type(o).__name__}"
        raise TypeError(msg)

    return json.dumps(obj, default=plain)


@functools.cache
def palette(n: int) -> torch.Tensor:
    """`[n, 3]` float colours in `[0, 1]`, one per class: the PASCAL VOC bit colormap (class 0 is black). Read-only."""
    out = torch.zeros(n, _RGB)
    for c in range(n):
        v, rgb = c, [0, 0, 0]
        for bit in range(8):
            for k in range(_RGB):
                rgb[k] |= ((v >> k) & 1) << (7 - bit)
            v >>= _RGB
        out[c] = torch.tensor(rgb, dtype=torch.float32) / 255
    return out


def class_ids(names: str, class_names: Sequence[str]) -> list[int]:
    """Comma-separated class names (case-insensitive) -> their indices; unknown names raise `ValueError`."""
    index = {n.lower(): i for i, n in enumerate(class_names)}
    wanted = [n.strip().lower() for n in names.split(",") if n.strip()]
    if unknown := [n for n in wanted if n not in index]:
        msg = "classes: " + unknown_classes(unknown, class_names)
        raise ValueError(msg)
    return [index[n] for n in wanted]


_SHOWN_CLASSES = 12


def unknown_classes(unknown: Sequence[str], class_names: Sequence[str]) -> str:
    """The message for class names a model does not have: the close matches, else the first of its classes."""
    lower = {n.lower(): n for n in class_names}
    close = [m for u in unknown for m in difflib.get_close_matches(u.lower(), lower, n=2)]
    msg = f"unknown classes {list(unknown)} (this model has {len(class_names)} classes)"
    if close:
        return f"{msg}; did you mean {', '.join(dict.fromkeys(lower[m] for m in close))}?"
    shown = ", ".join(class_names[:_SHOWN_CLASSES])
    return f"{msg}, e.g. {shown}{', ...' if len(class_names) > _SHOWN_CLASSES else ''}; names are case-insensitive"


def class_presence(labels: torch.Tensor, n: int) -> torch.Tensor:
    """Which of `n` classes appear in a label map: `[n + 1]` bool on its device, read without a host sync.

    The last entry flags indices outside `[0, n)`; `present_names` raises for it once the batch is read.
    """
    seen = torch.zeros(n + 1, dtype=torch.bool, device=labels.device)
    flat = labels.flatten()
    return seen.index_fill_(0, torch.where((flat >= 0) & (flat < n), flat, n), value=True)  # `[i] = True` syncs


def present_names(seen: torch.Tensor, class_names: Sequence[str]) -> list[str]:
    """`class_presence` rows `[B, n + 1]` -> per image, its classes' names (comma-separated, in class order)."""
    if seen[:, len(class_names)].any():
        msg = f"the model returned class indices outside its {len(class_names)} classes"
        raise ValueError(msg)
    return [", ".join(class_names[c] for c in row.nonzero().flatten().tolist()) for row in seen[:, :-1]]


def labels_image(labels: torch.Tensor, colours: torch.Tensor) -> torch.Tensor:
    """Class indices `[H, W]` -> colour map `[3, H, W]` (`colours[c]` per class).

    Pass `colours` on the labels' device: an upload per image waits for the device's queued work.
    """
    return colours.to(labels.device)[labels].permute(2, 0, 1)


def flow_image(flow: torch.Tensor) -> torch.Tensor:
    """Optical flow `[2, H, W]` (dx, dy pixels) -> the Middlebury colour-wheel image `[3, H, W]`.

    Hue = direction, saturation = speed scaled by the largest finite speed of the image (white = no motion).
    """
    dx, dy = torch.nan_to_num(flow.float(), nan=0.0, posinf=0.0, neginf=0.0)
    wheel = _colour_wheel(flow.device)
    n = wheel.shape[0]
    rad = torch.sqrt(dx**2 + dy**2)
    rad = rad / rad.max().clamp_min(torch.finfo(torch.float32).eps)
    fk = (torch.atan2(-dy, -dx) / torch.pi + 1) / 2 * (n - 1)
    k0 = fk.floor().long().clamp(0, n - 1)
    k1 = (k0 + 1) % n
    f = (fk - k0).unsqueeze(-1)
    col = (1 - f) * wheel[k0] + f * wheel[k1]
    col = 1 - rad.unsqueeze(-1) * (1 - col)
    return col.clamp(0, 1).permute(2, 0, 1)


@functools.cache
def _colour_wheel(device: torch.device) -> torch.Tensor:
    """The Baker et al. colour wheel `[55, 3]` in `[0, 1]` on `device`: red, yellow, green, cyan, blue, magenta, red.

    Cached: an upload per call would wait for the device's queued work. Read-only.
    """
    stops = [(1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1), (1, 0, 0)]
    counts = [15, 6, 4, 11, 13, 6]
    rows = []
    for a, b, n in zip(stops, stops[1:], counts, strict=False):
        start, end = torch.tensor(a, dtype=torch.float32), torch.tensor(b, dtype=torch.float32)
        rows.append(start + (end - start) * (torch.arange(n, dtype=torch.float32).unsqueeze(-1) / n))
    return torch.cat(rows).to(device)


def warp(image: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warp: IMAGE `[B, H, W, C]` sampled at `x + flow(x)`, flow `[B, H, W, 2]` -> `[B, H, W, C]`.

    With the flow from frame t to frame t + 1, warping frame t + 1 gives frame t; outside the image is black.
    """
    b, h, w, _ = image.shape
    ys, xs = torch.meshgrid(
        torch.arange(h, device=flow.device, dtype=torch.float32),
        torch.arange(w, device=flow.device, dtype=torch.float32),
        indexing="ij",
    )
    gx = (xs + flow[..., 0]) / max(w - 1, 1) * 2 - 1
    gy = (ys + flow[..., 1]) / max(h - 1, 1) * 2 - 1
    out = torch.nn.functional.grid_sample(
        image.to(flow.device, torch.float32).permute(0, 3, 1, 2),
        torch.stack([gx, gy], dim=-1).expand(b, h, w, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return out.permute(0, 2, 3, 1).contiguous()


def grid_points(n: int, size: tuple[int, int]) -> list[list[float]]:
    """An `n x n` grid of `(x, y)` pixel points at cell centres of an image of `size` `(H, W)`."""
    h, w = size
    return [[(j + 0.5) * w / n, (i + 0.5) * h / n] for i in range(n) for j in range(n)]


def draw_tracks(  # noqa: PLR0913 - one video's tracks
    frame: torch.Tensor, tracks: torch.Tensor, visible: torch.Tensor, t: int, *, trail: int, width: int
) -> torch.Tensor:
    """Frame `[3, H, W]` with every point's track of the last `trail` frames and its dot where it is visible.

    Args:
        frame: The image to draw on, `[3, H, W]` in `[0, 1]`.
        tracks: `[T, Q, 2]` pixels.
        visible: `[T, Q]` bool.
        t: The frame index.
        trail: How many earlier frames of each track to draw as a line.
        width: Line width in pixels.
    """
    from PIL import Image, ImageDraw  # noqa: PLC0415 - only this node draws

    canvas = Image.fromarray((frame.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy())
    draw = ImageDraw.Draw(canvas)
    pts, vis = tracks[max(t - trail, 0) : t + 1].tolist(), visible[max(t - trail, 0) : t + 1].tolist()
    for q in range(tracks.shape[1]):
        colour = _COLOURS[q % len(_COLOURS)]
        line = [tuple(p[q]) for p, v in zip(pts, vis, strict=True) if v[q]]
        if len(line) > 1:
            draw.line(line, fill=colour, width=width)
        if vis[-1][q]:
            x, y = pts[-1][q]
            draw.ellipse([x - width - 1, y - width - 1, x + width + 1, y + width + 1], fill=colour)
    return torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)
