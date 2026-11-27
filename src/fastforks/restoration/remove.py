"""Video object removal: masks (or a prompt) -> the objects removed, filled with the background other frames show.

Steps: the object masks (given per frame, or tracked by SAM 2 from a frame-0 mask / points / boxes, or found by a
text prompt) are dilated -> bidirectional optical flow (`sea-raft-s`) between consecutive frames, completed inside
the holes from the surrounding background flow -> every hole pixel follows the flow chain to the nearest earlier and
later frame where that point is visible (a forward-backward check at every hop; the source position is carried
along, so the colour is sampled once, not resampled at every hop) -> both directions are blended by their distance
in frames -> what no frame shows is filled by LaMa on a keyframe (the frame with the most such pixels) and
propagated from there like background, repeated until little is left; a last LaMa pass fills the rest per frame.
Pixels outside the dilated masks are never changed. Plain PyTorch on the flow model's device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.nn.functional as tf

from fastforks._core.errors import InputError
from fastforks._core.outputs import short_repr

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np

    from fastforks._core.image import ImageLike
    from fastforks.detection._api import DetectionModel
    from fastforks.flow._api import FlowModel
    from fastforks.promptable_segmentation._api import PromptableSegmentationModel
    from fastforks.restoration._api import RestorationModel

__all__ = ["RemovedVideo", "remove_objects"]

Mode = Literal["auto", "portable", "kernels"]

_BATCH = 8  # frame pairs per flow call, frames per LaMa call
_KEYFRAMES = 16  # most LaMa keyframes before the last per-frame pass
_LEFT = 0.01  # stop adding keyframes when no frame has more than this share of the largest hole unfilled
_CHECK = (1.0, 0.05)  # forward-backward check: |f + b| < 1 px + 5 % of the flow length (working pixels)


@dataclass(frozen=True)
class RemovedVideo:
    """Result of `remove_objects`, on the CPU (it grows with the video length).

    Attributes:
        frames: `[T, 3, H, W]` uint8 RGB at the input size, the objects removed.
        mask: `[T, H, W]` bool, the dilated object masks: the only pixels that changed.
        inpainted: `[T, H, W]` bool, the part of `mask` that no frame showed and LaMa filled (on a keyframe, or
            per frame); the rest of `mask` was copied from other frames along the flow.
        keyframes: The frames LaMa filled first and propagated from, in the order they were chosen.
    """

    frames: torch.Tensor
    mask: torch.Tensor
    inpainted: torch.Tensor
    keyframes: tuple[int, ...]

    __repr__ = short_repr


def remove_objects(  # noqa: PLR0913 - the video, the prompt kinds and the models
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
    masks: torch.Tensor | np.ndarray | None = None,
    *,
    text: str | Sequence[str] | None = None,
    boxes: torch.Tensor | np.ndarray | Sequence[Sequence[float]] | None = None,
    points: torch.Tensor | np.ndarray | Sequence[Sequence[float]] | None = None,
    dilate: int = 8,
    flow: str | FlowModel = "sea-raft-s",
    inpaint: str | RestorationModel = "big-lama",
    segmenter: str | PromptableSegmentationModel = "sam2.1-hiera-tiny",
    detector: str | DetectionModel = "grounding-dino-tiny",
    max_size: int | None = 960,
    mode: Mode = "auto",
    device: str | torch.device | None = None,
) -> RemovedVideo:
    """Remove objects from a video and fill in the background behind them.

    ```python
    from fastforks import restoration

    out = restoration.remove_objects("clip/frames", text="person")  # Grounding DINO + SAM 2 find the objects
    out = restoration.remove_objects(frames, boxes=[[120, 80, 260, 400]])  # SAM 2 tracks the frame-0 box
    out = restoration.remove_objects(frames, masks)  # [T, H, W] masks of your own (nonzero = remove)
    out.frames  # [T, 3, H, W] uint8
    ```

    Background that some frame shows is copied along the optical flow (sharp and stable over time); background no
    frame shows is made up by LaMa once on a keyframe and carried along like real background (so it does not
    flicker). Shadows and reflections of the object stay unless the masks cover them. The whole clip is held on
    the device: GPU memory grows with frames x pixels (about 50 MB per 854 x 480 frame, 260 MB per 1080p frame).

    Args:
        frames: The frames in time order (paths, PIL, numpy HWC, torch CHW; one size), a `[T, H, W, 3]` /
            `[T, 3, H, W]` batch or a folder of images (natural order).
        masks: `[T, H, W]` masks per frame (nonzero = remove), or one `[H, W]` mask of frame 0 that SAM 2 tracks
            through the video. None: give `text`, `boxes` or `points`.
        text: Classes to remove (`"person, dog"`): every instance, detected and tracked
            (`promptable_segmentation.segment_instances`).
        boxes: `[P, 4]` (or `[4]`) boxes `(x0, y0, x1, y1)` in pixels of frame 0, one object each, tracked by SAM 2.
        points: `[P, 2]` (or `[2]`) points `(x, y)` in pixels of frame 0, one object each, tracked by SAM 2.
        dilate: Pixels (of the input size) the masks grow by, so object edges and motion blur go too.
        flow: Optical flow model id or a loaded `FlowModel` (default SEA-RAFT S, BSD-3-Clause; `neuflow-v2`,
            Apache-2.0, is faster).
        inpaint: Inpainting model id or a loaded `RestorationModel` (default `big-lama`, Apache-2.0).
        segmenter: SAM 2 model id or a loaded model, for a frame-0 mask, `boxes`, `points` and `text`.
        detector: Detection model id or a loaded `DetectionModel`, for `text` (default Grounding DINO tiny).
        max_size: Longest side the frames are scaled down to for the flow (None: full size); the colours are copied
            at the input size.
        mode: Backend of the models loaded from ids.
        device: Device of the models loaded from ids (default: the best available).

    Returns:
        The `RemovedVideo`.

    Raises:
        InputError: No or several kinds of object prompt, masks of another size or count, a `text` that finds no
            object, a negative `dilate`, a video of fewer than 2 frames, or frames of different sizes.
    """
    from fastforks import flow as flow_task  # noqa: PLC0415 - the task modules, loaded when called
    from fastforks import restoration  # noqa: PLC0415
    from fastforks.depth._api import Clip  # noqa: PLC0415 - the frame loader of `DepthModel.video`
    from fastforks.flow.stabilize import _frames  # noqa: PLC0415

    prompts = {"masks": masks, "text": text, "boxes": boxes, "points": points}
    given = [(k, v) for k, v in prompts.items() if v is not None]
    if len(given) != 1:
        msg = f"remove_objects needs one of masks, text, boxes or points, got {[k for k, _ in given] or 'none'}"
        raise InputError(msg)
    if dilate < 0:
        msg = f"dilate must be >= 0 pixels, got {dilate}"
        raise InputError(msg)
    frames = _frames(frames)
    if len(frames) < 2:  # noqa: PLR2004
        msg = f"remove_objects needs a video of at least 2 frames, got {len(frames)}"
        raise InputError(msg)
    flow_model = flow_task.load(flow, mode=mode, device=device) if isinstance(flow, str) else flow
    dev = flow_model.device
    clip = Clip(frames, dev)
    t, _, h, w = clip.shape
    video = torch.cat([(clip[list(range(i, min(i + _BATCH, t)))] * 255).round().byte() for i in range(0, t, _BATCH)])
    hole = _masks(frames, given[0], (t, h, w), (segmenter, detector), mode=mode, device=dev)
    if dilate:
        hole = tf.max_pool2d(hole[:, None].float(), 2 * dilate + 1, 1, dilate)[:, 0] > 0
    lama = restoration.load(inpaint, mode=mode, device=dev) if isinstance(inpaint, str) else inpaint
    frames_out, inpainted, keys = _remove(video, hole, flow_model, lama, max_size)
    return RemovedVideo(frames_out.cpu(), hole.cpu(), inpainted.cpu(), keys)


def _masks(  # noqa: PLR0913 - the prompt, the models and where they run
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor,
    prompt: tuple[str, object],
    thw: tuple[int, int, int],
    models: tuple[str | PromptableSegmentationModel, str | DetectionModel],
    *,
    mode: Mode,
    device: torch.device,
) -> torch.Tensor:
    """The object masks `[T, H, W]` bool on `device` from one prompt `(kind, value)`."""
    from fastforks import promptable_segmentation as ps  # noqa: PLC0415 - only for prompts

    kind, value = prompt
    segmenter, detector = models
    shape = f"masks must be [T, H, W] = {list(thw)} (one per frame) or [H, W] of frame 0"
    if kind == "masks":
        m = torch.as_tensor(value)
        if tuple(m.shape) == thw:
            return m.to(device) != 0
        if tuple(m.shape) != thw[1:]:
            msg = f"{shape}, got {list(m.shape)}"
            raise InputError(msg)
    if kind == "text":
        names = cast("str | Sequence[str]", value)
        found = ps.segment_instances(frames, names, detector=detector, segmenter=segmenter, mode=mode, device=device)
        if not bool((found.labels > 0).any()):
            msg = f"remove_objects: text={names!r} found no object in any frame; try other class names or boxes"
            raise InputError(msg)
        return found.labels.to(device) > 0
    seg = ps.load(segmenter, mode=mode, device=device) if isinstance(segmenter, str) else segmenter
    if kind == "masks":
        res = seg.video(frames, input_masks=(torch.as_tensor(value) != 0)[None])
    elif kind == "boxes":
        res = seg.video(frames, input_boxes=torch.as_tensor(value, dtype=torch.float32).reshape(-1, 4))
    else:
        pts = torch.as_tensor(value, dtype=torch.float32).reshape(-1, 1, 2)
        res = seg.video(frames, input_points=pts, input_labels=torch.ones(len(pts), 1))
    out = res.masks
    return (out.any(1) if out.dim() == 4 else out).to(device)  # noqa: PLR2004 - [T, P, H, W]: any object


def _remove(
    video: torch.Tensor, hole: torch.Tensor, flow: FlowModel, lama: RestorationModel, max_size: int | None
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Fill `hole` `[T, H, W]` of `video` `[T, 3, H, W]` uint8: propagation, keyframe LaMa, a last LaMa pass."""
    t, _, h, w = video.shape
    video = video.clone()  # keyframes are filled in place
    s = 1.0 if max_size is None else min(1.0, max_size / max(h, w))
    size = (max(1, round(h * s)), max(1, round(w * s)))
    small = _resize(video, size)
    hole_s = tf.adaptive_max_pool2d(hole[:, None].float(), size)[:, 0] > 0 if size != (h, w) else hole
    fwd, bwd = _flows(flow, small, hole_s)
    known = ~hole  # full size; keyframes become known everywhere
    known_s = ~hole_s
    madeup = torch.zeros_like(hole)  # LaMa content (keyframes), so real background is preferred over it
    keys: list[int] = []
    largest = int(hole.sum((1, 2)).max())
    while True:
        fields = [_sweep(known_s, b, f, order) for b, f, order in ((bwd, fwd, 1), (fwd, bwd, -1))]
        full = [_upsample(*fld, size, (h, w)) for fld in fields]
        valid = [_sourced(src, xy, known) for src, xy, _ in full]
        left = hole & ~valid[0] & ~valid[1]
        chains = [(*f, v) for f, v in zip(full, valid, strict=True)]
        count = left.sum((1, 2))
        k = int(count.argmax())
        if not largest or int(count[k]) <= max(16, _LEFT * largest) or len(keys) >= _KEYFRAMES:
            break
        frame, made = _compose(video, madeup, hole, k, chains)
        filled = lama(frame[None].float() / 255, mask=left[k][None, None].float()).image.clamp(0, 1)
        video[k] = torch.where(left[k], (filled[0] * 255).round().byte(), frame)
        madeup[k] = made | left[k]
        known[k] = True
        known_s[k] = True
        small[k] = _resize(video[k : k + 1], size)[0]
        keys.append(k)
    out, inpainted = video.clone(), madeup.clone()
    for i in range(t):
        if i not in keys:
            out[i], inpainted[i] = _compose(video, madeup, hole, i, chains)
    rest = [i for i in range(t) if bool(left[i].any())]
    for j in range(0, len(rest), _BATCH):
        ids = rest[j : j + _BATCH]
        filled = lama(out[ids].float() / 255, mask=left[ids][:, None].float()).image.clamp(0, 1)
        out[ids] = torch.where(left[ids][:, None], (filled * 255).round().byte(), out[ids])
        inpainted[ids] |= left[ids]
    return out, inpainted, tuple(keys)


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """uint8 `[N, 3, H, W]` -> float32 `[N, 3, h, w]` in `[0, 1]`."""
    x = x.float() / 255
    if x.shape[-2:] == size:
        return x
    return tf.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)


def _flows(flow: FlowModel, small: torch.Tensor, hole: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward `[T - 1, 2, h, w]` (t -> t + 1) and backward (t + 1 -> t) flow, completed inside the holes."""
    t = len(small)
    fwd, bwd = [], []
    for i in range(0, t - 1, _BATCH):
        a, b = small[i : min(i + _BATCH, t - 1)], small[i + 1 : min(i + _BATCH, t - 1) + 1]
        both = flow(torch.cat((a, b)), torch.cat((b, a))).flow
        both = both[None] if both.dim() == 3 else both  # noqa: PLR2004
        fwd.append(both[: len(a)])
        bwd.append(both[len(a) :])
    return _complete(torch.cat(fwd), hole[:-1]), _complete(torch.cat(bwd), hole[1:])


def _complete(flow: torch.Tensor, hole: torch.Tensor) -> torch.Tensor:
    """Replace the flow inside `hole` by the surrounding flow (push-pull: masked averages over a pyramid)."""
    if not bool(hole.any()):
        return flow
    wt = (~hole)[:, None].float()
    levels = [(flow * wt, wt)]
    while min(levels[-1][1].shape[-2:]) > 1:
        v, c = levels[-1]
        levels.append((tf.avg_pool2d(v, 2, ceil_mode=True), tf.avg_pool2d(c, 2, ceil_mode=True)))
    est = levels[-1][0] / levels[-1][1].clamp(min=1e-6)
    for v, c in reversed(levels[:-1]):
        up = tf.interpolate(est, size=v.shape[-2:], mode="bilinear", align_corners=False)
        a = c.clamp(max=1)
        est = (v / c.clamp(min=1e-6)) * a + up * (1 - a)
    return torch.where(hole[:, None], est, flow)


def _sample(x: torch.Tensor, xy: torch.Tensor, mode: str) -> torch.Tensor:
    """`x` `[C, h, w]` at pixel positions `xy` `[2, h', w']` (pixel centres at integers; zeros outside)."""
    h, w = x.shape[-2:]
    g = torch.stack((xy[0] * 2 / max(w - 1, 1) - 1, xy[1] * 2 / max(h - 1, 1) - 1), -1)
    return tf.grid_sample(x[None], g[None], mode=mode, padding_mode="zeros", align_corners=True)[0]


def _sweep(
    known: torch.Tensor, to_prev: torch.Tensor, back: torch.Tensor, order: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Follow the flow chains in one time direction to the nearest frame where each pixel is known.

    `order=1`: from earlier frames (`to_prev[t - 1]` maps frame t to t - 1, `back[t - 1]` the reverse); `order=-1`:
    from later frames. Returns the source frame `[T, h, w]` long (-1: none), the source position `[T, 2, h, w]` and the
    hops `[T, h, w]`.
    """
    t, h, w = known.shape
    dev = known.device
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    grid = torch.stack((xx, yy)).float()
    src = torch.full((t, h, w), -1, dtype=torch.long, device=dev)
    xy = grid.expand(t, 2, h, w).clone()
    hops = torch.zeros(t, h, w, device=dev)
    steps = range(t) if order == 1 else range(t - 1, -1, -1)
    prev = None
    for i in steps:
        src[i] = torch.where(known[i], i, -1)
        if prev is not None:
            f = to_prev[min(i, prev)]  # frame i -> frame prev
            q = grid + f
            b = _sample(back[min(i, prev)], q, "bilinear")  # frame prev -> frame i, at q
            err = (f + b).norm(dim=0)
            ok = err < _CHECK[0] + _CHECK[1] * (f.norm(dim=0) + b.norm(dim=0))
            ok &= (q[0] >= 0) & (q[0] <= w - 1) & (q[1] >= 0) & (q[1] <= h - 1)
            near = _sample(src[prev][None].float(), q, "nearest")[0].long()
            lin = _sample(src[prev][None].float(), q, "bilinear")[0]
            whole = (lin - near.float()).abs() < 1e-4  # noqa: PLR2004 - all four neighbours share the source
            pos = torch.where(whole, _sample(xy[prev], q, "bilinear"), _sample(xy[prev], q, "nearest"))
            take = ~known[i] & ok & (near >= 0)
            src[i] = torch.where(take, near, src[i])
            xy[i] = torch.where(take, pos, xy[i])
            hops[i] = torch.where(take, _sample(hops[prev][None], q, "nearest")[0] + 1, 0.0)
        prev = i
    return src, xy, hops


def _upsample(
    src: torch.Tensor, xy: torch.Tensor, hops: torch.Tensor, size: tuple[int, int], full: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The chain fields at the input size (positions in input pixels)."""
    if size == full:
        return src, xy, hops
    (h, w), (fh, fw) = size, full
    near = tf.interpolate(src[:, None].float(), size=full, mode="nearest")
    lin = tf.interpolate(src[:, None].float(), size=full, mode="bilinear", align_corners=False)
    hops = tf.interpolate(hops[:, None], size=full, mode="nearest")[:, 0]
    # offsets to the own pixel are smooth within one source frame (bilinear), not across sources (nearest)
    yy, xx = torch.meshgrid(torch.arange(h, device=xy.device), torch.arange(w, device=xy.device), indexing="ij")
    rel = xy - torch.stack((xx, yy)).float()
    rel = torch.where(
        (lin - near).abs() < 1e-4,  # noqa: PLR2004
        tf.interpolate(rel, size=full, mode="bilinear", align_corners=False),
        tf.interpolate(rel, size=full, mode="nearest"),
    )
    src = near[:, 0].long()
    rel = rel * torch.tensor([fw / w, fh / h], device=xy.device)[:, None, None]
    fy, fx = torch.meshgrid(torch.arange(fh, device=xy.device), torch.arange(fw, device=xy.device), indexing="ij")
    return src, torch.stack((fx, fy)).float() + rel, hops


def _sourced(src: torch.Tensor, xy: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Pixels whose source position lies on known pixels of the source frame (all four bilinear neighbours)."""
    out = torch.zeros_like(known)
    for i in range(len(src)):
        for j in src[i][src[i] >= 0].unique().tolist():
            cover = _sample(known[j][None].float(), xy[i], "bilinear")[0] > 1 - 1e-4
            out[i] |= (src[i] == j) & cover
    return out


def _compose(
    video: torch.Tensor,
    madeup: torch.Tensor,
    hole: torch.Tensor,
    i: int,
    chains: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame `i` `[3, H, W]` uint8 with its hole filled from both directions, and its pixels with only LaMa content.

    `chains`: per direction the source frame, position, hops and validity. Contributions are weighted by 1 / hops;
    real background, where a direction has it, wins over LaMa content (`madeup`) of a keyframe.
    """
    acc = torch.zeros(2, 3, *video.shape[-2:], device=video.device)  # real, made up
    wsum = torch.zeros(2, *video.shape[-2:], device=video.device)
    for src, xy, hops, ok in chains:
        sel = ok[i] & hole[i]
        for j in src[i][sel].unique().tolist():
            wt = (sel & (src[i] == j)) / hops[i].clamp(min=1)
            colour = _sample(video[j].float(), xy[i], "bilinear")
            fake = _sample(madeup[j][None].float(), xy[i], "bilinear")[0] > 0
            for n, part in enumerate((~fake, fake)):
                acc[n] += colour * wt * part
                wsum[n] += wt * part
    real = wsum[0] > 0
    total = torch.where(real, wsum[0], wsum[1])
    filled = (torch.where(real, acc[0], acc[1]) / total.clamp(min=1e-6)).round().clamp(0, 255).byte()
    return torch.where(hole[i] & (total > 0), filled, video[i]), hole[i] & ~real & (wsum[1] > 0)
