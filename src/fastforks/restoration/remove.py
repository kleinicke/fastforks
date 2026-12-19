"""Video object removal: masks (or a prompt) -> the objects removed, filled with the background other frames show.

Steps: the object masks (given per frame, or tracked by SAM 2 from a frame-0 mask / points / boxes, or found by a
text prompt) are dilated -> bidirectional optical flow (`sea-raft-s`) between consecutive frames, completed inside
the holes from the surrounding background flow -> every hole pixel follows the flow chain to the nearest earlier and
later frame where that point is visible (a forward-backward check at every hop; the source position is carried
along, so the colour is sampled once, not resampled at every hop) -> both directions are blended by their distance
in frames -> what no frame shows is filled by LaMa on a keyframe (the frame with the most such pixels) and
propagated from there like background, repeated until little is left; a last LaMa pass fills the rest per frame.
Pixels outside the dilated masks are never changed. Plain PyTorch on the flow model's device; the clip stays on the
CPU and each step moves only the frames it reads, through pinned memory and without waiting for the device (a
pageable copy per frame would empty the launch queue every time).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks._core.sampling import grid_sample
from fastforks._core.upload import to_device

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.detection._api import DetectionModel
    from fastforks.flow._api import FlowModel
    from fastforks.promptable_segmentation._api import PromptableSegmentationModel
    from fastforks.restoration._api import RestorationModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["RemovedVideo", "remove_objects"]

Mode = Literal["auto", "portable", "kernels"]

_BATCH = 8  # frame pairs per flow call, frames per LaMa call
_KEYFRAMES = 16  # most LaMa keyframes before the last per-frame pass
_LEFT = 0.01  # stop adding keyframes when no frame has more than this share of the largest hole unfilled
_CHECK = (1.0, 0.05)  # forward-backward check: |f + b| < 1 px + 5 % of the flow length (working pixels)
_AHEAD = 16  # device -> host copies in flight before the oldest is waited for
_CACHED = 8  # frames per device cache (known pixels, source frames)


@dataclass(frozen=True)
class RemovedVideo:
    """Result of `remove_objects`, on the CPU (it grows with the video length).

    NumPy arrays instead of tensors with `fastforks.set_outputs("numpy")`.

    Attributes:
        frames: `[T, 3, H, W]` uint8 RGB at the input size, the objects removed.
        mask: `[T, H, W]` bool, the dilated object masks: the only pixels that changed.
        inpainted: `[T, H, W]` bool, the part of `mask` that no frame showed and LaMa filled (on a keyframe, or
            per frame); the rest of `mask` was copied from other frames along the flow.
        keyframes: The frames LaMa filled first and propagated from, in the order they were chosen.
    """

    frames: torch.Tensor | np.ndarray
    mask: torch.Tensor | np.ndarray
    inpainted: torch.Tensor | np.ndarray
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
    progress: Callable[[int, int], None] | None = None,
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
    flicker). Shadows and reflections of the object stay unless the masks cover them. The clip is held on the CPU
    (host memory grows with frames x pixels: about 30 MB per 854 x 480 frame, 70 MB per 1080p frame); the device
    holds only the frames of the current step, so its memory does not grow with the clip length. Time grows with
    frames x keyframes (each keyframe propagates once through the clip).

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
        progress: Called as `progress(done, total)` after each step (a frame SAM 2 or the detector read, a flow
            pair, a propagated or filled frame); `total` grows by one propagation pass per keyframe. An exception
            raised in it stops the removal.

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
    lama = None
    if getattr(flow_model, "_arrays", False):  # MLX models from a warm conversion cache: the NumPy version
        lama = restoration.load(inpaint, mode=mode, device=device) if isinstance(inpaint, str) else inpaint
        if getattr(lama, "_arrays", False):
            return _remove_host(
                frames, given[0], dilate, (flow_model, lama), max_size, (segmenter, detector, mode, device), progress
            )
    dev = flow_model.device
    clip = Clip(frames, dev)
    t, _, h, w = clip.shape
    batches = [list(range(i, min(i + _BATCH, t))) for i in range(0, t, _BATCH)]
    video = torch.cat([(clip[ids] * 255).round().byte().cpu() for ids in batches])
    tick = _Progress(progress, 4 * t - 1)  # flow pairs, two sweeps, the composed frames; keyframes add a sweep each
    hole = _masks(frames, given[0], (t, h, w), (segmenter, detector), mode=mode, device=dev, tick=tick)
    if dilate:
        k = 2 * dilate + 1
        hole = torch.cat(
            [(tf.max_pool2d(to_device(hole[ids, None], dev).float(), k, 1, dilate)[:, 0] > 0).cpu() for ids in batches]
        )
    if lama is None:
        lama = restoration.load(inpaint, mode=mode, device=dev) if isinstance(inpaint, str) else inpaint
    frames_out, inpainted, keys = _remove(video, hole, (flow_model, lama), max_size, tick)
    out = RemovedVideo(frames_out, hole, inpainted, keys)
    if arrays.get_outputs() == "numpy":
        return RemovedVideo(*(arrays.to_numpy(x) for x in (out.frames, out.mask, out.inpainted)), keys)
    return out


def _remove_host(  # noqa: PLR0913, PLR0917 - the video, the prompt, the models, where
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor,
    prompt: tuple[str, object],
    dilate: int,
    models: tuple[FlowModel, RestorationModel],
    max_size: int | None,
    prompts: tuple[str | PromptableSegmentationModel, str | DetectionModel, Mode, str | torch.device | None],
    progress: Callable[[int, int], None] | None,
) -> RemovedVideo:
    """`remove_objects` with array runners: NumPy throughout (`remove_host.py`); torch only for torch outputs."""
    from fastforks.depth._api import Clip  # noqa: PLC0415 - the frame loader of `DepthModel.video`
    from fastforks.restoration import remove_host as host  # noqa: PLC0415

    segmenter, detector, mode, device = prompts
    clip = Clip(frames, arrays.HOST)  # ty: ignore[invalid-argument-type] - the host stands in for the device
    t, _, h, w = clip.shape
    batches = [list(range(i, min(i + _BATCH, t))) for i in range(0, t, _BATCH)]
    video = np.concatenate([np.rint(np.asarray(clip[ids]) * np.float32(255)).astype(np.uint8) for ids in batches])
    tick = _Progress(progress, 4 * t - 1)  # flow pairs, two sweeps, the composed frames; keyframes add a sweep each
    hole = _masks_host(frames, prompt, (t, h, w), (segmenter, detector), mode=mode, device=device, tick=tick)
    if dilate:
        hole = host.dilate(hole, dilate)
    out, inpainted, keys = host.remove(video, hole, models, max_size, tick)
    if arrays.get_outputs() == "numpy":
        return RemovedVideo(out, hole, inpainted, keys)
    return RemovedVideo(*(arrays.to_torch(x) for x in (out, hole, inpainted)), keys)


def _masks(  # noqa: PLR0913 - the prompt, the models and where they run
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor,
    prompt: tuple[str, object],
    thw: tuple[int, int, int],
    models: tuple[str | PromptableSegmentationModel, str | DetectionModel],
    *,
    mode: Mode,
    device: torch.device,
    tick: _Progress,
) -> torch.Tensor:
    """The object masks `[T, H, W]` bool on the CPU from one prompt `(kind, value)` (the models run on `device`).

    SAM 2 and the detector add their frames to `tick` (one step per frame read), so a raising callback stops them.
    """
    from fastforks import promptable_segmentation as ps  # noqa: PLC0415 - only for prompts

    kind, value = prompt
    segmenter, detector = models
    shape = f"masks must be [T, H, W] = {list(thw)} (one per frame) or [H, W] of frame 0"
    if kind == "masks":
        m = torch.as_tensor(value)
        if tuple(m.shape) == thw:
            return m.cpu() != 0
        if tuple(m.shape) != thw[1:]:
            msg = f"{shape}, got {list(m.shape)}"
            raise InputError(msg)
    if kind == "text":
        names = cast("str | Sequence[str]", value)
        tick.total += 2 * thw[0]
        base = tick.done
        found = ps.segment_instances(
            frames,
            names,
            detector=detector,
            segmenter=segmenter,
            mode=mode,
            device=device,
            progress=lambda done, _: tick(base + done - tick.done),
        )
        if not bool((found.labels > 0).any()):
            msg = f"remove_objects: text={names!r} found no object in any frame; try other class names or boxes"
            raise InputError(msg)
        return torch.as_tensor(found.labels) > 0  # on the CPU; NumPy with `set_outputs("numpy")`
    seg = ps.load(segmenter, mode=mode, device=device) if isinstance(segmenter, str) else segmenter
    tick.total += thw[0]
    frames = cast("Sequence[ImageLike]", _Reads(frames, tick))
    if kind == "masks":
        res = seg.video(frames, input_masks=(torch.as_tensor(value) != 0)[None])
    elif kind == "boxes":
        res = seg.video(frames, input_boxes=torch.as_tensor(value, dtype=torch.float32).reshape(-1, 4))
    else:
        pts = torch.as_tensor(value, dtype=torch.float32).reshape(-1, 1, 2)
        res = seg.video(frames, input_points=pts, input_labels=torch.ones(len(pts), 1))
    out = torch.as_tensor(res.masks)  # an array under `fastforks.set_outputs("numpy")`
    return (out.any(1) if out.dim() == 4 else out).cpu()  # noqa: PLR2004 - [T, P, H, W]: any object


def _masks_host(  # noqa: PLR0913 - the prompt, the models and where they run
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor,
    prompt: tuple[str, object],
    thw: tuple[int, int, int],
    models: tuple[str | PromptableSegmentationModel, str | DetectionModel],
    *,
    mode: Mode,
    device: str | torch.device | None,
    tick: _Progress,
) -> np.ndarray:
    """`_masks` as a `[T, H, W]` bool NumPy array (nothing here makes a tensor)."""
    from fastforks import promptable_segmentation as ps  # noqa: PLC0415 - only for prompts

    kind, value = prompt
    segmenter, detector = models
    shape = f"masks must be [T, H, W] = {list(thw)} (one per frame) or [H, W] of frame 0"
    m = np.zeros(0)
    if kind == "masks":
        m = arrays.to_numpy(value) if arrays.is_tensor(value) else np.asarray(value)
        if tuple(m.shape) == thw:
            return m != 0
        if tuple(m.shape) != thw[1:]:
            msg = f"{shape}, got {list(m.shape)}"
            raise InputError(msg)
    if kind == "text":
        names = cast("str | Sequence[str]", value)
        tick.total += 2 * thw[0]
        base = tick.done
        before = arrays.set_outputs("numpy")  # the labels are read as arrays here
        try:
            found = ps.segment_instances(
                frames,
                names,
                detector=detector,
                segmenter=segmenter,
                mode=mode,
                device=device,
                progress=lambda done, _: tick(base + done - tick.done),
            )
        finally:
            arrays.set_outputs(before)
        labels = arrays.to_numpy(found.labels)
        if not bool((labels > 0).any()):
            msg = f"remove_objects: text={names!r} found no object in any frame; try other class names or boxes"
            raise InputError(msg)
        return labels > 0
    seg = ps.load(segmenter, mode=mode, device=device) if isinstance(segmenter, str) else segmenter
    tick.total += thw[0]
    frames = cast("Sequence[ImageLike]", _Reads(frames, tick))
    before = arrays.set_outputs("numpy")
    try:
        if kind == "masks":
            res = seg.video(frames, input_masks=(m != 0)[None])
        elif kind == "boxes":
            res = seg.video(frames, input_boxes=np.asarray(value, np.float32).reshape(-1, 4))
        else:
            pts = np.asarray(value, np.float32).reshape(-1, 1, 2)
            res = seg.video(frames, input_points=pts, input_labels=np.ones((len(pts), 1), np.float32))
    finally:
        arrays.set_outputs(before)
    out = arrays.to_numpy(res.masks)
    return out.any(1) if out.ndim == 4 else out  # noqa: PLR2004 - [T, P, H, W]: any object


def _remove(
    video: torch.Tensor,
    hole: torch.Tensor,
    models: tuple[FlowModel, RestorationModel],
    max_size: int | None,
    tick: _Progress,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Fill `hole` `[T, H, W]` of `video` `[T, 3, H, W]` uint8: propagation, keyframe LaMa, a last LaMa pass.

    Everything per frame lives on the CPU; each step moves the frames it reads to the flow model's device, so the
    device memory does not grow with the clip length.
    """
    flow, lama = models
    t, _, h, w = video.shape
    dev = flow.device
    video = video.clone()  # keyframes are filled in place
    s = 1.0 if max_size is None else min(1.0, max_size / max(h, w))
    size = (max(1, round(h * s)), max(1, round(w * s)))
    host = _ToHost()
    hole_s = hole if size == (h, w) else _pooled(hole, size, dev, host)
    chains = _Chains(hole, hole_s, _flows(flow, video, hole_s, size, tick=tick, host=host), tick, (dev, host))
    madeup: dict[int, torch.Tensor] = {}  # LaMa content of the keyframes, so real background is preferred over it
    pixels, fakes = _Cache(video.__getitem__, dev), _Cache(madeup.__getitem__, dev)

    def compose(i: int) -> tuple[torch.Tensor, torch.Tensor]:
        made = lambda j: fakes(j) if j in madeup else None  # noqa: E731
        return _compose(i, chains.at(i), to_device(hole[i], dev), pixels, made)

    largest = int(hole.sum((1, 2)).max())
    while True:
        count = chains.left.cpu()  # per frame: hole pixels no direction sources
        k = int(count.argmax())
        if not largest or int(count[k]) <= max(16, _LEFT * largest) or len(chains.keys) >= _KEYFRAMES:
            break
        frame, made = compose(k)
        pixels.clear()  # before LaMa; frame k changes
        lk = to_device(chains.left_of(k), dev)
        filled = lama(frame[None].float() / 255, mask=lk[None, None].float()).image.clamp(0, 1)
        video[k] = torch.where(lk, (filled[0] * 255).round().byte(), frame).cpu()
        madeup[k] = (made | lk).cpu()
        chains.add_key(k)
    out, inpainted = video.clone(), torch.zeros_like(hole)
    for i in range(t):
        if i in madeup:
            inpainted[i] = madeup[i]
        else:
            frame, made = compose(i)
            host.put(out[i], frame)
            host.put(inpainted[i], made)
        tick()
    host.flush()
    pixels.clear()
    fakes.clear()
    rest = [i for i in range(t) if int(count[i])]
    for j in range(0, len(rest), _BATCH):
        ids = rest[j : j + _BATCH]
        left = torch.stack([chains.left_of(i) for i in ids])
        x, m = to_device(out[ids], dev), to_device(left, dev)
        filled = lama(x.float() / 255, mask=m[:, None].float()).image.clamp(0, 1)
        out[ids] = torch.where(m[:, None], (filled * 255).round().byte(), x).cpu()
        inpainted[ids] |= left
    free = getattr(torch._C, "_host_emptyCache", None)  # noqa: SLF001 - no public call frees cached pinned memory
    if dev.type == "cuda" and free is not None:  # the staging blocks of the copies (all done)
        free()
    return out, inpainted, tuple(chains.keys)


def _pooled(hole: torch.Tensor, size: tuple[int, int], dev: torch.device, host: _ToHost) -> torch.Tensor:
    """`hole` `[T, H, W]` at the working `size`: a pixel is hole if any input pixel it covers is (on the CPU)."""
    out = torch.empty(len(hole), *size, dtype=torch.bool)
    for i in range(0, len(hole), _BATCH):
        pooled = tf.adaptive_max_pool2d(to_device(hole[i : i + _BATCH, None], dev).float(), size)
        host.put(out[i : i + _BATCH], pooled[:, 0] > 0)
    host.flush()
    return out


class _ToHost:
    """Device -> host copies that do not wait for the device.

    Staged in pinned memory and written to their CPU targets when done, at the latest by `wait` or `flush`. Without
    CUDA they are plain copies.
    """

    def __init__(self) -> None:
        self.queue: deque[tuple[torch.cuda.Event, torch.Tensor, torch.Tensor]] = deque()

    def put(self, dst: torch.Tensor, x: torch.Tensor) -> None:
        """`dst.copy_(x)` for a CPU `dst`, done by the next `wait(dst)` or `flush()`."""
        if x.device.type != "cuda":
            dst.copy_(x)
            return
        buf = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
        buf.copy_(x, non_blocking=True)
        done = torch.cuda.Event()
        done.record(torch.cuda.current_stream(x.device))
        self.queue.append((done, dst, buf))
        while self.queue and (len(self.queue) > _AHEAD or self.queue[0][0].query()):
            self._pop()

    def wait(self, dst: torch.Tensor) -> torch.Tensor:
        """`dst`, its copy done."""
        while any(q[1] is dst for q in self.queue):
            self._pop()
        return dst

    def flush(self) -> None:
        while self.queue:
            self._pop()

    def _pop(self) -> None:
        done, dst, buf = self.queue.popleft()
        done.synchronize()
        dst.copy_(buf)


class _Cache:
    """The last `_CACHED` frames `get(j)` (on the CPU) returned, on the device."""

    def __init__(self, get: Callable[[int], torch.Tensor], dev: torch.device) -> None:
        self.get, self.dev, self.frames = get, dev, dict[int, torch.Tensor]()

    def __call__(self, j: int) -> torch.Tensor:
        x = self.frames.pop(j, None)
        if x is None:
            x = to_device(self.get(j), self.dev)
            if len(self.frames) >= _CACHED:
                del self.frames[next(iter(self.frames))]  # the least recently used
        self.frames[j] = x
        return x

    def clear(self) -> None:
        self.frames.clear()


class _Chains:
    """The flow chains of both time directions (working size) and their validity (input size), on the CPU.

    Direction 0 follows the chains to earlier frames, 1 to later ones. Per direction and frame: the source frame
    (-1: none), the source position, the hops, `valid`: the source position lies on known pixels, and `ids`: the
    source frames of its valid hole pixels. `left` (on the device): per frame the hole pixels neither direction sources.
    """

    def __init__(
        self,
        hole: torch.Tensor,
        hole_s: torch.Tensor,
        flows: tuple[torch.Tensor, torch.Tensor],
        tick: _Progress,
        to: tuple[torch.device, _ToHost],
    ) -> None:
        t, h, w = hole.shape
        self.hole, self.hole_s, self.flows, self.tick, (self.dev, self.host) = hole, hole_s, flows, tick, to
        self.size, self.full = (hole_s.shape[1], hole_s.shape[2]), (h, w)
        self.keys: list[int] = []  # known everywhere
        self.fields = [
            (torch.empty(t, *self.size, dtype=torch.int32), torch.empty(t, 2, *self.size), torch.empty(t, *self.size))
            for _ in range(2)
        ]
        self.valid = torch.zeros(2, t, h, w, dtype=torch.bool)
        self.ids: list[list[list[int]]] = [[[] for _ in range(t)] for _ in range(2)]
        self.left = torch.zeros(t, dtype=torch.int64, device=self.dev)
        self.known_dev = _Cache(self.known, self.dev)
        self.sweep(0, 0)
        self.sweep(1, t - 1)

    def known(self, j: int) -> torch.Tensor:
        """Known pixels of frame j at the input size."""
        return torch.ones_like(self.hole[j]) if j in self.keys else ~self.hole[j]

    def known_s(self, j: int) -> torch.Tensor:
        """Known pixels of frame j at the working size."""
        return torch.ones_like(self.hole_s[j]) if j in self.keys else ~self.hole_s[j]

    def sweep(self, d: int, start: int) -> None:
        """Follow direction d from frame `start` on (the first frame, or a keyframe: the chains end there).

        Frame i's validity is computed after frame i + 1 is queued: the source frames it samples are read on the host
        a step late, so the device never waits for the host.
        """
        fwd, bwd = self.flows
        to_prev, back, order = ((bwd, fwd, 1), (fwd, bwd, -1))[d]
        t = len(self.hole)
        uses = torch.zeros(t, t + 1, dtype=torch.bool, device=self.dev)  # the source frames (+ 1) of the hole pixels
        swept, late = [], None
        for i, src, xy, hops in _sweep(self.known_s, to_prev, back, order, start=start, dev=self.dev):
            for dst, x in zip(self.fields[d], (src.int(), xy, hops), strict=True):
                self.host.put(dst[i], x)
            seen = torch.empty(t + 1, dtype=torch.bool)
            self.host.put(seen, _present(src, t))
            if late is not None:
                self._valid(d, late, uses)
            late, swept = (i, src, xy, hops, seen), [*swept, i]
        if late is not None:
            self._valid(d, late, uses)
        self.host.flush()
        self.known_dev.clear()
        rows = uses.cpu()
        for i in swept:
            self.ids[d][i] = rows[i, 1:].nonzero()[:, 0].tolist()

    def _valid(
        self, d: int, late: tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], uses: torch.Tensor
    ) -> None:
        """`valid[d, i]`, its source frames `uses[i]` and `left[i]`.

        `late`: frame i, its chains (working size) and the source frames in them (`_present`, read on the host).
        """
        i, src, xy, hops, seen = late
        fsrc, fxy, _ = _upsample(src, xy, hops, self.size, self.full)
        ids = self.host.wait(seen)[1:].nonzero()[:, 0].tolist()
        ok = _sourced(fsrc, fxy, self.known_dev, ids)
        hi = to_device(self.hole[i], self.dev)
        uses[i] = _present(torch.where(ok & hi, fsrc, -1), len(self.hole))
        self.left[i] = (hi & ~ok & ~to_device(self.valid[1 - d, i], self.dev)).sum()
        self.host.put(self.valid[d, i], ok)
        self.tick()

    def add_key(self, k: int) -> None:
        """Frame k is known everywhere now: the chains before it (direction 1) and after it (direction 0) change."""
        self.keys.append(k)
        self.tick.total += len(self.hole) + 1
        self.sweep(0, k)
        self.sweep(1, k)

    def left_of(self, i: int) -> torch.Tensor:
        """The hole pixels of frame i that neither direction sources, on the CPU."""
        return self.hole[i] & ~self.valid[0, i] & ~self.valid[1, i]

    def at(self, i: int) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]]:
        """Frame i at the input size, on the device, per direction.

        The source frame, position, hops, validity and the source frames of the valid hole pixels.
        """
        out = []
        for d, (src, xy, hops) in enumerate(self.fields):
            up = _upsample(
                to_device(src[i], self.dev).long(),
                to_device(xy[i], self.dev),
                to_device(hops[i], self.dev),
                self.size,
                self.full,
            )
            out.append((*up, to_device(self.valid[d, i], self.dev), self.ids[d][i]))
        return out


class _Reads:
    """`frames`, one `tick` per frame read (SAM 2 reads each frame once, as it tracks)."""

    def __init__(self, frames: Sequence[ImageLike] | np.ndarray | torch.Tensor, tick: _Progress) -> None:
        self.frames, self.tick = frames, tick

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, t: int) -> ImageLike:
        x = self.frames[t]
        self.tick()
        return x


class _Progress:
    """`progress(done, total)` after each step (no-op without a callback); `total` grows with the keyframes."""

    def __init__(self, fn: Callable[[int, int], None] | None, total: int) -> None:
        self.fn, self.done, self.total = fn, 0, total

    def __call__(self, n: int = 1) -> None:
        self.done += n
        if self.fn is not None:
            self.fn(self.done, self.total)


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """uint8 `[N, 3, H, W]` -> float32 `[N, 3, h, w]` in `[0, 1]`."""
    x = x.float() / 255
    if x.shape[-2:] == size:
        return x
    return tf.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False).clamp(0, 1)


def _flows(  # noqa: PLR0913 - the model, the clip, its holes, the working size, the progress and the copies
    flow: FlowModel, video: torch.Tensor, hole: torch.Tensor, size: tuple[int, int], *, tick: _Progress, host: _ToHost
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward `[T - 1, 2, h, w]` (t -> t + 1) and backward (t + 1 -> t) flow at `size`, completed inside the holes.

    `video` `[T, 3, H, W]` uint8 and `hole` `[T, h, w]` on the CPU; `_BATCH` pairs at a time on the flow device, the
    flows back on the CPU.
    """
    t, dev = len(video), flow.device
    out: list[torch.Tensor] = []
    for i in range(0, t - 1, _BATCH):
        n = min(i + _BATCH, t - 1) - i
        small = _resize(to_device(video[i : i + n + 1], dev), size)
        a, b = small[:-1], small[1:]
        both = flow(torch.cat((a, b)), torch.cat((b, a))).flow
        both = both[None] if both.dim() == 3 else both  # noqa: PLR2004
        if not out:
            out = [torch.empty(t - 1, *both.shape[1:], dtype=both.dtype) for _ in range(2)]
        host.put(out[0][i : i + n], _complete(both[:n], hole[i : i + n], dev))
        host.put(out[1][i : i + n], _complete(both[n:], hole[i + 1 : i + n + 1], dev))
        tick(n)
    host.flush()
    return out[0], out[1]


def _complete(flow: torch.Tensor, hole: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Replace the flow inside `hole` (CPU) by the surrounding flow (push-pull: masked averages over a pyramid)."""
    if not bool(hole.any()):
        return flow
    hole = to_device(hole, dev)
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
    return grid_sample(x[None], g[None], mode=mode, padding_mode="zeros", align_corners=True)[0]


def _sweep(  # noqa: PLR0913 - the known pixels, both flows, the direction and the start
    known: Callable[[int], torch.Tensor],
    to_prev: torch.Tensor,
    back: torch.Tensor,
    order: int,
    *,
    start: int,
    dev: torch.device,
) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Follow the flow chains in one time direction to the nearest frame where each pixel is known.

    `order=1`: from earlier frames (`to_prev[t - 1]` maps frame t to t - 1, `back[t - 1]` the reverse), frames `start`
    to the end; `order=-1`: from later frames, `start` down to 0. Frame `start` must be the first frame or known
    everywhere (the chains end there). `known(i)` and the flows are on the CPU; yields `(i, source, position, hops)`
    of frame i on `dev`: the source frame `[h, w]` (-1: none), the source position `[2, h, w]` and the hops `[h, w]`.
    """
    t, (h, w) = len(to_prev) + 1, to_prev.shape[-2:]
    yy, xx = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    grid = torch.stack((xx, yy)).float()
    steps = range(start, t) if order == 1 else range(start, -1, -1)
    prev = None
    for i in steps:
        kn = to_device(known(i), dev)
        src = torch.where(kn, i, -1)
        xy = grid.clone()
        hops = torch.zeros(h, w, device=dev)
        if prev is not None:
            p, psrc, pxy, phops = prev
            f = to_device(to_prev[min(i, p)], dev)  # frame i -> frame prev
            q = grid + f
            b = _sample(to_device(back[min(i, p)], dev), q, "bilinear")  # frame prev -> frame i, at q
            err = (f + b).norm(dim=0)
            ok = err < _CHECK[0] + _CHECK[1] * (f.norm(dim=0) + b.norm(dim=0))
            ok &= (q[0] >= 0) & (q[0] <= w - 1) & (q[1] >= 0) & (q[1] <= h - 1)
            near = _sample(psrc[None].float(), q, "nearest")[0].long()
            lin = _sample(psrc[None].float(), q, "bilinear")[0]
            whole = (lin - near.float()).abs() < 1e-4  # noqa: PLR2004 - all four neighbours share the source
            pos = torch.where(whole, _sample(pxy, q, "bilinear"), _sample(pxy, q, "nearest"))
            take = ~kn & ok & (near >= 0)
            src = torch.where(take, near, src)
            xy = torch.where(take, pos, xy)
            hops = torch.where(take, _sample(phops[None], q, "nearest")[0] + 1, 0.0)
        prev = (i, src, xy, hops)
        yield i, src, xy, hops


def _upsample(
    src: torch.Tensor, xy: torch.Tensor, hops: torch.Tensor, size: tuple[int, int], full: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The chain fields of one frame (`[h, w]`, `[2, h, w]`, `[h, w]`) at the input size (positions in input pixels)."""
    if size == full:
        return src, xy, hops
    (h, w), (fh, fw) = size, full
    near = tf.interpolate(src[None, None].float(), size=full, mode="nearest")[0]
    lin = tf.interpolate(src[None, None].float(), size=full, mode="bilinear", align_corners=False)[0]
    hops = tf.interpolate(hops[None, None], size=full, mode="nearest")[0, 0]
    # offsets to the own pixel are smooth within one source frame (bilinear), not across sources (nearest)
    yy, xx = torch.meshgrid(torch.arange(h, device=xy.device), torch.arange(w, device=xy.device), indexing="ij")
    rel = (xy - torch.stack((xx, yy)).float())[None]
    rel = torch.where(
        (lin - near).abs() < 1e-4,  # noqa: PLR2004
        tf.interpolate(rel, size=full, mode="bilinear", align_corners=False)[0],
        tf.interpolate(rel, size=full, mode="nearest")[0],
    )
    src = near[0].long()
    rel = rel * torch.tensor([fw / w, fh / h], device=xy.device)[:, None, None]
    fy, fx = torch.meshgrid(torch.arange(fh, device=xy.device), torch.arange(fw, device=xy.device), indexing="ij")
    return src, torch.stack((fx, fy)).float() + rel, hops


def _present(x: torch.Tensor, n: int) -> torch.Tensor:
    """`[n + 1]` bool: which of the values -1 .. n - 1 occur in the int tensor `x` (value v at v + 1), no host sync."""
    return torch.zeros(n + 1, dtype=torch.bool, device=x.device).index_fill_(0, (x + 1).flatten(), value=True)


def _sourced(src: torch.Tensor, xy: torch.Tensor, known: Callable[[int], torch.Tensor], ids: list[int]) -> torch.Tensor:
    """Pixels of one frame whose source position lies on known pixels of the source frame (all four neighbours).

    `known(j)`: the known pixels of frame j, on the device; `ids`: the source frames in `src` (sorted).
    """
    out = torch.zeros(src.shape, dtype=torch.bool, device=src.device)
    for j in ids:
        cover = _sample(known(j)[None].float(), xy, "bilinear")[0] > 1 - 1e-4
        out |= (src == j) & cover
    return out


def _compose(
    i: int,
    chains: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]],
    hi: torch.Tensor,
    frame: Callable[[int], torch.Tensor],
    madeup: Callable[[int], torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frame `i` `[3, H, W]` uint8, its hole `hi` filled from both directions, and its pixels with only LaMa content.

    `chains`: per direction the source frame, position, hops, validity and source frames of the valid hole pixels of
    frame i (`_Chains.at`); `frame(j)` frame j and `madeup(j)` its LaMa pixels (None: real background everywhere),
    on the device the result is on (as `hi`). Contributions are weighted by 1 / hops; real background, where a
    direction has it, wins over LaMa content of a keyframe.
    """
    dev = hi.device
    acc = torch.zeros(2, 3, *hi.shape, device=dev)  # real, made up
    wsum = torch.zeros(2, *hi.shape, device=dev)
    for src, xy, hops, ok, ids in chains:
        sel = ok & hi
        for j in ids:
            wt = (sel & (src == j)) / hops.clamp(min=1)
            colour = _sample(frame(j).float(), xy, "bilinear")
            made = madeup(j)
            fake = torch.zeros_like(hi) if made is None else _sample(made[None].float(), xy, "bilinear")[0] > 0
            for n, part in enumerate((~fake, fake)):
                acc[n] += colour * wt * part
                wsum[n] += wt * part
    real = wsum[0] > 0
    total = torch.where(real, wsum[0], wsum[1])
    filled = (torch.where(real, acc[0], acc[1]) / total.clamp(min=1e-6)).round().clamp(0, 255).byte()
    return torch.where(hi & (total > 0), filled, frame(i)), hi & ~real & (wsum[1] > 0)
