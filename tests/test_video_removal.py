"""`restoration.remove_objects` with stub models on a synthetic video whose background is known: a texture that
pans by whole pixels behind an object. Background some frame shows comes back exactly, pixels outside the masks never
change, and what no frame shows is filled by LaMa once on a keyframe and carried along."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from fastforks import promptable_segmentation, restoration
from fastforks._core.errors import InputError

T, H, W = 6, 32, 48


class _Flow:
    """Exact flow of the panning background: frame i -> frame j moves by (j - i) * dx (index in pixel (0, 0))."""

    device = torch.device("cpu")

    def __init__(self, dx: int) -> None:
        self.dx = dx

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> Any:
        ia = (a[:, 0, 0, 0] * 255).round()
        ib = (b[:, 0, 0, 0] * 255).round()
        f = torch.zeros(len(a), 2, *a.shape[-2:])
        f[:, 0] = ((ib - ia) * self.dx)[:, None, None]
        return SimpleNamespace(flow=f)


class _Lama:
    """Fills with grey; records the masks."""

    device = torch.device("cpu")

    def __init__(self) -> None:
        self.masks: list[torch.Tensor] = []

    def __call__(self, image: torch.Tensor, *, mask: torch.Tensor) -> Any:
        self.masks.append(mask.clone())
        return SimpleNamespace(image=torch.full_like(image, 128 / 255))


def _video(dx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frames `[T, 3, H, W]` uint8 with an object, the background alone and the object masks `[T, H, W]`."""
    g = torch.Generator().manual_seed(0)
    texture = torch.randint(0, 256, (3, H, W + T * dx), generator=g, dtype=torch.uint8)
    background = torch.stack([texture[:, :, (T - i) * dx : (T - i) * dx + W] for i in range(T)]).clone()
    background[:, :, :6, :6] = 0
    background[:, 0, :6, :6] = torch.arange(T, dtype=torch.uint8)[:, None, None]  # the frame index, for the stub flow
    masks = torch.zeros(T, H, W, dtype=torch.bool)
    masks[:, 12:20, 18:26] = True  # a static object while the camera pans
    frames = torch.where(masks[:, None], torch.tensor([250, 20, 20], dtype=torch.uint8)[:, None, None], background)
    return frames, background, masks


def _visible(masks: torch.Tensor, dx: int) -> torch.Tensor:
    """Hole pixels whose background some other frame shows (outside its hole, inside the image)."""
    out = torch.zeros_like(masks)
    xs = torch.arange(W)
    for i in range(T):
        for j in range(T):
            x = xs + (j - i) * dx
            inside = (x >= 0) & (x < W)
            seen = torch.zeros(H, W, dtype=torch.bool)
            seen[:, inside] = ~masks[j][:, x[inside]]
            out[i] |= masks[i] & seen
    return out


def test_background_other_frames_show_comes_back_exactly() -> None:
    frames, background, masks = _video(dx=2)
    lama = _Lama()
    out = restoration.remove_objects(frames, masks, dilate=1, flow=_Flow(2), inpaint=lama, max_size=None)  # type: ignore[arg-type]
    hole = torch.nn.functional.max_pool2d(masks[:, None].float(), 3, 1, 1)[:, 0] > 0
    assert torch.equal(out.mask, hole)
    assert torch.equal(out.frames.permute(1, 0, 2, 3)[:, ~hole], frames.permute(1, 0, 2, 3)[:, ~hole])  # outside
    seen = _visible(hole, 2)
    assert seen.any()
    assert (seen | out.inpainted == hole).all()
    assert torch.equal(out.inpainted, hole & ~seen)
    got, ref = out.frames.permute(1, 0, 2, 3), background.permute(1, 0, 2, 3)
    assert torch.equal(got[:, seen], ref[:, seen])  # copied along the flow, exactly
    assert (got[:, out.inpainted] == 128).all()
    for m in lama.masks:
        assert not (m[:, 0].bool() & ~hole.any(0)).any()  # LaMa only fills the holes
    assert "RemovedVideo(" in repr(out)


def test_what_no_frame_shows_is_filled_once_and_carried_along() -> None:
    frames, _, masks = _video(dx=0)  # a still camera: the background behind the object is never seen
    lama = _Lama()
    out = restoration.remove_objects(frames, masks, dilate=0, flow=_Flow(0), inpaint=lama, max_size=None)  # type: ignore[arg-type]
    assert out.keyframes == (0,)
    assert len(lama.masks) == 1
    assert torch.equal(lama.masks[0][0, 0].bool(), masks[0])
    assert torch.equal(out.inpainted, masks)
    assert (out.frames.permute(1, 0, 2, 3)[:, masks] == 128).all()
    assert torch.equal(out.frames.permute(1, 0, 2, 3)[:, ~masks], frames.permute(1, 0, 2, 3)[:, ~masks])


def test_working_size_below_the_input_size_keeps_known_pixels() -> None:
    frames, background, masks = _video(dx=2)
    out = restoration.remove_objects(frames, masks, dilate=2, flow=_Flow(1), inpaint=_Lama(), max_size=24)  # type: ignore[arg-type]
    # the stub flow is in working pixels (half size): dx 1 there is 2 input pixels
    hole = out.mask
    assert torch.equal(out.frames.permute(1, 0, 2, 3)[:, ~hole], frames.permute(1, 0, 2, 3)[:, ~hole])
    copied = hole & ~out.inpainted
    assert copied.any()
    err = (out.frames.int() - background.int()).abs().permute(1, 0, 2, 3)[:, copied]
    assert err.float().mean() < 1.0


class _Sam:
    device = torch.device("cpu")

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def video(self, frames: Any, **prompts: Any) -> Any:  # noqa: ARG002 - the stub tracks a fixed square
        self.calls.append(prompts)
        m = torch.zeros(T, 1, H, W, dtype=torch.bool)
        m[:, :, 12:20, 18:26] = True
        return SimpleNamespace(masks=m)


def test_prompts_go_to_sam2_and_inputs_are_checked() -> None:
    frames, _, masks = _video(dx=2)
    sam = _Sam()
    kw: dict[str, Any] = {"flow": _Flow(2), "inpaint": _Lama(), "segmenter": sam, "max_size": None, "dilate": 0}
    a = restoration.remove_objects(frames, masks[0], **kw)
    b = restoration.remove_objects(frames, boxes=[18, 12, 26, 20], **kw)
    c = restoration.remove_objects(frames, points=[[21, 15]], **kw)
    assert torch.equal(a.mask, masks)
    assert torch.equal(b.frames, a.frames)
    assert torch.equal(c.frames, a.frames)
    assert set(sam.calls[0]) == {"input_masks"}
    assert sam.calls[1]["input_boxes"].shape == (1, 4)
    assert sam.calls[2]["input_points"].shape == (1, 1, 2)
    with pytest.raises(InputError, match="one of masks, text, boxes or points"):
        restoration.remove_objects(frames, **kw)
    with pytest.raises(InputError, match="one of masks"):
        restoration.remove_objects(frames, masks, boxes=[0, 0, 4, 4], **kw)
    with pytest.raises(InputError, match=r"\[T, H, W\]"):
        restoration.remove_objects(frames, masks[:3], **kw)
    with pytest.raises(InputError, match="at least 2 frames"):
        restoration.remove_objects(frames[:1], masks[:1], **kw)
    with pytest.raises(InputError, match="dilate"):
        restoration.remove_objects(frames, masks, **(kw | {"dilate": -1}))


def test_a_text_prompt_that_finds_nothing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    frames, _, _ = _video(dx=2)
    empty = SimpleNamespace(labels=torch.zeros(T, H, W, dtype=torch.int32))
    monkeypatch.setattr(promptable_segmentation, "segment_instances", lambda *a, **k: empty)  # noqa: ARG005 - the stub finds nothing
    with pytest.raises(InputError, match="'unicorn' found no object"):
        restoration.remove_objects(frames, text="unicorn", flow=_Flow(2), inpaint=_Lama(), max_size=None)


class _StopError(Exception):
    pass


def _stop_at(n: int) -> Any:
    """A progress callback that raises at step `n` (as ComfyUI's interrupt does); records the calls."""
    calls: list[tuple[int, int]] = []

    def cb(done: int, total: int) -> None:
        calls.append((done, total))
        if done >= n:
            raise _StopError

    cb.calls = calls  # type: ignore[attr-defined]
    return cb


def test_a_raising_progress_callback_stops_the_mask_stage(monkeypatch: pytest.MonkeyPatch) -> None:
    frames, _, masks = _video(dx=2)

    class _Reading(_Sam):
        def video(self, frames: Any, **prompts: Any) -> Any:
            for i in range(len(frames)):
                frames[i]
            return super().video(frames, **prompts)

    sam, cb = _Reading(), _stop_at(2)
    with pytest.raises(_StopError):
        restoration.remove_objects(frames, boxes=[18, 12, 26, 20], flow=_Flow(2), inpaint=_Lama(), segmenter=sam,
                                   progress=cb)  # fmt: skip
    assert cb.calls[-1] == (2, 4 * T - 1 + T)  # SAM 2 reads count; the run stops before any flow

    def segment(*a: Any, progress: Any, **k: Any) -> Any:
        for t in range(2 * T):
            progress(t + 1, 2 * T)
        return SimpleNamespace(labels=masks.int())

    monkeypatch.setattr(promptable_segmentation, "segment_instances", segment)
    cb = _stop_at(3)
    with pytest.raises(_StopError):
        restoration.remove_objects(frames, text="dog", flow=_Flow(2), inpaint=_Lama(), progress=cb)
    assert cb.calls[-1] == (3, 4 * T - 1 + 2 * T)


class _CutFlow:
    """Stub flow in working pixels: the background pans by `dx` per frame, with a scene cut (inconsistent forward and
    backward flow) between frames `cut - 1` and `cut`, so the chains break and several keyframes are needed."""

    def __init__(self, dx: int, cut: int, device: str = "cpu") -> None:
        self.dx, self.cut, self.device = dx, cut, torch.device(device)

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> Any:
        ia, ib = (a[:, 0, 0, 0] * 255).round(), (b[:, 0, 0, 0] * 255).round()
        across = torch.minimum(ia, ib) == self.cut - 1
        f = torch.zeros(len(a), 2, *a.shape[-2:], device=a.device)
        f[:, 0] = torch.where(across, 3.0, (ib - ia) * self.dx)[:, None, None]
        f[:, 1] = torch.where(across, 2.0, 0.0)[:, None, None]
        return SimpleNamespace(flow=f)


class _PatternLama:
    """A fill that depends on the position and on the frame (its mean), so a wrong source or order shows."""

    device = torch.device("cpu")

    def __call__(self, image: torch.Tensor, *, mask: torch.Tensor) -> Any:  # noqa: ARG002 - fills the whole frame
        n, _, h, w = image.shape
        yy, xx = torch.meshgrid(
            torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing="ij"
        )
        pattern = ((xx * 7 + yy * 13) % 64).float() / 255
        return SimpleNamespace(image=(pattern + image.mean((1, 2, 3))[:, None, None, None] * 0.5).expand(n, 3, h, w))


def _cut_clip(t: int, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Frames `[t, 3, h, w]` uint8 panning by 2 px (the index in pixel (0, 0)) and masks: a static and a moving box."""
    g = torch.Generator().manual_seed(1)
    texture = torch.randint(0, 256, (3, h, w + 2 * t), generator=g, dtype=torch.uint8)
    frames = torch.stack([texture[:, :, 2 * (t - i) : 2 * (t - i) + w] for i in range(t)]).clone()
    frames[:, :, :6, :6] = 0
    frames[:, 0, :6, :6] = torch.arange(t, dtype=torch.uint8)[:, None, None]
    masks = torch.zeros(t, h, w, dtype=torch.bool)
    masks[:, h // 2 - 2 : h // 2 + 6, w * 5 // 8 : w * 5 // 8 + 8] = True  # static
    for i in range(t):
        x = (8 + 2 * i) % (w - 6)
        masks[i, 8:16, x : x + 6] = True  # moving
    return frames, masks


def test_result_equals_the_reference_on_a_clip_with_a_cut() -> None:
    """Bit-identical to the reference (the whole-clip-on-the-device version, 441db236a): several keyframes, a moving
    and a static object, a working size of half the input, two flow batches, and progress after every step."""
    frames, masks = _cut_clip(13, 32, 48)
    calls: list[tuple[int, int]] = []
    out = restoration.remove_objects(
        frames,
        masks,
        dilate=2,
        flow=_CutFlow(1, 6),  # type: ignore[arg-type]
        inpaint=_PatternLama(),  # type: ignore[arg-type]
        max_size=24,
        progress=lambda done, total: calls.append((done, total)),
    )
    assert torch.equal(out.frames.permute(1, 0, 2, 3)[:, ~out.mask], frames.permute(1, 0, 2, 3)[:, ~out.mask])
    digest = hashlib.sha256(b"".join(x.contiguous().numpy().tobytes() for x in (out.frames, out.mask, out.inpainted)))
    assert out.keyframes == (0, 6)
    assert digest.hexdigest() == "44f30a47f6e14324adb06116c7ef440c45fca74235be234e577120a81245d514"
    assert calls[-1][0] == calls[-1][1] == 4 * 13 - 1 + 2 * 14  # flow pairs, 2 sweeps, 1 sweep per keyframe, compose
    assert [d for d, _ in calls] == sorted(d for d, _ in calls)


@pytest.mark.slow
@pytest.mark.gpu
def test_device_memory_does_not_grow_with_the_clip_length() -> None:
    peaks = []
    for t in (8, 48):
        frames, masks = _cut_clip(t, 256, 384)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        flow, lama = _CutFlow(1, t // 2, "cuda"), _PatternLama()
        out = restoration.remove_objects(frames, masks, dilate=2, flow=flow, inpaint=lama, max_size=192)  # type: ignore[arg-type]
        assert out.frames.device.type == "cpu"
        peaks.append(torch.cuda.max_memory_allocated() - base)
    assert peaks[1] < 1.5 * peaks[0], peaks  # the whole clip on the device: about 6x
