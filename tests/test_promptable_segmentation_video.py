"""SAM 2 video tracking: hole filling and frame resizing against the references, SAMURAI motion, `video` errors.

SAM 3 video tracking against its transformers reference (CPU and GPU).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from fastforks import InputError, WeightsError, promptable_segmentation
from fastforks._core import registry
from fastforks.promptable_segmentation.models.sam2 import model as sam2_model
from fastforks.promptable_segmentation.models.sam2 import video
from fastforks.promptable_segmentation.models.sam2.video import (
    MAX_PTRS,
    NUM_MASKMEM,
    STABLE_FRAMES,
    Motion,
    Tracker,
    fill_holes,
    resize_frame,
)
from fastforks.promptable_segmentation.models.sam3 import video31
from synth import clip, clip_prompts, multiplex_clip


def _fill_holes_scipy(low: np.ndarray, max_area: int = 8) -> np.ndarray:
    """Upstream `fill_holes_in_mask_scores` with 8-connected components (its CUDA extension's labelling)."""
    out = low.copy()
    for i in range(low.shape[0]):
        lab, _ = pytest.importorskip("scipy.ndimage").label(low[i, 0] <= 0, structure=np.ones((3, 3)))
        area = np.bincount(lab.ravel())
        hole = (lab > 0) & (area[lab] <= max_area)
        out[i, 0][hole] = 0.1
    return out


@pytest.mark.parametrize("p_bg", [0.2, 0.5, 0.8])  # few / many / almost only background pixels
def test_fill_holes_matches_connected_components(p_bg: float) -> None:
    g = np.random.default_rng(int(p_bg * 10))
    low = np.where(g.random((3, 1, 40, 56)) < p_bg, -g.random((3, 1, 40, 56)), g.random((3, 1, 40, 56)) + 0.01)
    low[0, 0, 5:8, 5:8] = -1.0  # a 9-pixel hole: kept
    low = low.astype(np.float32)
    np.testing.assert_array_equal(fill_holes(torch.from_numpy(low)).numpy(), _fill_holes_scipy(low))


def test_resize_frame_matches_pil_bicubic() -> None:  # CPU: exact (the GPU path: the video goldens)
    f = clip(1, 60, 90)[0]
    want = np.asarray(Image.fromarray(f).resize((128, 128)), np.float32) / 255
    got = resize_frame(torch.from_numpy(f).permute(2, 0, 1)[None].float() / 255, 128)[0].permute(1, 2, 0).numpy()
    np.testing.assert_array_equal(got, want)


def test_tracking_keeps_pointer_history_without_old_encoded_maps(monkeypatch) -> None:
    """Across 36 frames, retain every pointer and encoded frame that the next ordinary SAM 2 step reads."""
    tracker = object.__new__(Tracker)
    tracker.no_mem = torch.zeros(1, 1, 1, 1)
    tracker.size = 2
    low = torch.ones(1, 1, 2, 2)

    def heads(pix, *_args):
        return low, low, pix.mean().reshape(1), torch.ones(1, 1)

    def encode(raw, *_args, **_kwargs):
        return raw.mean().reshape(1)

    def condition(raw, t, n_frames, bank):
        memory = [0, *range(max(1, t - NUM_MASKMEM + 1), t)]
        pointers = [0, *(t - d for d in range(1, min(n_frames, MAX_PTRS)) if t - d >= 1)]
        assert all(bank[k][0] is not None and bank[k][0].item() == k for k in memory)
        assert all(bank[k][1].item() == k for k in pointers)
        assert sum(encoded is not None for encoded, _ in bank.values()) <= NUM_MASKMEM
        return raw

    monkeypatch.setattr(tracker, "heads", heads)
    monkeypatch.setattr(tracker, "encode", encode)
    monkeypatch.setattr(tracker, "condition", condition)
    monkeypatch.setattr(video, "fill_holes", lambda x: x)
    frames = [{k: torch.full((1, 1, 2, 2), float(t)) for k in ("image_embed", "feat_s0", "feat_s1")} for t in range(36)]
    steps = tracker.run(frames, len(frames), coords=torch.zeros(1, 1, 2), labels=torch.ones(1, 1), mask=None)
    assert sum(1 for _ in steps) == len(frames)


def _masks(*boxes: tuple[int, int, int, int]) -> torch.Tensor:
    """`[1, M, 64, 64]` logits, +1 inside each `(x0, y0, x1, y1)` box (inclusive, low-res pixels), -1 outside."""
    low = -torch.ones(1, len(boxes), 64, 64)
    for m, (x0, y0, x1, y1) in enumerate(boxes):
        low[0, m, y0 : y1 + 1, x0 : x1 + 1] = 1.0
    return low


def test_samurai_motion_selects_by_box_once_stable() -> None:
    motion = Motion(1, 0.25)
    near, far = (10, 10, 20, 20), (40, 40, 50, 50)
    for _ in range(STABLE_FRAMES):  # unstable: the best predicted IoU (the filter follows the near box)
        assert motion.select(_masks(near, far), torch.tensor([[0.9, 0.5]]), 64).item() == 0
    assert motion.stable.item() == STABLE_FRAMES
    # stable: the box the filter predicts wins over a higher predicted IoU (0.25 * 1 + 0.75 * 0.8 > 0.75 * 0.9)
    assert motion.select(_masks(far, near), torch.tensor([[0.9, 0.8]]), 64).item() == 1
    assert motion.select(_masks(far, near), torch.tensor([[0.2, 0.1]]), 64).item() == 1  # chosen IoU < 0.3: reset
    assert motion.stable.item() == 0


def test_samurai_memory_keeps_confident_frames() -> None:
    motion = Motion(2, 0.25)
    for t in range(1, 12):
        motion.best_iou = torch.tensor([0.9, 0.9 if t % 3 else 0.1])  # object 1: weak every third frame
        kept = motion.kept(t, torch.tensor([[1.0], [1.0 if t != 4 else -1.0]]))  # object 1 absent on frame 4
    groups = motion.memory(12)
    assert groups == {(6, 7, 8, 9, 10, 11): [0], (2, 5, 7, 8, 10, 11): [1]}
    assert kept == {2, 5, 6, 7, 8, 9, 10}  # frame 11's flags are read one frame later (frame 11 is never pruned at 11)
    assert motion.memory(1) == {(): [0, 1]}


@pytest.mark.parametrize(
    ("scored", "box", "history"),
    [
        (False, (40, 40, 50, 50), (2, 3)),
        (True, (11, 11, 21, 21), (2, 3)),
        (True, (40, 40, 50, 50), (3,)),
    ],
)
def test_samurai_memory_requires_overlap_when_scored(
    *, scored: bool, box: tuple[int, int, int, int], history: tuple[int, ...]
) -> None:
    motion = Motion(1, 0.25)
    iou = torch.tensor([[0.9]])
    motion.select(_masks((10, 10, 20, 20)), iou, 64)
    if scored:
        motion.stable.fill_(STABLE_FRAMES)
    motion.select(_masks(box), iou, 64)
    motion.kept(2, torch.tensor([[1.0]]))
    assert motion.memory(3) == {(2,): [0]}
    assert motion.memory(4) == {history: [0]}


@pytest.mark.slow
@pytest.mark.model
def test_track_input_errors() -> None:
    card, variant = registry.resolve("promptable_segmentation", "sam2.1-hiera-tiny")
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"sam2.1-hiera-tiny: weights not available locally: {e}")
    m = promptable_segmentation.load("sam2.1-hiera-tiny", mode="portable", device="cpu")
    frames = clip(2)
    point = {"input_points": [[50, 45]], "input_labels": [1]}
    with pytest.raises(InputError, match="no frames"):
        m.video([], **point)
    with pytest.raises(InputError, match="not a folder of frames"):
        m.video("video.mp4", **point)
    with pytest.raises(InputError, match="one size"):
        m.video([frames[0], frames[1][:50]], **point)
    with pytest.raises(InputError, match="not both"):
        m.video(frames, input_masks=np.ones((100, 150)), **point)
    with pytest.raises(InputError, match="non-finite"):
        m.video(frames, input_masks=np.full((100, 150), np.nan))
    with pytest.raises(InputError, match="frame size"):
        m.video(frames, input_masks=np.ones((50, 150)))


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
def test_track_device_memory_is_bounded(mode: str) -> None:
    """`video` results live on the CPU: device memory does not grow with the video length (only the memory bank)."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    card, variant = registry.resolve("promptable_segmentation", "sam2.1-hiera-tiny")
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"sam2.1-hiera-tiny: weights not available locally: {e}")
    m = promptable_segmentation.load("sam2.1-hiera-tiny", mode=mode, device="cuda")
    box = clip_prompts()["video_box_"]
    peaks = []
    for n in (12, 36):  # the bank is full after 7 frames; 24 more 720p frames were ~30 MB of on-device outputs
        frames = clip(n, 720, 1280)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        r = m.video(frames, **box)
        peaks.append(torch.cuda.max_memory_allocated())
        assert {t.device.type for t in (r.masks, r.pred_masks, r.object_score_logits)} == {"cpu"}
        assert r.masks.shape == (n, 720, 1280)
        del r
    assert peaks[1] - peaks[0] < 4 * 2**20, peaks


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("ref", ["sam2.1-hiera-tiny", "edgetam", "sam3", "sam3.1"])
def test_iter_video_matches_video(ref: str) -> None:
    """Frame by frame, from a list or a generator, with another call in between: the masks of `video`."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    card, variant = registry.resolve("promptable_segmentation", ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"{ref}: weights not available locally: {e}")
    m = promptable_segmentation.load(ref, device="cuda")
    frames, box = clip(20), clip_prompts()["video_box_"]
    want = m.video(frames, **box)
    for given in (frames, iter(frames)):
        n = 0
        for t, r in enumerate(m.iter_video(given, **box)):
            assert r.masks.device.type == "cpu"
            for name in ("masks", "pred_masks", "object_score_logits"):
                assert torch.equal(getattr(r, name), getattr(want, name)[t]), (name, t)
            if t == 3:
                m.video(frames[:3], **box)
            n += 1
        assert n == len(frames)


# SAM 3 tracker: `tools/golden/sam3_video.py` (transformers Sam3TrackerVideoModel, CPU float32); its own golden file,
# so the image golden `sam3@1` keeps its hash. Bounds: 1.5 x the worst measured |diff| (CPU, GPU mean / p99).
SAM3_VIDEO_SHA256 = "19d1fe1052172fb7df6a8904c8c78d6bbdadc8e99b00e664a096a9eac9df7232"
SAM3_CPU_ATOL = {"pred_masks": 0.017, "object_score_logits": 1e-4}
SAM3_GPU = {"portable": (0.19, 0.99), "kernels": (0.2, 1.0)}  # pred_masks |diff| (mean, p99): 1.5x measured, fp16


def _sam3_video(mode: str, device: str) -> tuple[Any, dict[str, np.ndarray]]:
    return _reference_video("sam3", SAM3_VIDEO_SHA256, mode, device)


def _reference_video(
    ref: str, sha: str, mode: str, device: str, *, dtype: str | None = None
) -> tuple[Any, dict[str, np.ndarray]]:
    fixture = f"{ref}-video@1"
    root = os.environ.get("FASTFORKS_GOLDEN_PATH")
    path = Path(root or ".") / f"{fixture}.npz"
    if not root or not path.is_file():
        pytest.skip(f"golden {fixture} not available (set FASTFORKS_GOLDEN_PATH)")
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == sha, f"{path} does not match the recorded SHA-256"
    card, variant = registry.resolve("promptable_segmentation", ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as e:
        pytest.skip(f"{ref}: gated weights not available locally: {e}")
    with np.load(path) as z:
        return promptable_segmentation.load(ref, mode=mode, device=device, dtype=dtype), dict(z)


@pytest.mark.slow
@pytest.mark.model
def test_sam3_track_matches_reference() -> None:
    m, want = _sam3_video("portable", "cpu")
    for prefix, p in clip_prompts().items():
        r = m.video(clip(), **p)
        for k, atol in SAM3_CPU_ATOL.items():
            got = getattr(r, k).float().numpy()
            np.testing.assert_allclose(got, want[prefix + k].reshape(got.shape), rtol=0, atol=atol, err_msg=prefix + k)


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["portable", "kernels"])
def test_sam3_track_gpu_matches_reference(mode: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    m, want = _sam3_video(mode, "cuda")
    mean, p99 = SAM3_GPU[mode]
    for prefix, p in clip_prompts().items():
        r = m.video(clip(), **p)
        d = (r.pred_masks.float() - torch.from_numpy(want[prefix + "pred_masks"]).view(r.pred_masks.shape)).abs()
        assert d.mean().item() <= mean, (prefix, d.mean().item())
        assert d.flatten().quantile(0.99).item() <= p99, (prefix, d.flatten().quantile(0.99).item())


# EdgeTAM: `tools/golden/edgetam_video.py` (upstream, CPU float32). Bounds: 1.5 x the worst measured |diff|.
EDGETAM_VIDEO_SHA256 = "dd4bdc113a07bb420a1436675ac3cdbe30c1b3c4d82d05ff243566c533c66209"
EDGETAM_CPU_ATOL = {"pred_masks": 0.009, "object_score_logits": 2e-4}
EDGETAM_GPU = (0.08, 0.28)  # pred_masks |diff| (mean, p99)
EDGETAM_GPU_KERNELS_POINT = (0.17, 0.56)  # the point prompt with the kernels


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.parametrize(
    ("device", "mode"),
    [
        ("cpu", "portable"),
        pytest.param("cuda", "portable", marks=pytest.mark.gpu),
        pytest.param("cuda", "kernels", marks=pytest.mark.gpu),
    ],
)
def test_edgetam_track_matches_reference(device: str, mode: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    m, want = _reference_video("edgetam", EDGETAM_VIDEO_SHA256, mode, device)
    prompts = clip_prompts()
    for prefix, p in {**prompts, "long_box_": prompts["video_box_"]}.items():
        r = m.video(clip(20) if prefix == "long_box_" else clip(), **p)
        for k, atol in EDGETAM_CPU_ATOL.items():
            got = getattr(r, k).float()
            ref = torch.from_numpy(want[prefix + k]).view(got.shape)
            if device == "cpu":
                torch.testing.assert_close(
                    got, ref, rtol=0, atol=atol, msg=lambda text, k=k, pre=prefix: f"{pre}{k} {text}"
                )
            elif k == "pred_masks":
                for a, b in zip(got > 0, ref > 0, strict=True):
                    assert (a & b).sum() >= 0.98 * (a | b).sum(), prefix
                # point prompt, frame 1: two of the three masks tie (predicted IoU 0.98313 and 0.98312), either is right
                keep = [t for t in range(len(got)) if (prefix, t) != ("video_", 1)]
                d = (got[keep] - ref[keep]).abs().flatten()
                mean, p99 = EDGETAM_GPU_KERNELS_POINT if (mode, prefix) == ("kernels", "video_") else EDGETAM_GPU
                assert d.mean().item() <= mean, (prefix, d.mean().item())
                assert d.quantile(0.99).item() <= p99, (prefix, d.quantile(0.99).item())


# Upstream fp32, TF32 disabled. See tools/golden/sam31_video.py.
SAM31_VIDEO_SHA256 = "d998438b6b6be1215fcea57b5a54966032b22c67be95d21635d5b736014303e6"


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.parametrize(
    ("device", "mode"),
    [
        ("cpu", "portable"),
        pytest.param("cuda", "portable", marks=pytest.mark.gpu),
        pytest.param("cuda", "kernels", marks=pytest.mark.gpu),
    ],
)
def test_sam31_multiplex_matches_reference(device: str, mode: str) -> None:
    """Single prompts, singleton point buckets and a densely packed mask batch crossing the 16-slot boundary."""
    model, ref = _reference_video("sam3.1", SAM31_VIDEO_SHA256, mode, device)
    for prefix, frames, prompts in _multiplex_cases():
        got = model.video(frames, **prompts)
        first = model.video(frames[:1], **prompts)
        if "input_masks" in prompts:
            binary = torch.as_tensor(prompts["input_masks"], device=device).bool()
            for values in (binary, binary.byte() * 255, binary.float() * -2):
                typed = model.video(frames[:1], input_masks=values)
                for key in ("masks", "pred_masks", "object_score_logits"):
                    torch.testing.assert_close(getattr(typed, key), getattr(first, key), rtol=0, atol=0)
        for key in ("masks", "pred_masks", "object_score_logits"):
            torch.testing.assert_close(getattr(first, key), getattr(got, key)[:1], rtol=0, atol=0)
        _assert_multiplex_reference(got, ref, prefix)


def _multiplex_cases() -> list:
    cases = [(prefix, clip(), kw) for prefix, kw in clip_prompts().items()]
    frames, _, centres = multiplex_clip(3)
    cases.append(("multi3pt_", frames, {"input_points": centres[:, None].tolist(), "input_labels": [[1]] * 3}))
    frames, masks, _ = multiplex_clip(20)
    cases.append(("multi20_", frames, {"input_masks": masks}))
    return cases


def _assert_multiplex_reference(got: Any, ref: dict[str, np.ndarray], prefix: str) -> None:
    low = np.asarray(got.pred_masks, dtype=np.float32)
    expected = ref[prefix + "pred_masks"]
    assert low.shape == expected.shape
    union = ((low > 0) | (expected > 0)).sum(axis=(-1, -2))
    intersection = ((low > 0) & (expected > 0)).sum(axis=(-1, -2))
    iou = np.divide(intersection, union, out=np.ones_like(union, dtype=float), where=union > 0)
    # Worst object/frame on RTX 5060 Ti: 0.979 IoU, 0.17 absolute score error.
    assert iou.min() >= 0.97, (prefix, iou.min())
    assert iou.mean() >= 0.995, (prefix, iou.mean())
    np.testing.assert_allclose(
        np.asarray(got.object_score_logits), ref[prefix + "object_score_logits"], atol=0.25, rtol=0
    )
    if got.masks.ndim == 4:
        assert np.asarray(got.masks).sum(1).max() <= 1


@pytest.mark.gpu
def test_frame_prefetch_orders_cuda_work_on_the_callers_stream() -> None:
    from fastforks.shared.frame_prefetch import prefetch_tensors  # noqa: PLC0415 - CUDA prefetch test

    device = torch.device("cuda", torch.cuda.current_device())
    caller = torch.cuda.Stream(device=device)
    with torch.cuda.stream(caller):
        source = torch.zeros((3, 4096), device=device)
        output = torch.empty_like(source)
        torch.cuda._sleep(25_000_000)  # delay a write to CUDA input
        source.fill_(6)

        def load(t: int) -> torch.Tensor:
            torch.cuda._sleep(25_000_000)  # delay the worker stream's write
            return source[t] + 1

        for t, frame in enumerate(prefetch_tensors(load, len(source), device)):
            output[t].copy_(frame)
        assert torch.all(output == 7)


@pytest.mark.parametrize("size", [(9, 17), (13, 19)])
def test_supplied_masks_remove_overlap_across_batches(monkeypatch, size: tuple[int, int]) -> None:
    masks = torch.zeros(5, 1, 9, 17)
    masks[0, :, 1:6, 3:8] = 1
    masks[1, :, :4, :4] = 1
    masks[3] = masks[0]
    masks[4, :, 2:8, 0:7] = 0.6
    source = masks if masks.shape[-2:] == size else video31._resize(masks, size, antialias=True)
    supplied = source > 0.5
    exclusive = supplied & (supplied.sum(0) == 1)
    expected = video31._resize(torch.where(exclusive, -video31.NO_OBJ, video31.NO_OBJ), (288, 288), antialias=True)
    monkeypatch.setattr(video31, "_MASK_LOGIT_PIXELS", 2 * size[0] * size[1])
    torch.testing.assert_close(video31.supplied_mask_logits(masks, size), expected, atol=0, rtol=0)


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.parametrize(
    ("ref", "mode", "device"),
    [
        ("sam2.1-hiera-tiny", "portable", "cpu"),
        pytest.param("sam2.1-hiera-small", "portable", "cuda", marks=pytest.mark.gpu),
        pytest.param("sam2.1-hiera-tiny", "kernels", "cuda", marks=pytest.mark.gpu),
        ("edgetam", "portable", "cpu"),
        pytest.param("edgetam", "kernels", "cuda", marks=pytest.mark.gpu),
        pytest.param("sam3", "portable", "cuda", marks=pytest.mark.gpu),
        pytest.param("sam3", "kernels", "cuda", marks=pytest.mark.gpu),
    ],
)
def test_spatial_embeddings_replay(ref: str, mode: str, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    card, variant = registry.resolve("promptable_segmentation", ref)
    try:
        registry.weights(card, variant, allow_download=False)
    except WeightsError as error:
        pytest.skip(str(error))
    model = promptable_segmentation.load(ref, mode=mode, device=device)
    frames = clip(2)
    with pytest.raises(InputError, match="text video prompts"):
        model.get_video_embeddings(frames, prompts="text")
    stored = model.get_video_embeddings(frames)
    assert len(stored) == len(frames)
    for feature in stored.features:
        assert feature.device.type == "cpu"
        assert not feature.is_pinned()
        assert feature.untyped_storage().nbytes() == feature.numel() * feature.element_size()
    for prompt in ("video_", "video_box_"):
        expected = model.video(frames, **clip_prompts()[prompt])
        actual = model.video(stored, **clip_prompts()[prompt])
        for name in ("masks", "pred_masks", "object_score_logits"):
            torch.testing.assert_close(getattr(expected, name), getattr(actual, name), rtol=0, atol=0)


@pytest.mark.parametrize(("key", "ndim"), [("image_embed", 1), ("raw", 2)])
def test_sam2_feature_layout(key: str, ndim: int) -> None:
    """Flat caches from earlier encoders must replay without a second no-memory addition."""
    frame = {
        key: torch.randn(1, 256, 2, 2),
        "feat_s1": torch.randn(1, 64, 4, 4),
        "feat_s0": torch.randn(1, 32, 8, 8),
    }
    packed = sam2_model._pack_frame(frame)
    assert packed.ndim == ndim
    torch.testing.assert_close(packed.flatten(), torch.cat([x.flatten() for x in frame.values()]))
    torch.testing.assert_close(sam2_model._unpack_frame(packed, 2), frame, rtol=0, atol=0)


def test_frame_normalization_uses_byte_levels() -> None:
    """Compare every possible level with the upstream double-precision normalization."""
    pixels = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    rgb = np.concatenate((pixels, 255 - pixels, pixels[::-1]), axis=-1)
    x = torch.from_numpy(rgb).permute(2, 0, 1)[None]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    levels = torch.arange(256, dtype=torch.float64) / 255
    table = ((levels - mean) / std).float().view(3, -1).numpy()
    actual = resize_frame(x.float() / 255, 16, table)
    torch.testing.assert_close(actual, ((x.double() / 255 - mean) / std).float(), rtol=0, atol=0)


@pytest.mark.parametrize(("heads", "width", "tokens"), [(8, 16, 7), (8, 32, 61), (1, 256, 72)])
def test_samurai_attention_cpu(heads: int, width: int, tokens: int) -> None:
    """The CPU SAMURAI fork uses math SDPA for both the prompt decoder and memory bank."""
    gen = torch.Generator().manual_seed(7)
    q, k, v = (torch.randn(2, n, heads, width, generator=gen).transpose(1, 2) for n in (520, tokens, tokens))
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    actual = video._math_attention(q, k, v)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
