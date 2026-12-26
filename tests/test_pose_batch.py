"""Top-down pose on a batch: `TopDown.estimate_batch` (every person at once) and how the core groups the images."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fastforks import pose
from fastforks._core.errors import InputError, WeightsError
from fastforks.pose import _api
from fastforks.pose._runner import PEOPLE, TopDown


class _Fake(TopDown):
    """Crops: the image's value at the box corner; keypoints: crop + centre, so each person shows where it came from."""

    def __init__(self) -> None:  # no checkpoint
        self.calls: list[int] = []

    def regions(self, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return boxes[:, :2], boxes[:, 2:] - boxes[:, :2]

    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        del size
        return image[0, 0, centre[:, 1].long(), centre[:, 0].long()][:, None]  # [P, 1]

    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        self.calls.append(crops.shape[0])
        kp = (crops[:, :, None] + centre[:, None]).expand(-1, 3, -1)  # [P, 3, 2]
        return {"keypoints": kp, "keypoint_scores": kp[..., 0], "scores": size[:, 0]}


def _boxes(n: int, seed: int) -> torch.Tensor:
    xy = torch.randint(0, 8, (n, 2), generator=torch.Generator().manual_seed(seed)).float()
    return torch.cat([xy, xy + 1 + seed], 1)


def test_estimate_batch_is_one_people_call_and_equals_per_image_calls() -> None:
    runner = _Fake()
    images = torch.rand(3, 3, 8, 8)
    boxes = [_boxes(2, 0), _boxes(1, 1), _boxes(3, 2)]
    got = runner.estimate_batch(images, boxes)
    assert runner.calls == [6]
    for i, (g, b) in enumerate(zip(got, boxes, strict=True)):
        want = runner(images[i : i + 1], b)
        assert set(g) == set(want)
        for k in want:
            assert torch.equal(g[k], want[k])


def test_the_core_groups_images_up_to_people_boxes_and_skips_the_empty_ones() -> None:
    runner = _Fake()
    model = SimpleNamespace(
        _runner=runner,
        _arrays=False,
        _session=contextlib.nullcontext,
        _empty=lambda x: {
            "keypoints": x.new_zeros(0, 3, 2),
            "keypoint_scores": x.new_zeros(0, 3),
            "scores": x.new_zeros(0),
        },
    )
    counts = [PEOPLE - 1, 0, 2, PEOPLE + 3, 1]
    images = torch.rand(len(counts), 3, 8, 8)
    boxes = [_boxes(n, i) for i, n in enumerate(counts)]
    outs = _api.PoseModel._raw_batch(model, images, boxes)  # ty: ignore[invalid-argument-type]
    assert runner.calls == [PEOPLE - 1, 2, PEOPLE + 3, 1]  # an image never splits; a full group starts a new call
    assert [o["keypoints"].shape[0] for o in outs] == counts
    for i, (o, b) in enumerate(zip(outs, boxes, strict=True)):
        if b.shape[0]:
            assert torch.equal(o["keypoints"], runner(images[i : i + 1], b)["keypoints"])


def test_a_runner_with_a_camera_per_image_gets_its_group_and_cameras() -> None:
    seen = []

    def record(chunk: torch.Tensor, boxes: list[torch.Tensor], intrinsics: torch.Tensor) -> list[dict]:
        seen.append((chunk.shape[0], [len(b) for b in boxes], intrinsics[:, 0, 0].tolist()))
        return [{} for _ in boxes]

    runner = SimpleNamespace(estimate_batch=record, group=2)
    model = SimpleNamespace(_runner=runner, _arrays=False, _session=contextlib.nullcontext, _empty=lambda _x: {})
    cams = torch.arange(6.0)[:, None, None].expand(6, 3, 3)
    boxes = [_boxes(n, i) for i, n in enumerate([1, 0, 1, 1, 1, 3])]
    _api.PoseModel._raw_batch(model, torch.rand(6, 3, 8, 8), boxes, cams)  # ty: ignore[invalid-argument-type]
    assert seen == [(2, [1, 1], [0, 2]), (2, [1, 1], [3, 4]), (1, [3], [5])]


def test_consecutive_groups_are_views_and_sparse_groups_skip_gaps() -> None:
    runner = _Fake()
    images = torch.rand(4, 3, 8, 8)
    model = SimpleNamespace(_runner=runner, _session=contextlib.nullcontext, _empty=lambda _x: {})
    seen = []
    estimate = runner.estimate_batch

    def record(chunk: torch.Tensor, boxes: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        seen.append(chunk)
        return estimate(chunk, boxes)

    model._runner = SimpleNamespace(estimate_batch=record, group=PEOPLE)
    for counts in ([0, 1, 1, 0], [1, 0, 1, 0]):
        boxes = [_boxes(n, i) for i, n in enumerate(counts)]
        _api.PoseModel._raw_batch(model, images, boxes)  # ty: ignore[invalid-argument-type]
    assert seen[0].data_ptr() == images[1].data_ptr()
    assert torch.equal(seen[1], images[[0, 2]])


def test_sparse_top_down_reads_original_images(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _Fake()
    images = torch.rand(6, 3, 8, 8)
    seen = []
    crop = runner.crops

    def record(image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        seen.append(image.data_ptr())
        return crop(image, centre, size)

    monkeypatch.setattr(runner, "crops", record)
    model = SimpleNamespace(_runner=runner, _arrays=False, _session=contextlib.nullcontext, _empty=lambda _x: {})
    boxes = [_boxes(n, i) for i, n in enumerate([1, 0, 0, 2, 0, 1])]
    got = _api.PoseModel._raw_batch(model, images, boxes)  # ty: ignore[invalid-argument-type]
    assert seen == [images[i].data_ptr() for i in (0, 3, 5)]
    assert runner.calls == [4]
    assert [i for i, out in enumerate(got) if out] == [0, 3, 5]


@pytest.mark.gpu
def test_cuda_batch_checks_boxes_once_and_keeps_per_image_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = torch.zeros(3, 3, 48, 64, device="cuda")
    model = SimpleNamespace(_device=frames.device, needs_boxes=True)
    boxes = [_boxes(n, i).cuda() for i, n in enumerate([2, 0, 1])]
    boxes[0] = boxes[0].t().contiguous().t()
    transfer = _api.arrays.to_numpy
    calls = []

    def record(t: torch.Tensor):
        calls.append(tuple(t.shape))
        return transfer(t)

    monkeypatch.setattr(_api.arrays, "to_numpy", record)
    got = _api.PoseModel._boxes(model, boxes, frames, batch=True)  # ty: ignore[invalid-argument-type]
    assert calls == [(3, 4)]
    for x, y in zip(got, boxes, strict=True):
        assert x is not None
        assert torch.equal(x, y)
    boxes[2].zero_()
    assert got[2] is not None
    assert not torch.equal(got[2], boxes[2])
    with pytest.warns(UserWarning, match="not fractions"):
        _api.PoseModel._boxes(model, boxes, frames, batch=True)  # ty: ignore[invalid-argument-type]
    for value, error in ((1.0, "box 0"), (float("nan"), "non-finite")):
        boxes[2][0, 0] = value
        with pytest.raises(InputError, match=error):
            _api.PoseModel._boxes(model, boxes, frames, batch=True)  # ty: ignore[invalid-argument-type]


@pytest.mark.gpu
def test_cuda_single_image_keeps_the_checked_boxes_on_device(monkeypatch: pytest.MonkeyPatch) -> None:
    boxes = _boxes(3, 0).cuda().t().contiguous().t().requires_grad_()
    transfer = _api.arrays.to_numpy
    checked = []

    def record(t: torch.Tensor):
        checked.append(t)
        return transfer(t)

    monkeypatch.setattr(_api.arrays, "to_numpy", record)
    got = _api._boxes_tensor(boxes, boxes.device, check_fractions=True)
    assert len(checked) == 1
    assert checked[0] is got
    assert got.is_contiguous()
    assert not got.requires_grad
    assert torch.equal(got, boxes)
    boxes.detach().zero_()
    assert not torch.equal(got, boxes)
    with pytest.warns(UserWarning, match="not fractions"):
        _api._boxes_tensor(boxes, boxes.device, check_fractions=True)
    for value, error in ((1.0, "box 1"), (float("nan"), "non-finite")):
        boxes.detach()[1, 0] = value
        with pytest.raises(InputError, match=error):
            _api._boxes_tensor(boxes, boxes.device)


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize(("ref", "limit"), [("sam-3d-body-dinov3-h@1", 0.23), ("gem-x-body@1", 0.08), ("nlf-l@1", 0.2)])
def test_body_models_give_people_of_several_images_their_own_result(ref: str, limit: float) -> None:
    """The golden's person, mirrored, and an image with both of them, each with its camera: the goldens' mean limits."""
    path = Path(os.environ.get("FASTFORKS_GOLDEN_PATH", ".")) / f"{ref}.npz"
    if not torch.cuda.is_available() or not path.is_file():
        pytest.skip("needs CUDA and the golden's photo")
    with np.load(path) as z:
        photo, box = z["input"].round().astype(np.uint8), z["boxes"][0]
    h, w = photo.shape[:2]
    turned, other = photo[:, ::-1], np.array([w - box[2], box[1], w - box[0], box[3]], np.float32)
    small = np.concatenate([photo[::2, ::2], turned[::2, ::2]], 1)
    both = np.zeros_like(photo)
    both[: small.shape[0], :w] = small[:, :w]
    images = np.stack([photo, turned, both])
    boxes = [box[None], other[None], np.stack([box / 2, other / 2 + np.array([w / 2, 0, w / 2, 0], np.float32)])]
    k = np.array([[[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]] for f in (500, 600, 700)], np.float32)
    try:
        model = pose.load(ref, mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")
    for got, image, b, camera in zip(model(images, boxes=boxes, intrinsics=k), images, boxes, k, strict=True):
        want = model(image, boxes=b, intrinsics=camera)
        assert (got.keypoints - want.keypoints).abs().mean() < limit
        assert (got.keypoints_3d - want.keypoints_3d).abs().mean() < 0.001
        torch.testing.assert_close(got.focal, want.focal)
