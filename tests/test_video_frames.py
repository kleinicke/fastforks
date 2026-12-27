"""`uint8()` of the image results and the frame loop of `video()`."""

from __future__ import annotations

import pickle
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch

import fastforks
from fastforks import InputError
from fastforks._core.outputs import one_ahead
from fastforks.restoration import RestorationResult

if TYPE_CHECKING:
    from collections.abc import Iterator


def result(image: Any) -> RestorationResult:
    return RestorationResult(image, "stub@1", "portable")


@pytest.mark.parametrize("shape", [(3, 5, 7), (2, 3, 5, 7)])
def test_uint8_rounds_and_clips(shape: tuple[int, ...]) -> None:
    image = torch.rand(shape) * 1.2 - 0.1
    image[..., 0, 0, 0] = float("nan")
    want = np.floor(np.nan_to_num(image.numpy()).clip(0, 1) * np.float32(255) + np.float32(0.5)).astype(np.uint8)
    for given in (image, image.numpy()):
        np.testing.assert_array_equal(result(given).uint8(), np.moveaxis(want, -3, -1))


def restorer(mask: str | None = None) -> Any:
    model = object.__new__(fastforks.restoration.RestorationModel)
    model.variant = SimpleNamespace(ref="stub@1")
    model._runner = SimpleNamespace(clip_step=0, mask=mask)
    return model


def test_video_of_a_model_for_single_images(monkeypatch: pytest.MonkeyPatch) -> None:
    def call(_self: Any, image: np.ndarray, *, tile: int | None) -> RestorationResult:
        assert tile is None
        return result(torch.from_numpy(image / 255.0).movedim(-1, 0))

    monkeypatch.setattr(fastforks.restoration.RestorationModel, "__call__", call)
    clip = [np.full((4, 6, 3), i, np.uint8) for i in range(5)]
    for i, r in enumerate(restorer().video(clip)):
        np.testing.assert_array_equal(r.uint8(), clip[i])
    assert i == 4
    with pytest.raises(InputError, match="window and overlap"):
        restorer().video(clip, window=9)
    with pytest.raises(InputError, match="mask per frame"):
        restorer("required").video(clip)


def test_a_bad_frame_keeps_the_one_before_it() -> None:
    def frames() -> Iterator[RestorationResult]:
        yield result(torch.zeros(3, 2, 2))
        yield result(torch.ones(3, 2, 2))
        msg = "frame 2"
        raise InputError(msg)

    out = one_ahead(frames())
    assert [int(next(out).uint8().max()), int(next(out).uint8().max())] == [0, 255]
    with pytest.raises(InputError, match="frame 2"):
        next(out)
    assert list(one_ahead(iter(()))) == []


@pytest.mark.gpu
def test_the_running_copy_equals_the_image() -> None:
    """Every frame is the caller's own, also when all are kept, and a result pickles without its copy."""
    images = [torch.rand(3, 300, 500, device="cuda") for _ in range(6)]
    kept = [(r, r.uint8()) for r in one_ahead(result(x) for x in images)]
    for image, (r, got) in zip(images, kept, strict=True):
        assert "_pending" in r.__dict__
        np.testing.assert_array_equal(got, result(image).uint8())
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(r)).uint8(), got)  # noqa: S301 - its own bytes
