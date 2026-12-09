"""Video tasks (point tracking, video matting, promptable video segmentation) read frames with `core.Model._frame`.

The three task APIs used to carry their own copies (one of them with a torch-only tensor check); now one method takes
a frame sequence, a `[T, H, W, 3]` array or a `[T, 3, H, W]` tensor alike and checks one image per frame.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import fastforks
from fastforks._core.errors import InputError
from fastforks._core.model import Model

CPU = torch.device("cpu")


def _stub(seen: list[tuple[int, ...]]) -> SimpleNamespace:
    return SimpleNamespace(_device=CPU, _check_size=lambda x: seen.append(tuple(x.shape)))


@pytest.mark.parametrize("keep_uint8", [False, True])
def test_frame_reads_each_video_container(keep_uint8: bool) -> None:  # noqa: FBT001
    rng = np.random.default_rng(0)
    video = rng.integers(0, 256, (3, 20, 24, 3), dtype=np.uint8)
    as_tensor = torch.from_numpy(video).permute(0, 3, 1, 2).contiguous()
    seen: list[tuple[int, ...]] = []
    stub = _stub(seen)
    for v in (video, list(video), as_tensor):
        x = Model._frame(stub, v, 2, keep_uint8=keep_uint8)  # ty: ignore[invalid-argument-type] - a stub model
        ref = torch.from_numpy(video[2]).permute(2, 0, 1)[None]
        assert x.dtype == (torch.uint8 if keep_uint8 else torch.float32)
        torch.testing.assert_close(x, ref if keep_uint8 else ref.float() / 255, rtol=0, atol=0)
    assert seen == [(1, 3, 20, 24)] * 3  # each frame size-checked


def test_frame_rejects_a_batch_per_frame() -> None:
    video = [np.zeros((2, 16, 16, 3), np.uint8)]
    with pytest.raises(InputError, match="video frame 0 is a batch of 2 images"):
        Model._frame(_stub([]), video, 0)  # ty: ignore[invalid-argument-type] - a stub model


def test_no_task_copies_frame() -> None:
    """Task APIs call the shared `Model._frame` instead of defining their own."""
    root = Path(fastforks.__file__).parent
    copies = sorted(str(p.relative_to(root)) for p in root.glob("*/_api.py") if "def _frame(" in p.read_text())
    assert not copies, f"use `fastforks._core.model.Model._frame`: {copies}"
