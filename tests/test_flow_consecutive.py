"""Consecutive optical flow batches share image encodings only where the two input views overlap."""

from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

from fastforks import flow
from fastforks._core.errors import InputError, WeightsError
from fastforks.flow._api import _neighbors
from fastforks.flow._runner import encoded_pairs


@pytest.mark.parametrize("layout", ["torch", "numpy", "strided"])
def test_neighbors(layout: str) -> None:
    rgb = np.arange(8 * 4 * 4 * 3, dtype=np.uint8).reshape(8, 4, 4, 3)
    if layout == "numpy":
        assert _neighbors(rgb[:-1], rgb[1:])
        assert _neighbors(rgb[2:6], rgb[3:7])
        assert not _neighbors(rgb[:-1], rgb[1:].copy())
        assert not _neighbors(rgb[1:], rgb[:-1])
        assert not _neighbors(rgb[:-1], rgb[1:].view(np.int8))
        assert not _neighbors(rgb[:-1], rgb[1:, :, ::-1])
        assert not _neighbors(rgb[:-1], rgb[1:, :, :, ::-1])
        return
    frames = torch.from_numpy(rgb).permute(0, 3, 1, 2)
    frames = frames.contiguous() if layout == "torch" else frames[::2, :, :, :2]
    first, second = frames[:-1], frames[1:]
    assert _neighbors(first, second)
    assert _neighbors(first[1:], second[1:])
    assert not _neighbors(first[:1], second[:1])
    assert not _neighbors(second, first)
    assert not _neighbors(first, second.clone())
    assert not _neighbors(first, second.view(torch.int8))
    assert not _neighbors(first, second[:-1])
    assert not _neighbors(first[0], second[0])
    assert not _neighbors(first, first)
    assert not _neighbors(first, rgb[1:])
    assert not _neighbors(first, second[..., :1].expand_as(second))


@pytest.mark.parametrize("length", [2, 3, 4, 5, 8, 9])
def test_encoded_pairs(length: int) -> None:
    calls = []

    def encode(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((a.item(), b.item()))
        return a + 10, b + 10

    frames = torch.arange(length).unbind()
    pairs = list(encoded_pairs(iter(frames), encode, torch.clone))
    assert len(calls) == (length + 1) // 2
    assert calls == [(i, min(i + 1, length - 1)) for i in range(0, length, 2)]
    assert [(a.item(), b.item()) for a, b in pairs] == [(i + 10, i + 11) for i in range(length - 1)]


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize(
    "ref",
    [
        *("raft-small", "sea-raft-m-spring", "gmflow-scale1-things", "gmflow-scale2-regrefine6-kitti", "waft-a1"),
        "megaflow",
    ],
)
def test_consecutive_flow(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare with independent pair batches, including padding, an odd tail and an overwritten buffer."""
    if sys.platform != "linux" and ref != "sea-raft-m-spring":
        pytest.skip("graph backends keep their ordinary route outside Linux")
    try:
        model = flow.load(ref, mode="kernels", device="cuda")
    except WeightsError as exc:
        pytest.skip(str(exc))
    runner = model._runner
    adjacent = runner.adjacent  # ty: ignore[unresolved-attribute]
    calls = []

    def tracked(frames):
        calls.append(True)
        return adjacent(frames)

    monkeypatch.setattr(runner, "adjacent", tracked)
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, (5, 257, 323, 3), dtype=np.uint8)
    original = pixels.copy()
    rgb = torch.from_numpy(pixels).to("cuda").permute(0, 3, 1, 2)
    for count, video in enumerate([pixels, rgb[:4], rgb.float().div_(255)], 1):
        a, b = video[:-1], video[1:]
        actual = model(a, b).flow
        expected = model(a, b.copy() if isinstance(b, np.ndarray) else b.clone()).flow
        assert torch.equal(actual, expected)
        assert len(calls) == count
        monkeypatch.setattr(runner, "adjacent", adjacent)
        assert torch.equal(torch.stack([r.flow for r in model.video(video)]), expected)
        monkeypatch.setattr(runner, "adjacent", tracked)
    assert np.array_equal(pixels, original)
    assert torch.equal(rgb.cpu(), torch.from_numpy(original).permute(0, 3, 1, 2))
    rgb.zero_()
    assert torch.equal(model(rgb[:-1], rgb[1:]).flow, model(rgb[:-1], rgb[1:].clone()).flow)
    assert len(calls) == 4
    invalid = rgb.float()
    invalid[2, 0, 0, 0] = 2
    with pytest.raises(InputError):
        model(invalid[:-1], invalid[1:])
