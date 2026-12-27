"""Kernels runners with one CUDA graph over (nearly) the whole network: a replay on new data equals the eager call.

A failed capture only logs a warning and the goldens make a single call, so neither shows a graph that is never
captured or that keeps values of the image it was captured with. Families with a graph per stage have their own tests.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.errors import WeightsError
from fastforks.shared.cuda_graphs import SmallShapeGraphs, count_replays, graph_request

REFS = [
    "anysplat",
    "depthsplat-small-re10k",
    "eomt-l-dinov3-ade20k",
    "mapanything-apache",
    "mask2former-swinl-ade20k",
    "mvsplat-re10k",
    "nlf-l",
    "oneformer-swinl-ade20k",
    "resplat-small-dl3dv",
    "unidepth-v2-vitl14",
    "vjepa2-vitl-fpc64-256",
]

pytestmark = [pytest.mark.model, pytest.mark.gpu, pytest.mark.slow]


def _mirrored(x: Any) -> Any:
    """Images mirrored, everything else (cameras, boxes) as it is."""
    if isinstance(x, (list, tuple)):
        return type(x)(_mirrored(v) for v in x)
    if isinstance(x, (np.ndarray, torch.Tensor)) and x.ndim >= 3 and min(x.shape[-2:]) > 4:
        return x.flip(-1) if isinstance(x, torch.Tensor) else x[..., ::-1, :].copy()
    return x


def _tensors(x: Any) -> list[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return [x]
    if dataclasses.is_dataclass(x):
        x = vars(x)
    if isinstance(x, dict):
        x = list(x.values())
    return [t for v in x for t in _tensors(v)] if isinstance(x, (list, tuple)) else []


@pytest.mark.usefixtures("graph_lifecycle")
@pytest.mark.parametrize("ref", REFS)
def test_replay_equals_the_eager_call(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        model = fastforks.load(ref, mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")
    monkeypatch.setattr(SmallShapeGraphs, "_size", lambda *_: 0)  # a graph whatever the size
    args, kw = bench_inputs(model, BenchSize(240, 320, 1))
    for _ in range(12):  # `cudnn_hacc.capture_after` of them eager at most
        model(*args, **kw)
    args, kw = _mirrored(args), {k: _mirrored(v) for k, v in kw.items()}
    with count_replays() as replays:
        got = _tensors(model(*args, **kw))
    assert replays[0], "no graph was captured"
    with graph_request(allow_replay=False), count_replays() as replays:
        want = _tensors(model(*args, **kw))
    assert not replays[0]
    assert len(got) == len(want) > 0
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=1e-6, atol=1e-6)  # AnySplat sums points per voxel in any order
    model.release_graphs()
