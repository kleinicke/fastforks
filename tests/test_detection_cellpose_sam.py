"""Cellpose-SAM post-processing on synthetic maps (CPU, no weights): tiling, renumbering, hole filling, masks."""

from __future__ import annotations

import copy
import itertools
import json
import pickle
from collections import deque
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastforks import Backend
from fastforks._core import arrays
from fastforks.detection import DetectionResult
from fastforks.detection.models.cellpose_sam import host, model
from fastforks.detection.models.cellpose_sam.model import (
    TILE,
    Params,
    fill_holes,
    flow_qc,
    instances,
    masks,
    pads,
    renumber,
    starts,
)
from fastforks.kernels import cellpose_ops

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("n", [1, 100, 239, 240, 241, 256, 383, 512, 677, 2048])
def test_tiles_cover_the_padded_axis(n: int) -> None:
    a, b = pads(n)
    p = n + a + b
    assert a >= 8
    assert b >= 8
    assert p >= TILE
    assert p % 16 == 0 if n >= TILE else p == max(TILE, n + 16)  # upstream get_pad_yx
    s = starts(p)
    assert s[0] == 0
    assert s[-1] == p - TILE
    assert all(0 < t - u < TILE for u, t in itertools.pairwise(s))


def test_renumber_first_appearance() -> None:
    m = torch.tensor([[0, 5, 5], [3, 0, 7], [7, 9, 3]])
    assert renumber(m).tolist() == [[0, 1, 1], [2, 0, 3], [3, 4, 2]]
    assert renumber(torch.tensor([[4, 2], [2, 4]])).tolist() == [[1, 2], [2, 1]]


def _disk(shape: tuple[int, int], cy: float, cx: float, r: float) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return np.hypot(yy - cy, xx - cx) < r


def _fill_reference(m: np.ndarray) -> np.ndarray:
    """Upstream's loop: per label in order, the box's non-mask pixels not 4-connected to its border become the mask."""
    m = m.copy()
    for i in range(1, int(m.max()) + 1):
        y, x = np.nonzero(m == i)
        if not len(y):
            continue
        box = m[y.min() : y.max() + 1, x.min() : x.max() + 1]
        free = box != i
        seen = np.zeros_like(free)
        q = deque(
            (a, b)
            for a in range(box.shape[0])
            for b in range(box.shape[1])
            if free[a, b] and (a in (0, box.shape[0] - 1) or b in (0, box.shape[1] - 1))
        )
        for a, b in q:
            seen[a, b] = True
        while q:
            a, b = q.popleft()
            for c, d in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                if 0 <= c < box.shape[0] and 0 <= d < box.shape[1] and free[c, d] and not seen[c, d]:
                    seen[c, d] = True
                    q.append((c, d))
        box[free & ~seen] = i
    return m


def test_fill_holes_ring() -> None:
    s = (40, 40)
    ring = _disk(s, 20, 20, 12) & ~_disk(s, 20, 20, 5)
    m = torch.from_numpy(ring.astype(np.int64))
    assert fill_holes(m).numpy().tolist() == _disk(s, 20, 20, 12).astype(np.int64).tolist()


@pytest.mark.parametrize("inner_first", [False, True])
def test_fill_holes_nested_rings_follow_label_order(*, inner_first: bool) -> None:
    """A ring inside another ring's hole: the outer ring's fill overwrites it if it comes first, else the outer wins
    anyway (its fill runs later); upstream both ways ends with one disk of the outer label."""
    s = (48, 48)
    outer = _disk(s, 24, 24, 20) & ~_disk(s, 24, 24, 14)
    inner = _disk(s, 24, 24, 9) & ~_disk(s, 24, 24, 4)
    lo, li = (2, 1) if inner_first else (1, 2)
    m = np.zeros(s, np.int64)
    m[outer], m[inner] = lo, li
    out = fill_holes(torch.from_numpy(m)).numpy()
    assert out.tolist() == _fill_reference(m).tolist()
    assert out.tolist() == (_disk(s, 24, 24, 20) * lo).tolist()


def test_fill_holes_random_matches_reference() -> None:
    rng = np.random.default_rng(0)
    s = (64, 80)
    for _ in range(10):
        m = np.zeros(s, np.int64)
        for k in range(1, int(rng.integers(3, 9))):
            r1 = int(rng.integers(4, 16))
            cy, cx = rng.integers(0, s[0]), rng.integers(0, s[1])
            m[_disk(s, cy, cx, r1) & ~_disk(s, cy, cx, int(rng.integers(0, r1)))] = k
        m = renumber(torch.from_numpy(m))
        if int(m.max()) == 0:
            continue
        assert fill_holes(m).numpy().tolist() == _fill_reference(m.numpy()).tolist()


def _flows(shape: tuple[int, int], cells: list[tuple[int, int, int]]) -> tuple[torch.Tensor, np.ndarray]:
    """Unit flows (x 5, as the network) towards each disk's centre, logit +4 inside, -4 outside."""
    dp = np.zeros((2, *shape), np.float32)
    prob = np.full(shape, -4.0, np.float32)
    gt = np.zeros(shape, np.int64)
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    for i, (cy, cx, r) in enumerate(cells, 1):
        d = _disk(shape, cy, cx, r)
        v = np.stack([cy - yy, cx - xx])
        v /= np.maximum(np.hypot(*v), 1e-6)
        dp[:, d] = 5 * v[:, d]
        prob[d] = 4.0
        gt[d] = i
    return torch.from_numpy(np.concatenate([dp, prob[None]])), gt


@pytest.mark.parametrize("flow_threshold", [0.0, 0.4])
def test_masks_of_synthetic_flows(flow_threshold: float) -> None:
    f, gt = _flows((64, 96), [(20, 24, 10), (40, 70, 12)])
    m = masks(f, Params(flow_threshold=flow_threshold, cellprob_threshold=0.0, min_size=15, score_threshold=0.0))
    assert int(m.max()) == 2
    for i in (1, 2):
        a, b = m.numpy() == i, gt == i
        assert (a & b).sum() / (a | b).sum() > 0.9


def _flow_alone(cell: np.ndarray, niter: int) -> np.ndarray:
    """Unit flows `[2, H, W]` of one mask with nothing around it: heat from its centre, 0 outside."""
    y, x = np.nonzero(cell)
    centre = np.argmin((y - round(y.mean())) ** 2 + (x - round(x.mean())) ** 2)
    t = np.zeros((cell.shape[0] + 2, cell.shape[1] + 2))
    for _ in range(niter):
        t[y[centre] + 1, x[centre] + 1] += 1
        t[1:-1, 1:-1] = sum(np.roll(t, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1))[1:-1, 1:-1] * cell / 9
    g = np.stack([t[2:, 1:-1] - t[:-2, 1:-1], t[1:-1, 2:] - t[1:-1, :-2]])
    return g / (1e-60 + np.sqrt((g**2).sum(0))) * cell


def test_flow_check_ignores_touching_cells() -> None:
    """A large cell ringed by small ones, each with exactly its own flows: no cell has an error (upstream v4.3)."""
    m = np.zeros((72, 72), np.int64)
    for i in range(16):
        a = 2 * np.pi * i / 16
        m[_disk(m.shape, 36 + 25 * np.sin(a), 36 + 25 * np.cos(a), 5.5)] = i + 2
    m[_disk(m.shape, 36, 36, 21)] = 1
    m = renumber(torch.from_numpy(m)).numpy()
    ends = [np.nonzero(m == k) for k in range(1, 18)]
    niter = 2 * max(np.ptp(y) + np.ptp(x) + 4 for y, x in ends)
    dp = sum(_flow_alone(m == k, niter) for k in range(1, 18)) * 5
    assert np.array_equal(flow_qc(torch.from_numpy(m), torch.from_numpy(dp), 1e-9).numpy(), m)
    assert np.array_equal(host.flow_qc(m, dp, 1e-9), m)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(96, 128), (257, 101), (1100, 900)])
def test_the_kernel_along_the_flows_equals_torch(size: tuple[int, int]) -> None:
    """Every pixel's end point after 200 steps, flows that leave the image and large steps among them, bit for bit."""
    g = torch.Generator().manual_seed(0)
    v = F.interpolate(torch.randn(1, 2, 9, 7, generator=g), size, mode="bicubic")[0].cuda()
    v[:, 20:40, 30:50] *= 40
    yx = torch.ones(size, device="cuda").nonzero()
    im, pt = v.flip(0) / 50, torch.rand(len(yx), 2, generator=g).cuda() * 2 - 1
    want = pt.clone()[None, None]
    for _ in range(model.NITER):
        want = (want + F.grid_sample(im[None], want, align_corners=False).permute(0, 2, 3, 1)).clamp_(-1, 1)
    ops = cellpose_ops.load(im.device)
    assert torch.equal(cellpose_ops.follow(ops, im, pt, model.NITER), want[0, 0])
    assert torch.equal(model.follow(v, yx, ops), model.follow(v, yx))


@pytest.mark.gpu
@pytest.mark.parametrize("float64_max", [0, 1 << 30], ids=["float32", "float64"])
def test_the_flow_check_kernel_equals_torch(float64_max: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Touching blobs of random labels: the same heat, bit for bit, and the same masks for a threshold between them."""
    g = torch.Generator().manual_seed(0)
    seeds = torch.randint(0, 200, (60, 2), generator=g)
    yx = torch.stack(torch.meshgrid(torch.arange(200), torch.arange(200), indexing="ij"), -1).reshape(-1, 2)
    distance, nearest = torch.cdist(yx.double(), seeds.double()).min(1)
    m = renumber(torch.where(distance < 14, nearest + 1, 0).view(200, 200)).cuda()
    dp = torch.randn(2, 200, 200, generator=g).cuda()
    monkeypatch.setattr(model, "QC_FLOAT64_MAX", float64_max)
    ops, heats = cellpose_ops.load(m.device), []
    real = cellpose_ops.diffuse

    def record(lib, centre, near, heat, width, steps):  # noqa: PLR0913, PLR0917 - as the real one
        by = torch.tensor([0, -width, width, -1, 1, -width - 1, -width + 1, width - 1, width + 1], device="cuda")
        same = torch.stack([torch.ones_like(near)] + [near >> i & 1 for i in range(8)]).to(heat.dtype)
        want, source = heat.clone(), centre[near > 255]
        for _ in range(steps):
            want[source] += 1
            want[centre] = (want[centre + by[:, None]] * same).sum(0) / 9
        heats.append((real(lib, centre, near, heat, width, steps), want))
        return heats[-1][0]

    monkeypatch.setattr(cellpose_ops, "diffuse", record)
    got, want = flow_qc(m, dp, 1.08, ops), flow_qc(m, dp, 1.08)
    assert torch.equal(got, want)
    assert 0 < int(got.max()) < int(m.max())
    assert torch.equal(*heats[0])
    assert heats[0][0].dtype == (torch.float64 if float64_max else torch.float32)


def test_instances() -> None:
    m = torch.zeros(8, 10, dtype=torch.long)
    m[1:3, 2:5] = 1
    m[5:8, 6:10] = 2
    prob = torch.where(m == 2, 3.0, torch.where(m == 1, 1.0, -3.0))
    d = instances(m, prob, 0.0)
    assert d["boxes"].tolist() == [[6, 5, 10, 8], [2, 1, 5, 3]]
    assert d["scores"].tolist() == pytest.approx(
        [torch.sigmoid(torch.tensor(3.0)).item(), torch.sigmoid(torch.tensor(1.0)).item()]
    )
    assert d["labels"].tolist() == [0, 0]
    assert d["label_map"].dtype == torch.int32
    assert torch.equal(d["label_map"], torch.where(m > 0, 3 - m, 0))  # 1: the best score
    best = instances(m, prob, 0.8)
    assert len(best["scores"]) == 1
    assert torch.equal(best["label_map"], (m == 2).int())
    assert not instances(torch.zeros_like(m), prob, 0.0)["label_map"].any()
    for t, p in ((m, 0.0), (m, 0.8), (torch.zeros_like(m), 0.0)):
        want, got = instances(t, prob, p), host.instances(t.numpy(), prob.numpy(), p)
        assert np.array_equal(got["label_map"], want["label_map"])
        assert got["label_map"].dtype == np.int32


@pytest.mark.parametrize("kind", ["torch", "numpy"])
def test_masks_are_built_from_the_label_map_when_read(kind: str, tmp_path: Path) -> None:
    label_map = torch.tensor([[1, 1, 0], [0, 3, 2], [3, 3, 2]], dtype=torch.int32)
    want = torch.stack([label_map == i for i in (1, 2, 3)]).numpy()

    def result() -> DetectionResult:
        r = DetectionResult(
            boxes=torch.zeros(3, 4),
            scores=torch.tensor([0.9, 0.8, 0.7]),
            labels=torch.zeros(3, dtype=torch.long),
            masks=None,
            class_names=("cell",),
            model="test",
            backend=Backend("portable", "cpu", "float32"),
            label_map=label_map,
        )
        return arrays.convert(r, kind)

    r = result()
    r.save(tmp_path / "cells.json")
    assert len(json.loads((tmp_path / "cells.json").read_text())) == 3
    for unread in (r, copy.copy(r), *([r.cpu()] if kind == "torch" else [])):
        assert "masks" not in repr(unread)
        assert "masks" not in vars(unread)
    keep = r.scores > 0.75
    for index in (0, -1, slice(1, 3), keep, [2, 2, 0]):
        rows = [index] if isinstance(index, int) else index
        for whole in (r, result()):  # `r.masks` is read below: both ways of selecting
            part = whole[index]
            assert np.array_equal(part.masks, want[arrays.to_numpy(rows) if arrays.is_tensor(rows) else rows])
            assert part.label_map is None
        assert np.array_equal(r.masks, want)
    assert np.array_equal(result().numpy()["masks"], want)
    assert np.array_equal(result().to_list()[1]["mask"], want[1])
    assert np.array_equal(pickle.loads(pickle.dumps(result())).masks, want)  # noqa: S301 - own bytes
    with pytest.raises(AttributeError, match="label_maps"):
        _ = r.label_maps
