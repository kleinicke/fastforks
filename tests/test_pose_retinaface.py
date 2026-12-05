"""Weight-free checks of RetinaFace's anchors, merged heads, upsampling, decoding and NMS against upstream's rules."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastforks import pose
from fastforks._core.errors import WeightsError
from fastforks.kernels import cudnn_hacc
from fastforks.pose.models.retinaface import mlx as host
from fastforks.pose.models.retinaface import model as rf
from fastforks.pose.models.retinaface.net import HEAD, _up


def _prior_box(h: int, w: int) -> torch.Tensor:
    """facexlib `PriorBox.forward` (normalised cx, cy, w, h), loop for loop."""
    anchors = []
    for step, sizes in zip(rf.STEPS, rf.MIN_SIZES, strict=True):
        for i, j in itertools.product(range(math.ceil(h / step)), range(math.ceil(w / step))):
            for s in sizes:
                anchors += [(j + 0.5) * step / w, (i + 0.5) * step / h, s / w, s / h]
    return torch.tensor(anchors).view(-1, 4)


@pytest.mark.parametrize(("h", "w"), [(64, 96), (70, 45)])
def test_anchors_are_upstream_priors_in_pixels(h: int, w: int):
    got = rf.anchors(h, w, torch.device("cpu"))
    want = _prior_box(h, w) * torch.tensor([w, h, w, h])
    assert got.shape == want.shape
    assert torch.allclose(got, want, rtol=1e-6, atol=1e-4)


def test_split_is_upstream_heads_permute_view():
    g = torch.Generator().manual_seed(0)
    maps = tuple(torch.randn(1, HEAD, n, n + 1, generator=g) for n in (4, 2, 1))
    logits, box, lms = rf.split(maps)

    def head(c0: int, c1: int, k: int) -> torch.Tensor:  # upstream ClassHead / BboxHead / LandmarkHead.forward
        return torch.cat([m[:, c0:c1].permute(0, 2, 3, 1).reshape(1, -1, k) for m in maps], 1)[0]

    assert torch.equal(logits, head(0, 4, 2))
    assert torch.equal(box, head(4, 12, 4))
    assert torch.equal(lms, head(12, 32, 10))


@pytest.mark.parametrize("size", [(9, 7), (8, 8), (5, 12)])
def test_upsampling_is_interpolate_to_size(size: tuple[int, int]):
    x = torch.randn(1, 2, (size[0] + 1) // 2, (size[1] + 1) // 2)
    like = torch.empty(1, 2, *size)
    assert torch.equal(_up(x, like), F.interpolate(x, size=size, mode="nearest"))


def test_one_confident_anchor_decodes_to_its_box_and_landmarks():
    h, w = 32, 32
    maps = tuple(torch.zeros(1, HEAD, math.ceil(h / s), math.ceil(w / s)) for s in rf.STEPS)
    maps[0][0, :4] = torch.tensor([5.0, -5.0, 5.0, -5.0])[:, None, None]  # every anchor: background
    maps[0][0, 2:4, 1, 2] = torch.tensor([-5.0, 5.0])  # cell (1, 2), anchor 1 (side 32): a face
    maps[0][0, 8:12, 1, 2] = torch.tensor([1.0, -1.0, 0.0, math.log(2) / 0.2])  # shift (3.2, -3.2), height x 2
    maps[0][0, 22:32, 1, 2] = torch.arange(10.0)
    for m in maps[1:]:
        m[0, 0:4] = torch.tensor([5.0, -5.0, 5.0, -5.0])[:, None, None]
    out = rf.faces(maps, h, w, 0.5, 0.4)
    cx, cy = 2.5 * 8 + 3.2, 1.5 * 8 - 3.2
    assert torch.allclose(out["boxes"], torch.tensor([[cx - 16, cy - 32, cx + 16, cy + 32]]), atol=1e-4)
    want = torch.tensor([20.0, 12.0]) + torch.arange(10.0).view(5, 2) * 0.1 * 32
    assert torch.allclose(out["keypoints"][0], want, atol=1e-4)
    assert out["keypoint_scores"].shape == (1, 5)
    assert torch.allclose(out["scores"], torch.sigmoid(torch.tensor([10.0])))


def test_nms_drops_boxes_a_kept_one_overlaps():
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 0.0, 11.0, 10.0], [8.0, 0.0, 18.0, 10.0]])
    assert rf.nms(boxes, 0.4).tolist() == [0, 2]
    assert rf.nms(boxes[:0], 0.4).tolist() == []


def test_numpy_decoding_of_the_cells_above_a_threshold_is_the_full_decoding_filtered():
    g = torch.Generator().manual_seed(1)
    maps = tuple(torch.randn(2, HEAD, 64 // s, 96 // s, generator=g) for s in rf.STEPS)
    arrays = tuple(m.numpy() for m in maps)
    want = rf.decode(maps, 64, 96)
    for i in range(2):
        every = host.decode(arrays, i, -1.0)
        for got, full in zip(every, want, strict=True):  # the torch decoding of all of them, to float rounding
            torch.testing.assert_close(torch.from_numpy(got), full[i], rtol=1e-5, atol=1e-4)
        threshold = float(np.median(every[0]))
        keep = every[0] > threshold
        assert 0 < keep.sum() < len(keep)
        for got, full in zip(host.decode(arrays, i, threshold), every, strict=True):
            assert got.dtype == np.float32
            assert np.array_equal(got, full[keep])
        assert [len(v) for v in host.decode(arrays, i, 2.0)] == [0, 0, 0]


@pytest.mark.gpu
@pytest.mark.parametrize("count", [0, 1, 33, 256, 257, 1037])
def test_bounded_nms_preserves_order(count: int) -> None:
    from fastforks.kernels import box_nms  # noqa: PLC0415
    from fastforks.pose.models.retinaface.model import nms  # noqa: PLC0415

    rng = torch.Generator(device="cuda").manual_seed(51)
    start, size = torch.rand(2, count, 2, generator=rng, device="cuda").unbind()
    xyxy = torch.cat((start, start + size * 0.4), dim=1)
    if count:
        xyxy[2::3] = xyxy[0].clone()
        xyxy[::17, 2:] = xyxy[::17, :2]  # zero-area candidates
    expected = nms(xyxy.cpu(), 0.42).cuda()
    torch.testing.assert_close(box_nms.indices(xyxy, 0.42), expected)


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.usefixtures("graph_lifecycle")
def test_kernels_graph_replays_network_and_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kernels replays the decoded anchors of a repeated shape from a CUDA graph: eager values, new outputs, opt-out."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    monkeypatch.setattr(cudnn_hacc, "BUILD_AFTER", 0)  # plans on the first call, the graph on the second
    monkeypatch.setattr(cudnn_hacc, "CAPTURE_AFTER", 1)
    try:
        model = pose.load("retinaface-mobilenet0.25", mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"retinaface weights not available: {e}")
    r = model._runner
    cache = r.graphs.cache
    assert cache is not None
    g = torch.Generator().manual_seed(0)
    a, b = (torch.rand(1, 3, 96, 160, generator=g).cuda() for _ in range(2))
    with torch.inference_mode():
        want_a, want_b = rf.Portable.decoded(r, a), rf.Portable.decoded(r, b)
        r.decoded(a)  # first call: eager
        assert not cache.graphs
        first = r.decoded(a)  # captures
        assert len(cache.graphs) == 1
        second = r.decoded(b)  # replay with new data; `first` must not change
    for got, want in ((first, want_a), (second, want_b)):
        for x, y in zip(got, want, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert first[0].data_ptr() != second[0].data_ptr()
    model.release_graphs()
    assert not cache.graphs
    off = pose.load("retinaface-mobilenet0.25", mode="kernels", device="cuda", cuda_graphs=False)
    assert off._runner.graphs.cache is None
