"""RT-DETR position and anchor reuse must preserve export, shape changes and CUDA stream ownership."""

from __future__ import annotations

import pytest
import torch

from fastforks._core.upload import capture_uploads
from fastforks.detection import _rtdetr as rt


def test_dynamic_tables_stay_in_the_exported_network():
    class Tables(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pos = rt.PositionTable()
            self.grid = rt.AnchorTable()

        def forward(self, x):
            return self.pos(x), *self.grid([x.shape[-2:]], x)

    net = Tables()
    x = torch.empty(1, 16, 5, 7)
    with torch.inference_mode():
        exported = torch.export.export(
            net, (x,), dynamic_shapes=({2: torch.export.Dim("h"), 3: torch.export.Dim("w")},)
        )
        y = torch.empty(1, 16, 6, 8)
        torch.testing.assert_close(exported.module()(y), net(y), rtol=0, atol=0)
        assert net.pos._last is None
        assert net.grid._last is None


@pytest.mark.gpu
@torch.inference_mode()
def test_detector_tables_reuse_only_the_same_geometry_and_stream():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    x = torch.empty(1, 256, 20, 20, device="cuda", dtype=torch.float16)
    position, grid = rt.PositionTable(), rt.AnchorTable()
    shapes = [(80, 80), (40, 40), (20, 20)]
    pos, pair = position(x), grid(shapes, x)
    assert position(x.expand(3, -1, -1, -1)) is pos
    assert grid(shapes.copy(), x) is pair
    torch.testing.assert_close(pos, rt.sincos_position(20, 20, 256, x.device).half(), rtol=0, atol=0)
    torch.testing.assert_close(pair, rt.anchors(shapes, x.device), rtol=0, atol=0)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        assert position(x) is not pos
        assert grid(shapes, x) is not pair
    stream.synchronize()
    y = x.view(1, 256, 10, 40)
    torch.testing.assert_close(position(y), rt.sincos_position(10, 40, 256, x.device).half(), rtol=0, atol=0)
    assert position(y.float()).dtype == torch.float32
    shapes.reverse()
    torch.testing.assert_close(grid(shapes, x), rt.anchors(shapes, x.device), rtol=0, atol=0)


@pytest.mark.gpu
@torch.inference_mode()
def test_detector_tables_skip_capture_and_oversized_grids(monkeypatch: pytest.MonkeyPatch):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    x = torch.empty(1, 32, 8, 8, device="cuda")
    position, grid = rt.PositionTable(), rt.AnchorTable()
    shapes = [(8, 8)]
    pos, pair = position(x), grid(shapes, x)
    with monkeypatch.context() as mp:
        mp.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert position(x) is not pos
        assert grid(shapes, x) is not pair
        with capture_uploads() as held:  # our captures: the graph reads the eager call's tables and keeps them
            assert position(x) is pos
            assert grid(shapes, x) is pair
        assert [t is u for t, u in zip(held, (pos, *pair), strict=True)] == [True] * 3
    monkeypatch.setattr(rt, "_TABLE_BYTES", 1)
    position(x[..., :7])
    grid([(8, 7)], x)
    assert position(x) is pos
    assert grid(shapes, x) is pair
