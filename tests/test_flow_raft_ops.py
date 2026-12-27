"""`flow._raft` (shared by RAFT, SEA-RAFT, FlowSeek, ReCoVER) against direct definitions."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fastforks.flow import _raft
from fastforks.flow._raft import (
    convex_upsample,
    coords_grid,
    corr_lookup,
    corr_pyramid,
    kernel_flow_lookup,
    kernel_lookup,
)
from fastforks.kernels import raft_flow


@pytest.mark.parametrize("factor", [2, 4, 8])
def test_convex_upsample_is_the_weighted_neighbourhood(factor: int) -> None:
    """Output pixel (y * k + i, x * k + j) = k * sum over the 3x3 neighbours of (y, x) of softmax weights times flow."""
    torch.manual_seed(0)
    b, c, h, w = 2, 2, 5, 7
    flow, mask = torch.randn(b, c, h, w), torch.randn(b, 9 * factor * factor, h, w)
    got = convex_upsample(flow, mask, factor)
    pad = F.pad(flow, (1, 1, 1, 1))
    weights = torch.softmax(mask.view(b, 9, factor, factor, h, w), dim=1)
    want = torch.zeros(b, c, h * factor, w * factor)
    for n in range(9):
        dy, dx = divmod(n, 3)
        near = pad[:, :, dy : dy + h, dx : dx + w]  # [B, C, h, w]
        part = weights[:, n][:, None] * near[:, :, None, None]  # [B, C, k, k, h, w]
        want += factor * part.permute(0, 1, 4, 2, 5, 3).reshape(b, c, h * factor, w * factor)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_corr_lookup_reads_the_pyramid_at_integer_offsets() -> None:
    """Level l holds fmap1 . (fmap2 halved l times) / sqrt(C); at integer centres the windows are plain reads."""
    torch.manual_seed(0)
    b, c, h, w, levels, radius = 1, 16, 6, 8, 3, 1
    fmap1, fmap2 = torch.randn(b, c, h, w), torch.randn(b, c, h, w)
    pyramid = corr_pyramid(fmap1, fmap2, levels)
    assert [p.shape[-2:] for p in pyramid] == [(6, 8), (3, 4), (1, 2)]
    want0 = torch.einsum("bchw,bcyx->bhwyx", fmap1, fmap2) / c**0.5
    torch.testing.assert_close(pyramid[0].view(b, h, w, h, w), want0, rtol=1e-5, atol=1e-5)
    coords = torch.stack(torch.meshgrid(torch.arange(w), torch.arange(h), indexing="xy"))[None].float()
    windows = corr_lookup(pyramid[:1], coords, radius)  # [B, 9, h, w], window index = (dx + r) * side + (dy + r)
    side = 2 * radius + 1
    for y, x in ((2, 3), (4, 6)):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                i = (dx + radius) * side + (dy + radius)
                torch.testing.assert_close(windows[0, i, y, x], want0[0, y, x, y + dy, x + dx], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("h", "w"), [(24, 32), (9, 8)])
def test_window_corr_is_the_pyramid_lookup(h: int, w: int) -> None:
    """Without the volume (patch gathers) and with per-level volumes: `corr_lookup` over `corr_pyramid`'s windows.

    Off-grid centres, some outside the map (zeros padding), and at 9 x 8 levels down to 1 x 1 (grid_sample's rule).
    """
    from fastforks.flow._raft import level_volume, window_corr, window_lookup  # noqa: PLC0415

    torch.manual_seed(0)
    b, c, levels, radius = 2, 16, 4, 4
    fmap1, fmap2 = torch.randn(b, c, h, w), torch.randn(b, c, h, w)
    coords = torch.rand(b, 2, h, w) * torch.tensor([w + 6.0, h + 6.0]).view(1, 2, 1, 1) - 3
    maps = [fmap2]
    for _ in range(levels - 1):
        maps.append(F.interpolate(maps[-1], scale_factor=0.5, mode="bilinear", align_corners=False))
    volumes = {level: level_volume(fmap1, maps[level]) for level in range(levels)}
    with_volumes = window_corr(fmap1, maps, coords, radius, volumes)
    windowed = window_lookup(fmap1, fmap2, levels, radius)(coords)
    torch.testing.assert_close(windowed, with_volumes, rtol=1e-5, atol=1e-5)
    if min(h, w) >> (levels - 1) > 1:  # corr_lookup divides by (size - 1)
        torch.testing.assert_close(
            corr_lookup(corr_pyramid(fmap1, fmap2, levels), coords, radius), windowed, rtol=1e-5, atol=1e-5
        )


def test_pooled_pyramid_matches_dense_volume() -> None:
    """Average-pool the actual correlation volume, preserving the original row order."""
    gen = torch.Generator().manual_seed(5356)
    a, b = torch.randn(2, 2, 13, 19, 17, generator=gen)
    expected = (a.flatten(2).transpose(1, 2) @ b.flatten(2)).div_(13**0.5).reshape(-1, 1, 19, 17)
    for level in _raft.pooled_pyramid(a, b, 4):
        torch.testing.assert_close(level, expected, rtol=0, atol=0)
        expected = F.avg_pool2d(expected, 2, 2)


@pytest.mark.parametrize("dynamic", [False, True])
def test_export_pooled_pyramid(tmp_path: Path, *, dynamic: bool) -> None:
    """Grouping query columns as channels preserves the order for every item in the batch."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")

    class Pool(torch.nn.Module):
        def forward(self, pair: torch.Tensor) -> list[torch.Tensor]:
            a, b = pair.chunk(2, dim=1)
            return _raft.pooled_pyramid(a, b, 4)

    model = Pool().eval()
    gen = torch.Generator().manual_seed(56)
    inputs = torch.randn(2, 16, 17, 19, generator=gen)
    shapes = ({0: torch.export.Dim("batch", min=1, max=4)},) if dynamic else None
    path = tmp_path / "pool.onnx"
    torch.onnx.export(model, (inputs,), path, dynamo=True, dynamic_shapes=shapes)
    graph = onnx.load(path).graph
    first_pool = next(node for node in graph.node if node.op_type == "AveragePool")
    info = next(x for x in graph.value_info if x.name == first_pool.input[0])
    assert info.type.tensor_type.shape.dim[1].dim_value == inputs.shape[-1]
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for n in (1, 3) if dynamic else (2,):
        pair = torch.randn(n, 16, 17, 19, generator=gen)
        actual = session.run(None, {session.get_inputs()[0].name: pair.numpy()})
        for arr, expected in zip(actual, model(pair), strict=True):
            torch.testing.assert_close(torch.from_numpy(arr), expected, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("family", ["raft", "memflow"])
def test_export_pooled_lookup(tmp_path: Path, family: str) -> None:
    """Read each level once, including windows that cross all four borders on odd-sized grids."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from fastforks.flow.models.memflow.net import CorrBlock  # noqa: PLC0415
    from fastforks.flow.models.raft import net  # noqa: PLC0415

    class Lookup(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
            if family == "raft":
                return net._lookup(_raft.pooled_pyramid(a, b, 4), coords, 4)
            return CorrBlock(a, b)(coords)

    model = Lookup().eval()
    gen = torch.Generator().manual_seed(57)
    a, b = torch.randn(2, 2, 8, 17, 25, generator=gen)
    coords = torch.randn(2, 2, 17, 25, generator=gen) * 11 + 9
    path = tmp_path / "lookup.onnx"
    torch.onnx.export(model, (a, b, coords), path, dynamo=True)
    ops = [node.op_type for node in onnx.load(path).graph.node]
    assert "GridSample" not in ops
    assert ops.count("GatherElements") == 4
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for grid in (coords, coords + 1):
        inputs = {k.name: t.numpy() for k, t in zip(session.get_inputs(), (a, b, grid), strict=True)}
        (actual,) = session.run(None, inputs)
        torch.testing.assert_close(torch.from_numpy(actual), model(a, b, grid), atol=2e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(("batch", "height", "launches"), [(2, 256, 1), (2, 257, 2), (1, 257, 1), (2, 32, 0)])
def test_vector_pool_keeps_images_separate(batch: int, height: int, launches: int, monkeypatch: pytest.MonkeyPatch):
    """Odd final rows are not paired with the next image. Odd columns are dropped in both paths."""
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = type(raft_flow.load(device))
    launch = kernel.launch
    seen = []

    def spy(self, name, *args, **kwargs):
        seen.append(name)
        return launch(self, name, *args, **kwargs)

    monkeypatch.setattr(kernel, "launch", spy)
    x = torch.randn(batch, height, 129, 64, dtype=torch.float16, device=device).permute(0, 3, 1, 2)
    x[:, :, -1] = 100
    actual = raft_flow.pool2x(x)
    assert torch.equal(actual, F.avg_pool2d(x, 2))
    assert actual.is_contiguous(memory_format=torch.channels_last)
    assert seen == ["avgpool2"] * launches


@pytest.mark.gpu
def test_vector_pool_rejects_misaligned_storage(monkeypatch: pytest.MonkeyPatch):
    if not torch.cuda.is_available() or torch.version.hip:
        pytest.skip("requires CUDA")
    monkeypatch.setattr(raft_flow, "load", lambda _dev: pytest.fail("unaligned vector read"))
    storage = torch.randn(256 * 128 * 64 + 1, dtype=torch.float16, device="cuda")
    x = storage[1:].view(1, 256, 128, 64).permute(0, 3, 1, 2)
    assert torch.equal(raft_flow.pool2x(x), F.avg_pool2d(x, 2))


def test_feature_pyramid_stops_at_last_requested_level():
    # The next pool would be invalid. A four-level lookup consumes exactly these four tensors.
    x = torch.randn(2, 16, 8, 15)
    levels = raft_flow.feature_pyramid(x, 4)
    assert len(levels) == 4
    expected = x.half().contiguous(memory_format=torch.channels_last)
    for i, level in enumerate(levels):
        if i:
            expected = F.avg_pool2d(expected, 2)
        assert torch.equal(level, expected)
        assert level.is_contiguous(memory_format=torch.channels_last)


@pytest.mark.gpu
@pytest.mark.parametrize("move", [0.3, 20.0])  # neighbours share their windows; far apart and over the border
@pytest.mark.parametrize(("channels", "levels"), [(128, 1), (256, 1), (256, 4), (384, 4), (1024, 4)])
def test_kernel_lookup_matches_the_volume(channels: int, levels: int, move: float) -> None:
    """The windows without a volume equal those of the float32 volume, up to fp16 pooling and output."""
    torch.manual_seed(0)
    fmap1, fmap2 = torch.randn(2, 2, channels, 19, 21, device="cuda").half()  # a batch of two, odd cells
    coords = coords_grid(2, 19, 21, fmap1.device) + move * torch.randn(2, 2, 19, 21, device="cuda")
    got = kernel_lookup(fmap1, fmap2, levels)(coords)
    want = corr_lookup(corr_pyramid(fmap1.float(), fmap2.float(), levels), coords, 4)
    assert got.is_contiguous(memory_format=torch.channels_last) or got.shape[1] % 8
    torch.testing.assert_close(got.float(), want, rtol=0, atol=4e-3)  # |corr| < 8


@pytest.mark.gpu
@torch.inference_mode()
def test_kernel_lookup_reads_channel_slices() -> None:
    """Feature maps that are some channels of a wider channels-last map."""
    wide = torch.randn(2, 192, 12, 17, device="cuda").to(torch.float16, memory_format=torch.channels_last)
    slices, flow = wide[:, 64:].chunk(2), torch.randn(1, 2, 12, 17, device="cuda") * 3
    want = kernel_flow_lookup(*(f.contiguous() for f in slices))(flow)
    assert torch.equal(kernel_flow_lookup(*slices)(flow), want)
