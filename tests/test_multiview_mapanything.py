"""MapAnything stages its two transformer stacks with their original, distinct LayerScale precisions."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fastforks._core.errors import OptionsError
from fastforks._core.kernels import linear
from fastforks.kernels import map_geometry
from fastforks.multiview.models.mapanything import mlx, model


def test_stream_requires_cuda_before_checkpoint_load() -> None:
    ctx = SimpleNamespace(params=model.Params(long_side=518, stream=True), device=torch.device("cpu"))
    with pytest.raises(OptionsError, match="stream=True requires CUDA"):
        model.Portable(ctx)  # ty: ignore[invalid-argument-type]


def test_prepared_blocks_replace_the_checkpoint_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build just the shapes of the full checkpoint. No network download or GPU allocation.
    with torch.device("meta"):
        net = model.Net()
    monkeypatch.setattr(model, "_net", lambda _ctx: net)
    ctx = SimpleNamespace(
        params=model.Params(long_side=518, stream=False), device=torch.device("meta"), dtype="float16"
    )
    runner = model.Portable(ctx)  # ty: ignore[invalid-argument-type]
    assert len(runner.enc) == runner.enc_count == 24
    assert len(runner.info) == runner.info_count == 16
    assert not net.encoder.model.blocks
    assert not net.info_sharing.self_attention_blocks
    assert all(p.numel() for p in net.parameters())
    assert runner.enc[0].wqkv.shape == (3 * model.DIM, model.DIM)
    assert runner.info[-1].g1.dtype == torch.float32


def test_glu_rows_fallback_matches_packed_swiglu() -> None:
    # Kernels keeps w12 / b12 in vit_gemm.swiglu_rows order; its non-epilogue path must undo that order.
    gen = torch.Generator().manual_seed(3)
    x, w, b = (torch.randn(s, generator=gen) for s in ((5, 16), (64, 16), (64,)))
    rows = model._w12_order("3.mlp.w12.weight", w, glu_rows=True)
    assert model._w12_order("3.mlp.w3.weight", w, glu_rows=True) is w
    got = model.Kernels.swiglu_in(None, x, rows, model._w12_order("mlp.w12.bias", b, glu_rows=True))  # ty: ignore[invalid-argument-type]
    gate, up = torch.nn.functional.linear(x, w, b).chunk(2, -1)
    torch.testing.assert_close(got, torch.nn.functional.silu(gate) * up, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(("src", "dst"), [((392, 518), (120, 160)), ((518, 350), (301, 203)), ((14, 28), (97, 211))])
def test_mlx_nearest_matches_torch(src: tuple[int, int], dst: tuple[int, int]) -> None:
    # the MLX runner resizes the mask back to the input size on the host, picking torch's pixels
    a = np.arange(2 * math.prod(src), dtype=np.float32).reshape(2, *src)
    want = torch.nn.functional.interpolate(torch.from_numpy(a)[:, None], dst, mode="nearest")[:, 0]
    np.testing.assert_array_equal(mlx.nearest(a, dst), want.numpy())


@pytest.mark.gpu
@pytest.mark.parametrize("glu_rows", [False, True])
def test_staged_block_order_and_precision(monkeypatch: pytest.MonkeyPatch, *, glu_rows: bool) -> None:
    monkeypatch.setattr(model, "DIM", 8)
    enc = torch.nn.ModuleList([model._Block(), model._Block()])
    info = torch.nn.ModuleList([model._Block()])
    dev = torch.device("cuda")
    for i, block in enumerate([*enc, *info]):
        # Values distinguish blocks after buffer reuse; retain sub-half precision in info-sharing LayerScale.
        block.ls1.gamma.data.fill_(i + 0.1234567)
    host = model._host_blocks(enc, info, torch.float16, glu_rows=glu_rows)
    resident = model._resident(enc, torch.float16, dev, info=False, glu_rows=glu_rows) + model._resident(
        info, torch.float16, dev, info=True, glu_rows=glu_rows
    )
    for _ in range(2):
        for expected, state in zip(resident, host.run(dev), strict=True):
            actual = model._Blk({k.partition(".")[2]: v for k, v in state.items()})
            for got, want in ((actual.g1, expected.g1), (actual.w12, expected.w12), (actual.n2[0], expected.n2[0])):
                torch.testing.assert_close(got, want, atol=0, rtol=0)
    assert resident[0].g1.dtype == torch.float16
    assert resident[-1].g1.dtype == torch.float32
    assert len(host.dev) == 2


@pytest.mark.gpu
def test_dense_projection_preserves_all_channels_and_pixel_tails() -> None:
    # Exactly representable products and sums make every pixel comparable without rounding tolerances.
    rng = torch.Generator(device="cuda").manual_seed(5)
    features = torch.randint(-64, 64, (3, 128, 19, 29), device="cuda", generator=rng).half().div_(16)
    features = features.contiguous(memory_format=torch.channels_last)
    weight = torch.randint(-64, 64, (6, 128), device="cuda", generator=rng).float().div_(32)
    bias = torch.arange(6, device="cuda").float().div_(16)
    result = map_geometry.project(features, weight, bias)
    want = torch.nn.functional.linear(features.permute(0, 2, 3, 1).float(), weight, bias)
    torch.testing.assert_close(result, want, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("planar", [False, True])
def test_geometry_windows_match_torch_with_invalid_points(*, planar: bool) -> None:
    rng = torch.Generator(device="cuda").manual_seed(9)
    points = torch.randn((2, 71, 105, 3), device="cuda", generator=rng)
    # The second view is piecewise planar with a depth step and invalid neighbors on its boundary.
    y, x = torch.meshgrid(
        torch.linspace(-1, 1, 71, device="cuda"), torch.linspace(-1, 1, 105, device="cuda"), indexing="ij"
    )
    z = 2 + 0.01 * x + (x > 0.15) * 2
    points[1] = torch.stack((x * z, y * z, z), -1)
    points[:, 10:12, 10, :] = float("nan")
    if planar:
        points = points.permute(0, 3, 1, 2).contiguous().permute(0, 2, 3, 1)
    depth = points[..., 2]
    mask = torch.rand(depth.shape, device="cuda", generator=rng) > 0.15
    want = model.edge_mask(points, depth, mask)
    actual = map_geometry.edge_mask(points, depth, mask, math.radians(model.EDGE_NORMAL_DEG), model.EDGE_DEPTH_RTOL)
    torch.testing.assert_close(actual, want, atol=0, rtol=0)


@pytest.mark.gpu
def test_angular_cutoff_preserves_float32_arccos_rounding() -> None:
    angle = math.radians(model.EDGE_NORMAL_DEG)
    cosine = math.cos(angle)
    center_bits = torch.tensor(cosine, dtype=torch.float32).view(torch.int32).item()
    dot = (torch.arange(-32, 33, dtype=torch.int32, device="cuda") + int(center_bits)).view(torch.float32)
    normals = torch.zeros((dot.numel(), 1, 3, 4), device="cuda")
    normals[..., 0] = normals[..., 3] = 1
    normals[:, 0, 0, 0] = dot
    normals[:, 0, 0, 1] = (1 - dot.square()).sqrt()
    edges = torch.empty(normals.shape[:-1], dtype=torch.bool, device="cuda")
    map_geometry.load(edges.device).launch(
        "angle_edge", *linear(edges.numel()), normals, edges, 1, 3, edges.numel(), angle, cosine, 1
    )
    torch.testing.assert_close(edges[:, 0, 1], dot.acos() > angle, atol=0, rtol=0)


@pytest.mark.gpu
@torch.inference_mode()
def test_fp32_projection_writes_partial_chunk_across_views() -> None:
    rng = torch.Generator(device="cuda").manual_seed(23)
    pixels = torch.randn(3, 257, 341, 128, device="cuda", generator=rng, dtype=torch.float16)
    weight = torch.randn(6, 128, device="cuda", generator=rng)
    bias = torch.randn(6, device="cuda", generator=rng)
    runner = object.__new__(model.Portable)
    runner.head_w, runner.head_b = weight, bias
    rows = pixels.flatten(0, 2)
    chunks = [torch.nn.functional.linear(chunk.float(), weight, bias) for chunk in rows.split(1 << 18)]
    expected = torch.cat(chunks).view(3, 257, 341, 6)
    actual = runner.project_head(pixels.permute(0, 3, 1, 2))
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
