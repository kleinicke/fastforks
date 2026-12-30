"""ReSplat: the card, the network size, the kNN, the SH rotation, quaternions and the plain-PyTorch rasterizer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastforks._core import registry
from fastforks._core.half import fp16_accumulate
from fastforks.kernels import gsraster, knn_attention
from fastforks.multiview import _render as render
from fastforks.multiview.models.resplat import model
from fastforks.multiview.models.resplat.net import point_transformer
from fastforks.multiview.models.resplat.net.point_transformer import KNNAttention, TransformerBlock, knn_query


def _rotations(n: int, seed: int = 0) -> torch.Tensor:
    q = torch.linalg.qr(torch.randn(n, 3, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))[0]
    return q * torch.linalg.det(q).sign()[:, None, None]


def _params(**kw: object) -> model.Params:
    base = {
        "vit": "vits", "channels": 256, "latent": 4, "fixed_latent": True, "gaussians_per_point": 1,
        "same_points": False, "lowest": 8, "size_multiple": 32, "train_size": (256, 448), "near": 0.01, "far": 200.0,
        "long_side": 0, "iters": 2,
    }  # fmt: skip
    return model.Params(**(base | kw))  # type: ignore[arg-type]


def test_card() -> None:
    cards = registry.cards("multiview")
    card, variant = cards["resplat-small-dl3dv"]
    assert "gaussians" in variant.outputs
    assert card.licence.weights == "MIT"
    base, base_variant = cards["resplat-base-re10k"]
    assert base.variant_licence(base_variant).weights == "CC-BY-NC-4.0"


def test_network_size() -> None:
    assert model.network_size(256, 448, _params()) == (256, 448)
    assert model.network_size(120, 160, _params(long_side=256)) == (192, 256)
    assert model.network_size(4, 1000, _params(long_side=128, size_multiple=16)) == (16, 128)


def test_knn_matches_exact_distances() -> None:
    """The pooled search finds the exact neighbour distances (a far dense cluster, sparse points)."""
    g = torch.Generator().manual_seed(0)
    p = torch.cat((torch.randn(1500, 3, generator=g) * 1e-3 + 50.0, torch.randn(500, 3, generator=g)))
    d = ((p[:, None] - p[None]) ** 2).sum(-1)
    want = d.topk(8, dim=1, largest=False)[0]  # the fp32 grid at 50 makes ties: compare distances, not indices
    for pool, margin in ((64, 16), (4096, 2), (4096, 16)):  # 64 / margin 2: many queries redone over all points
        assert torch.equal(d.gather(1, knn_query(8, p, rows=32, pool=pool, margin=margin)).sort(1)[0], want)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("k", [8, 16])
def test_box_knn_matches_exhaustive_search(device: str, k: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.multiview.models.resplat import neighbours as search  # noqa: PLC0415

    # Force retries and small working sets on a non-power-of-two input with ties and separated clusters.
    monkeypatch.setattr(search, "_LEAF_SIZE", 16)
    monkeypatch.setattr(search, "_CANDIDATE_LEAVES", 3)
    monkeypatch.setattr(search, "_RETRY_LEAVES", 5)
    monkeypatch.setattr(search, "_DISTANCE_BUDGET", 32768)
    gen = torch.Generator().manual_seed(941)
    points = torch.randn(1031, 3, generator=gen)
    points[:500] = points[:500] * 1e-3 + 50
    points[-25:] = 0
    points = points.to(device)
    d = (points[:, None] - points[None]).square().sum(-1)
    indices = search.neighbours(k, points)
    assert torch.all(indices.sort(1).values.diff(dim=1) > 0)
    assert torch.equal(d.gather(1, indices), d.topk(k, largest=False).values)


@pytest.mark.gpu
def test_kernel_knn_indices_are_rows_with_a_nan_point() -> None:
    """A NaN point (an overflowed depth) has no neighbours; its indices must still be rows of the points."""
    points = torch.randn(1000, 3, generator=torch.Generator().manual_seed(0))
    points[123] = float("nan")
    points = points.cuda()
    idx = gsraster.knn(gsraster.load(points.device), 8, points)
    assert 0 <= int(idx.min()) <= int(idx.max()) < 1000
    keep = torch.arange(1000, device="cuda") != 123
    d = (points[keep][:, None] - points[keep][None]).square().sum(-1)
    got = (points[keep][:, None] - points[idx[keep]]).square().sum(-1)
    assert torch.equal(got, d.topk(8, largest=False).values)


@pytest.mark.slow
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@torch.inference_mode()
def test_compiled_knn(device: str) -> None:
    """Trace the search across different query distributions, including ties and a partial last leaf."""
    compiled = torch.compile(model._portable_knn, backend="eager", fullgraph=True)
    gen = torch.Generator().manual_seed(415)
    for count in (4097, 8192, 4097):
        points = torch.randn(count, 3, generator=gen, device="cpu").to(device)
        if count == 8192:
            points[:90] = 0
        expected = model._portable_knn(8, points)
        torch.testing.assert_close(compiled(8, points), expected, atol=0, rtol=0)


@pytest.mark.slow
def test_exported_knn_matches_exact_distances() -> None:
    class KNN(torch.nn.Module):
        def forward(self, points: torch.Tensor) -> torch.Tensor:
            return knn_query(4, points, rows=8, pool=16, budget=1024)

    points = torch.randn(64, 3, generator=torch.Generator().manual_seed(0))
    module = KNN().eval()
    exported = torch.export.export(module, (points,), strict=False).module()
    distances = (points[:, None] - points[None]).square().sum(-1)
    expected = distances.topk(4, dim=1, largest=False)[0]
    for idx in (module(points), exported(points)):
        torch.testing.assert_close(distances.gather(1, idx).sort(1)[0], expected)


def test_sh_rotation_keeps_colours() -> None:
    """Coefficients `c @ D(R)` evaluated at `R d` give the colour of `c` at `d`, for every degree."""
    r = _rotations(3)
    c = torch.randn(3, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    d = torch.nn.functional.normalize(torch.randn(3, 50, 3, dtype=torch.float64), dim=-1)
    for i in range(3):
        want = render.sh_basis(d[i]) @ c[i]
        got = render.sh_basis(d[i] @ r[i].T) @ (c[i] @ model.sh_rotation(r[i]))
        torch.testing.assert_close(got, want)


def test_quaternion_matrix() -> None:
    """Upstream's `x y z w` convention, and the inverse of `matrix_quaternion` (`w x y z`)."""
    r = _rotations(8)
    q = model.matrix_quaternion(r)[:, [1, 2, 3, 0]]
    torch.testing.assert_close(render.quaternion_matrix(q), r, atol=1e-7, rtol=0)


def test_render_single_gaussian() -> None:
    """One opaque, wide Gaussian in front of the camera covers the centre with its degree-0 colour."""
    sh = torch.zeros(1, 3, 16)
    sh[0, :, 0] = torch.tensor([0.2, -0.1, 0.3]) / 0.2820947917738781
    k = torch.tensor([[[1.0, 0, 0.5], [0, 1, 0.5], [0, 0, 1]]])
    img = render.render(
        torch.tensor([[0.0, 0, 2]]), torch.eye(3)[None] * 0.25, torch.tensor([1.0]), sh, torch.eye(4)[None], k,
        32, 32, 0.01, 100.0, *render.ANTIALIASED,
    )  # fmt: skip
    torch.testing.assert_close(img[0, :, 16, 16], torch.tensor([0.7, 0.4, 0.8]) * 0.99, atol=5e-3, rtol=0)


@pytest.mark.gpu
@torch.inference_mode()
def test_rasterizer_camera_strides() -> None:
    """The camera stride from an inverse must not change the projected Gaussian centres."""
    dev = torch.device("cuda")
    means = torch.tensor([[0.0, 0.0, 2.0]], device=dev)
    cov = torch.eye(3, device=dev)[None] * 0.01
    opacity = torch.ones(1, device=dev)
    sh = torch.zeros(1, 3, 16, device=dev)
    camera = torch.eye(4).repeat(2, 1, 1)
    camera[:, 0, 3] = torch.tensor([-0.25, 0.25])
    c2w = torch.linalg.inv(camera).to(dev).mT.contiguous().mT  # on the CPU: JetPack 6's cuSOLVER lacks what torch needs
    k = torch.tensor([[1.0, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1]], device=dev).expand(2, -1, -1)
    args = means, cov, opacity, sh
    mod = gsraster.load(dev)
    want = render.render(*args, c2w, k, 32, 48, 0.01, 100.0, *render.ANTIALIASED)
    assert not torch.equal(want[0], want[1])
    for poses in (c2w, c2w.contiguous()):
        got = gsraster.render(mod, *args, poses, k, 32, 48, 0.01, 100.0, *render.ANTIALIASED)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("visible", [True, False])
@torch.inference_mode()
def test_cuda_render_matches_reference(*, visible: bool) -> None:
    """Partial tiles, empty tiles, several chunks in the same tile and a non-square view."""
    gen = torch.Generator().manual_seed(7)
    n = 221
    means = torch.randn(n, 3, generator=gen) * 0.1
    means[:, 2] += 2 if visible else -2
    roots = torch.randn(n, 3, 3, generator=gen) * 0.03
    args = (
        means,
        roots @ roots.mT,
        torch.rand(n, generator=gen),
        torch.randn(n, 3, 16, generator=gen),
        torch.eye(4)[None],
        torch.tensor([[[1.0, 0, 0.5], [0, 1.0, 0.5], [0, 0, 1]]]),
    )
    want = render.render(*args, 35, 57, 0.01, 100.0, *render.ANTIALIASED)
    got = render.render(*(t.cuda() for t in args), 35, 57, 0.01, 100.0, *render.ANTIALIASED)
    torch.testing.assert_close(got.cpu(), want, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("k", [8, 16])
def test_indexed_attention_matches_gather(k: int) -> None:
    """Batched gather/matmul is the reference, including repeated neighbours, equal logits and extreme scores."""
    gen = torch.Generator(device="cuda").manual_seed(13)
    qkv = torch.randn(163, 192, generator=gen, device="cuda", dtype=torch.float16)
    qkv[0, :64] = 0
    qkv[1, :64] *= 10
    indices = torch.randint(0, qkv.shape[0], (qkv.shape[0], k), generator=gen, device="cuda")
    indices[2] = 37
    q, keys, values = qkv.chunk(3, -1)
    with torch.autocast("cuda", dtype=torch.float16):
        want = KNNAttention._attend(q, keys, values, indices, 0.125)
        got = knn_attention.attention(qkv, indices)
    torch.testing.assert_close(got, want, rtol=0.001, atol=0.0002)


@pytest.mark.gpu
@pytest.mark.parametrize("channels", [256, 512])
@torch.inference_mode()
def test_tiled_point_block(channels: int) -> None:
    """Compare normalization, exact GELU and the final short tile to the unfused point MLP."""
    from fastforks.multiview.models.resplat.net.point_transformer import TransformerBlock  # noqa: PLC0415

    torch.manual_seed(715)
    n = model._POINT_TILE + 128
    block = TransformerBlock(channels, knn_samples=8, attn_proj_channels=64).half().cuda().eval()
    x = torch.randn(n, channels, device="cuda", dtype=torch.float16)
    points = torch.randn(n, 3, device="cuda")
    indices = torch.randint(n, (n, 8), device="cuda")
    with fp16_accumulate(), torch.autocast("cuda", dtype=torch.float16):
        want = block((points, x, None), knn_idx=indices)
        got = model._point_block(block, (points, x, None), indices)
    torch.testing.assert_close(got, want, atol=0.005, rtol=0.005)


def test_portable_point_block_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The chunks bound the memory only: norm, projection, attention and MLP of a point need no other chunk's row."""
    g = torch.Generator().manual_seed(0)
    block = TransformerBlock(32, knn_samples=4, attn_proj_channels=16).eval()
    x, idx = torch.randn(100, 32, generator=g), torch.randint(100, (100, 4), generator=g)
    with torch.inference_mode():
        want = block((None, x, None), knn_idx=idx)
        monkeypatch.setattr(point_transformer, "CHUNK", 33)
        torch.testing.assert_close(block((None, x, None), knn_idx=idx), want)


def test_portable_multi_view_block_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Its convolution takes a few images at a time."""
    g = torch.Generator().manual_seed(0)
    block = point_transformer.MultViewLowresAttn(32).eval()
    x = torch.randn(1, 5 * 8 * 12, 32, generator=g)
    with torch.inference_mode():
        want = block(x, v=5, h=8, w=12)
        monkeypatch.setattr(point_transformer, "CHUNK", 200)
        torch.testing.assert_close(block(x, v=5, h=8, w=12), want)


def test_chunked_point_mlp(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.multiview.models.resplat.net.point_transformer import MLP  # noqa: PLC0415

    torch.manual_seed(123)
    layer = MLP(16)
    x = torch.randn(19, 16)
    monkeypatch.setattr(model, "_MLP_TILE_BYTES", 7 * layer.fc1.out_features * x.element_size())
    torch.testing.assert_close(model._point_mlp(layer, x), layer(x))


@pytest.mark.mlx
def test_mlx_render_of_a_single_view() -> None:
    mx = pytest.importorskip("mlx.core")
    from fastforks.multiview.models.resplat.net import mlx_refine  # noqa: PLC0415

    gen = np.random.default_rng(0)
    n, h, w = 50, 32, 48
    means = mx.array((gen.random((1, n, 3)) + np.array((-0.5, -0.5, 2.5))).astype(np.float32))
    scales, opac = mx.full((1, n, 3), 0.05), mx.full((1, n), 0.8)
    rot = mx.array(np.tile(np.array((0, 0, 0, 1), np.float32), (1, n, 1)))
    sh = mx.array(gen.random((1, n, 3, 16)).astype(np.float32))
    k = np.array(((1.0, 0, 0.5), (0, 1.0, 0.5), (0, 0, 1)))
    images = []
    for views in (1, 2):
        cams = mlx_refine.cameras(np.tile(np.eye(4), (views, 1, 1)), np.tile(k, (views, 1, 1)), h, w, 0.5, 20.0)
        cams["src_r"] = cams["src_r"][:1]  # one source view
        images.append(np.asarray(mlx_refine.render(means, scales, rot, opac, sh, cams, h, w)))
    assert images[0].max() > 0
    np.testing.assert_allclose(images[0][0], images[1][0], atol=1e-6)
