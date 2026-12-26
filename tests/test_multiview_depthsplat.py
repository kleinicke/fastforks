"""DepthSplat: the card, the SH rotation and quaternion helpers, and the intrinsics normalisation."""

from __future__ import annotations

import dataclasses
import math
import types

import pytest
import torch

import fastforks
from fastforks._core import registry
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._core.errors import WeightsError
from fastforks._core.patch import override
from fastforks.multiview import _plane_sweep
from fastforks.multiview._gaussians import pop_gaussians
from fastforks.multiview._swin import _window_blocks, window_attention
from fastforks.multiview.models.depthsplat import model
from fastforks.multiview.models.depthsplat.net.matching import reference_cost_volume
from fastforks.multiview.models.depthsplat.net.mv_transformer import (
    MultiViewFeatureTransformer,
    TransformerLayer,
    generate_shift_window_attn_mask,
    single_head_split_window_attention,
)


def _rotations(n: int, seed: int = 0) -> torch.Tensor:
    q = torch.linalg.qr(torch.randn(n, 3, 3, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))[0]
    return q * torch.linalg.det(q).sign()[:, None, None]


def _params(ref: str) -> model.Params:
    card, variant = registry.cards("multiview")[ref]
    return model.Params(**{**card.options, **variant.params})


def test_card() -> None:
    card, variant = registry.cards("multiview")["depthsplat-small-re10k"]
    assert "gaussians" in variant.outputs
    assert card.licence.weights == "MIT"
    assert card.options["long_side"] == 0


def test_network_size() -> None:
    p = _params("depthsplat-small-re10k")
    assert model.network_size(120, 160, p) == (192, 256)
    assert model.network_size(256, 256, p) == (256, 256)
    assert model.network_size(4, 1000, p) == (16, 256)
    p = _params("depthsplat-small-dl3dv")
    assert model.network_size(448, 768, p) == (448, 768)
    assert model.network_size(270, 480, dataclasses.replace(p, long_side=512)) == (288, 512)


def test_sh_rotation_is_a_representation() -> None:
    """`D(R1 R2) = D(R1) D(R2)`, `D` orthogonal, `D_1 = R` and the degree-2 block maps `Y_2(s)` to `Y_2(R s)`."""
    r = _rotations(6)
    d = model.sh_rotation(r)
    torch.testing.assert_close(model.sh_rotation(r[:3] @ r[3:]), d[:3] @ d[3:])
    torch.testing.assert_close(d @ d.transpose(1, 2), torch.eye(model.SH, dtype=torch.float64).expand(6, -1, -1))
    torch.testing.assert_close(d[:, 1:4, 1:4], r)
    s = torch.nn.functional.normalize(torch.randn(6, 3, dtype=torch.float64), dim=1)
    torch.testing.assert_close(d[:, 4:, 4:] @ model._y2(s)[..., None], model._y2((r @ s[..., None])[..., 0])[..., None])
    expected = model._y2((r @ model._S).transpose(1, 2)).transpose(1, 2) @ model._P
    torch.testing.assert_close(d[:, 4:, 4:], expected, rtol=1e-12, atol=1e-12)


def _matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        -1,
    ).unflatten(-1, (3, 3))  # fmt: skip


def test_quaternions() -> None:
    """`matrix_quaternion` inverts the rotation matrix of a quaternion; the product composes rotations."""
    r = torch.cat((_rotations(8), torch.diag_embed(torch.tensor([[1.0, -1, -1], [-1, 1, -1], [-1, -1, 1]]).double())))
    q = model.matrix_quaternion(r)
    torch.testing.assert_close(_matrix(q), r)
    torch.testing.assert_close(_matrix(model.quaternion_product(q[:4], q[4:8])), r[:4] @ r[4:8])


def test_normalized_intrinsics_are_resize_invariant() -> None:
    k = torch.tensor([[[100.0, 0, 79.5], [0, 90, 59.5], [0, 0, 1]]])
    kn = model.normalized_intrinsics(k, 120, 160)
    torch.testing.assert_close(kn[0, :2, 2], torch.tensor([0.5, 0.5]))
    k2 = k.clone()
    k2[:, :2] *= 2
    k2[:, :2, 2] += 0.5  # the same camera at twice the size (pixel centres at integers)
    torch.testing.assert_close(model.normalized_intrinsics(k2, 240, 320), kn)


def test_gaussians_fields() -> None:
    v, h, w = 2, 4, 6
    raw = torch.randn(v, model.RAW_DIM, h, w)
    k = model.normalized_intrinsics(torch.tensor([[50.0, 0, 2.5], [0, 50, 1.5], [0, 0, 1]]).expand(v, 3, 3), h, w)
    c2w = torch.eye(4).repeat(v, 1, 1)
    c2w[:, :3, :3] = _rotations(v).float()
    depth = torch.full((v, h, w), 2.0)
    out = model.gaussians(raw, depth, torch.rand(v, 3, h, w), k, c2w, 3.0)
    g = pop_gaussians(out)
    assert g is not None
    assert len(g) == v * h * w
    assert g.sh_degree == model.SH_DEGREE
    torch.testing.assert_close(g.rotations.norm(dim=1), torch.ones(v * h * w))
    assert bool((g.rotations[:, 0] >= 0).all())
    # every centre lies at depth 2 along its camera's optical axis
    z = ((g.means.view(v, -1, 3) - c2w[:, None, :3, 3]) @ c2w[:, :3, :3])[..., 2]
    torch.testing.assert_close(z, torch.full_like(z, 2.0))


@pytest.mark.parametrize("deg", [1, 2])
def test_sh_mask(deg: int) -> None:
    """Upstream `sh_mask`: 1 for degree 0, `0.1 * 0.25 ** l` for degree `l` (applied to the raw coefficients)."""
    raw = torch.zeros(1, model.RAW_DIM, 1, 1)
    raw[0, 10 + deg**2] = 1.0  # red, first coefficient of degree `deg`
    k = model.normalized_intrinsics(torch.tensor([[[1.0, 0, 0], [0, 1, 0], [0, 0, 1]]]), 1, 1)
    out = model.gaussians(raw, torch.ones(1, 1, 1), torch.full((1, 3, 1, 1), 0.5), k, torch.eye(4)[None], 3.0)
    assert out["gaussians/harmonics"][0, 0, deg**2].item() == pytest.approx(0.1 * 0.25**deg)
    assert math.isclose(out["gaussians/harmonics"][0, 0, 0].item(), 0.0, abs_tol=1e-7)


class _StubNet(torch.nn.Module):
    """Depth from the scene's scale (near and the baseline), so a missing normalisation shows."""

    def forward(
        self, x: torch.Tensor, _k: torch.Tensor, c2w: torch.Tensor, near: torch.Tensor, far: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, v, _, h, w = x.shape
        base = (c2w[0, :, :3, 3] - c2w[0, :1, :3, 3]).norm(dim=1)[:, None, None]
        depth = (near[0, :, None, None] + far[0, :, None, None] + base) * x[0, :, 0] + 0.1
        raw = torch.zeros(v, model.RAW_DIM, h, w)
        raw[:, 3:6] = x[0, :, :1]
        return depth, torch.ones(v, 1, h, w), raw


def test_scene_scale_normalised() -> None:
    """The scene is scaled to near = `Params.near`: scaling cameras and depth range scales depth, centres and scales."""
    runner = object.__new__(model.Portable)
    runner.ctx = types.SimpleNamespace(
        params=dataclasses.replace(_params("depthsplat-small-re10k"), long_side=16), device=torch.device("cpu")
    )
    runner.net, runner.half = _StubNet(), False
    imgs = torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    k = torch.tensor([[20.0, 0, 7.5], [0, 20, 7.5], [0, 0, 1]]).expand(2, 3, 3)
    c2w = torch.eye(4).repeat(2, 1, 1)
    c2w[1, 0, 3] = 0.3
    a = runner(imgs, k, c2w, torch.tensor([2.0, 20.0]))
    c2w[:, :3, 3] *= 500
    b = runner(imgs, k, c2w, torch.tensor([1000.0, 10000.0]))
    for key in ("depth", "gaussians/means", "gaussians/scales"):
        torch.testing.assert_close(b[key], a[key] * 500, rtol=1e-5, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("dtype", "neighbors", "per_pixel"),
    [(torch.float32, 1, False), (torch.float32, 2, True), (torch.float16, 2, False)],
)
def test_plane_sweep_matches_grid_sample(dtype: torch.dtype, neighbors: int, *, per_pixel: bool) -> None:
    """Compare the full reprojection, zero-padded bilinear sampling and cost over independently chosen neighbours."""
    torch.manual_seed(34)
    b, c, h, w, d = 3, 67, 11, 13, 9
    ref = torch.randn(b, c, h, w, device="cuda", dtype=dtype)
    targets = torch.randn(b, neighbors, c, h, w, device="cuda", dtype=dtype)
    poses = torch.eye(4, device="cuda").repeat(b, neighbors, 1, 1)
    poses[:, :, :3, 3] = torch.randn(b, neighbors, 3, device="cuda") * 0.5
    k = torch.tensor([[8.0, 0, 5.25], [0, 7.0, 4.75], [0, 0, 1]], device="cuda").expand(b, 3, 3)
    depth = torch.linspace(1, 8, d, device="cuda").view(1, d, 1, 1).expand(b, -1, -1, -1)
    if per_pixel:
        depth = depth + torch.rand(b, d, h, w, device="cuda") * 0.01
    # the fused sweep: float16 features, all else in float32
    rounded = ref.half().float(), targets.half().float()
    exact = reference_cost_volume(*rounded, k, poses, depth, grid_sample_disable_cudnn=True)
    with torch.autocast("cuda", dtype=torch.float16):
        want = reference_cost_volume(ref, targets, k, poses, depth, grid_sample_disable_cudnn=True)
        got = model._fused_cost_volume(None, ref, targets, k, poses, depth, _grid_sample_disable_cudnn=True)  # ty: ignore[invalid-argument-type]
        with torch.no_grad():
            portable = model._chunked_cost_volume(
                None,
                ref,
                targets,
                k,
                poses,
                depth,
                grid_sample_disable_cudnn=True,  # ty: ignore[invalid-argument-type]
            )
    torch.testing.assert_close(portable, want, atol=3e-5, rtol=3e-5)
    torch.testing.assert_close(got, exact, atol=3e-5, rtol=3e-5)


@pytest.mark.gpu
@torch.inference_mode()
def test_cost_maps_ignore_invalid_warps() -> None:
    """Projections outside the half grid range must contribute zero, just like the CUDA warp."""
    b, c, h, w, d = 4, 32, 7, 9, 8
    ref = torch.ones(b, c, h, w, device="cuda")
    targets = ref[:, None].expand(-1, 2, -1, -1, -1)
    poses = torch.eye(4, device="cuda").repeat(b, 2, 1, 1)
    poses[:, 1, 0, 3] = 100.0
    poses[:, 1, 2, 3] = -2.0
    k = torch.diag(torch.tensor([8.0, 8.0, 1.0], device="cuda")).expand(b, -1, -1)
    depth = torch.ones(b, d, 1, 1, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        got = model._fused_cost_volume(None, ref, targets, k, poses, depth, _grid_sample_disable_cudnn=True)  # ty: ignore[invalid-argument-type]
    torch.testing.assert_close(got, torch.full_like(got, c**0.5 / 2), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_sampled_costs(device: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cover partial blocks, subpixel interpolation, out-of-bounds samples and singleton depth axes."""
    gen = torch.Generator().manual_seed(7)
    v, c, h, w = 3, 32, 7, 11
    monkeypatch.setattr(_plane_sweep, "_MAP_BYTES", 4 * v * h * w * 9)
    q, k = [torch.randn(v, c, h, w, generator=gen).to(device, dtype) for _ in range(2)]
    for depths in [1, 9]:
        grid = (torch.rand(v, depths, h * w, 2, generator=gen) * 3 - 1.5).to(device, dtype)
        warped = torch.nn.functional.grid_sample(
            k.float(), grid.float().view(v, depths * h, w, 2), align_corners=True
        ).view(v, c, depths, h, w)
        want = (warped * q[:, :, None]).sum(1)
        got = _plane_sweep.sample_costs(q, k, grid)
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


def test_chunked_plane_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial final depth slice and spatially varying candidates produce the same portable cost volume."""
    torch.manual_seed(8)
    b, neighbors, c, h, w, d = 2, 2, 7, 5, 8, 7
    targets = torch.randn(b, neighbors, c, h, w)
    ref = torch.randn(b, c, h, w)
    k = torch.eye(3).expand(b, -1, -1)
    poses = torch.eye(4).repeat(b, neighbors, 1, 1)
    poses[..., 0, 3] = torch.randn(b, neighbors)
    depth = torch.rand(b, d, h, w) + 1
    monkeypatch.setattr(model, "_PORTABLE_WARP_BYTES", 3 * targets.numel() * targets.element_size())
    want = reference_cost_volume(ref, targets, k, poses, depth, grid_sample_disable_cudnn=False)
    got = model._chunked_cost_volume(None, ref, targets, k, poses, depth, grid_sample_disable_cudnn=False)  # ty: ignore[invalid-argument-type]
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6)


@pytest.mark.parametrize("neighbors", [0, 1, 2])
@pytest.mark.parametrize("shifted", [False, True])
def test_fused_window_attention_matches_split_windows(neighbors: int, *, shifted: bool) -> None:
    """Window order, key order (pixel, then neighbour) and the per-neighbour repeated shift mask; 0: [B, L, C] keys."""
    rng = torch.Generator().manual_seed(12)
    b, h, w, c, splits = 2, 8, 12, 16, 2
    q = torch.randn(b, h * w, c, generator=rng)
    kv = (b, neighbors, h * w, c) if neighbors else (b, h * w, c)
    k, v = torch.randn(kv, generator=rng), torch.randn(kv, generator=rng)
    mask = generate_shift_window_attn_mask((h, w), h // splits, w // splits, h // 4, w // 4, torch.device("cpu"))
    args = {"num_splits": splits, "with_shift": shifted, "h": h, "w": w, "attn_mask": mask}
    want = single_head_split_window_attention(q, k, v, **args)
    got = window_attention(None, q, k, v, **args)  # ty: ignore[invalid-argument-type]
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("nearest", [False, True])
def test_kernels_transformer_matches_upstream(*, nearest: bool) -> None:
    """Kernels: cross-view keys / values by row index of the block input, all other views or `nn_matrix`'s."""
    torch.manual_seed(0)
    net = MultiViewFeatureTransformer(num_layers=2, d_model=32, nhead=1, ffn_dim_expansion=4).eval()
    views = [torch.randn(2, 32, 8, 12) for _ in range(4)]
    nn_matrix = torch.stack([torch.randperm(4) for _ in range(8)]).view(2, 4, 4)[..., :3] if nearest else None
    with torch.no_grad():
        want = net(views, attn_num_splits=2, nn_matrix=nn_matrix)
        override(net, model._portable_transformer)
        portable = net(views, attn_num_splits=2, nn_matrix=nn_matrix)
        torch.testing.assert_close(portable, want, rtol=0, atol=0)
        for layer in net.modules():
            if isinstance(layer, TransformerLayer):
                override(layer, window_attention, "window_attention")
        override(net, model._transformer_forward)
        got = net(views, attn_num_splits=2, nn_matrix=nn_matrix)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("neighbors", [1, 2, 3])
@torch.no_grad()
def test_grouped_windows(neighbors: int) -> None:
    """A pair of shifts, two batches and distinct neighbor orders match the original pixel-major attention."""
    torch.manual_seed(319)
    net = MultiViewFeatureTransformer(num_layers=3, d_model=32, nhead=1, ffn_dim_expansion=4).eval()
    views = [torch.randn(2, 32, 6, 10) for _ in range(4)]
    matrix = torch.stack([torch.randperm(4) for _ in range(8)]).view(2, 4, 4)[..., : neighbors + 1]
    want = net(views, attn_num_splits=2, nn_matrix=matrix)
    rows = (matrix[:, :, 1:].transpose(0, 1) * 2 + torch.arange(2).view(1, 2, 1)).flatten(0, 1)
    mask = generate_shift_window_attn_mask(
        input_resolution=(6, 10), window_size_h=3, window_size_w=5, shift_size_h=1, shift_size_w=2, device="cpu"
    )
    x = torch.cat(views).flatten(2).transpose(1, 2).contiguous()
    got = _window_blocks(net.layers, x, rows, mask, (6, 10, 2))
    torch.testing.assert_close(got, torch.cat(want).flatten(2).transpose(1, 2), rtol=1e-4, atol=1e-4)


def _arrays(result: object) -> dict[str, torch.Tensor]:
    out = {k: v for k, v in vars(result).items() if isinstance(v, torch.Tensor)}
    return out | {f"gaussians/{k}": v for k, v in vars(result.gaussians).items() if isinstance(v, torch.Tensor)}


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_kernels_graphs_match_eager() -> None:
    """The graphed kernels forward: bit-equal to eager for two input sizes; release frees the graphs."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        graphed = fastforks.load("depthsplat-small-re10k", mode="kernels", device="cuda")
        eager = fastforks.load("depthsplat-small-re10k", mode="kernels", device="cuda", cuda_graphs=False)
    except WeightsError as e:
        pytest.skip(f"depthsplat weights not available: {e}")
    assert eager._runner.graphs.cache is None
    sizes = [bench_inputs(graphed, BenchSize(h, w, 8)) for h, w in ((120, 160), (96, 200))]
    with torch.inference_mode():
        for args, kw in [sizes[0]] * 5 + [sizes[1]] * 5 + [sizes[0]]:
            got, want = _arrays(graphed(*args, **kw)), _arrays(eager(*args, **kw))
            assert got.keys() == want.keys()
            for k, v in want.items():
                torch.testing.assert_close(got[k], v, rtol=0, atol=0, msg=k)
    graphs = graphed._runner.graphs.cache
    assert len(graphs.graphs) == 2, f"want one graph per input size (failed: {list(graphs._failed)})"
    graphed.release_graphs()
    assert not graphs.graphs


def test_cross_view_attention_matches_upstream() -> None:
    """The UNet's attention over the pixels of all views as one SDPA call."""
    from fastforks.multiview._swin import cross_view_attention  # noqa: PLC0415
    from fastforks.multiview.models.depthsplat.net.ldm_unet.unet import QKVAttentionLegacy  # noqa: PLC0415

    attn = QKVAttentionLegacy(4, n_frames=3, use_cross_view_self_attn=True)
    qkv = torch.randn(3, 4 * 3 * 8, 20, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(cross_view_attention(attn, qkv), attn(qkv), rtol=1e-5, atol=1e-5)
