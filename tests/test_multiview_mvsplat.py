"""MVSplat camera geometry."""

import pytest
import torch

from fastforks import multiview
from fastforks._core import registry
from fastforks._core.cards import require_available
from fastforks._core.patch import override
from fastforks.multiview import _plane_sweep
from fastforks.multiview._runner import Runner, project_harmonics
from fastforks.multiview._swin import window_attention
from fastforks.multiview.models.mvsplat.model import (
    RAW_DIM,
    MultiViewFeatureTransformer,
    Portable,
    TransformerLayer,
    _portable_transformer,
    _poses,
    _ray_length,
    _transformer_forward,
    gaussians,
)


def test_onnx_and_tensorrt_are_available() -> None:
    _, variant = registry.resolve("multiview", "mvsplat-re10k@1")
    require_available(variant, "onnx")
    require_available(variant, "tensorrt")


def test_depth_is_z() -> None:
    """The network predicts distances along the rays: divided by the rays' lengths they are the centres' z."""
    h, w = 6, 8
    k = torch.tensor([[[0.8, 0.0, 0.45], [0.0, 1.1, 0.55], [0.0, 0.0, 1.0]]])
    ray = torch.rand(1, h, w, generator=torch.Generator().manual_seed(0)) + 1
    raw = torch.zeros(1, RAW_DIM, h, w)
    centres = gaussians(raw, ray, torch.ones(1, h, w), k, torch.eye(4)[None])["gaussians/means"]
    torch.testing.assert_close(centres[:, 2].view(1, h, w), ray / _ray_length(k, ray.shape[-2:]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_relative_poses_match_matrix_inverse(dtype: torch.dtype) -> None:
    c2w = torch.eye(4, dtype=dtype).repeat(3, 1, 1)
    c2w[:, :3, :3] = torch.tensor([[[1.0, 0.1, 0.0], [0.0, 0.9, 0.2], [0.0, 0.0, 1.1]]] * 3, dtype=dtype)
    c2w[:, :3, 3] = torch.tensor([[0, 0, 0], [1, 2, 3], [-2, 4, 1]], dtype=dtype)
    actual = _poses(c2w)
    assert len(actual) == 2
    for offset, pose in enumerate(actual, 1):
        expected = torch.linalg.inv(c2w).roll(-offset, 0) @ c2w
        torch.testing.assert_close(pose, expected)


@pytest.mark.parametrize("channels", [3, 5, 7, 9])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_harmonic_projection_matches_matrix_product(channels: int, dtype: torch.dtype) -> None:
    gen = torch.Generator().manual_seed(0)
    harmonics = torch.randn(2, 64, channels, generator=gen, dtype=dtype)
    inverse = torch.randn(64, channels, generator=gen, dtype=dtype)
    expected = harmonics.transpose(1, 2) @ inverse
    torch.testing.assert_close(project_harmonics(harmonics, inverse), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("scalar_maps", [False, True])
def test_points_behind_neighbour_sample_zero(*, scalar_maps: bool) -> None:
    """With a negative target depth and lateral translation the projected grid overflows fp16."""
    from fastforks.multiview.models.mvsplat.model import correlation  # noqa: PLC0415

    feat = torch.ones(2, 32, 8, 8, device="cuda", dtype=torch.float16)
    camera = torch.eye(4, device="cuda").repeat(2, 1, 1)
    camera[1, 0, 3], camera[1, 2, 3] = 100.0, 2.0
    intrinsics = torch.eye(3, device="cuda").repeat(2, 1, 1)
    intrinsics[:, 0, 0] = 8.0
    disp = torch.ones(2, 4, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        costs = correlation(feat, intrinsics, camera, disp, dtype=torch.float16, scalar_maps=scalar_maps)
    torch.testing.assert_close(costs, torch.zeros_like(costs), atol=0, rtol=0)


@pytest.mark.gpu
@torch.inference_mode()
def test_cost_map_dispatch() -> None:
    q = torch.ones(4, 128, 8, 8, device="cuda", dtype=torch.float16)
    grid = torch.zeros(4, 2, 64, 2, device="cuda", dtype=torch.float16)
    large = q.new_empty(4, 128, 64, 68)
    assert not _plane_sweep.use_cost_maps(q, 128, fused=True)
    with torch.autocast("cuda", dtype=torch.float16):
        assert _plane_sweep.use_cost_maps(q, 128, fused=True)
        assert not _plane_sweep.use_cost_maps(q[:2], 128, fused=True)
        assert not _plane_sweep.use_cost_maps(large, 128, fused=True)
        assert _plane_sweep.use_cost_maps(large, 128)
        got = _plane_sweep.sample_costs(q, q, grid, fast_tiles=True)
    torch.testing.assert_close(got, torch.full((4, 2, 8, 8), 128.0, device="cuda"))


@pytest.mark.gpu
@pytest.mark.parametrize("views", [2, 3])
def test_fused_plane_sweep(views: int) -> None:
    from fastforks.multiview.models.mvsplat.model import correlation, cuda_accumulate  # noqa: PLC0415

    torch.manual_seed(25)
    feat = torch.randn(views, 37, 9, 13, device="cuda", dtype=torch.float16)
    intrinsics = torch.eye(3, device="cuda").repeat(views, 1, 1)
    intrinsics[:, 0, 0] = 10.5
    intrinsics[:, 1, 1] = 8.75
    camera = torch.eye(4, device="cuda").repeat(views, 1, 1)
    camera[:, 0, 3] = torch.arange(views, device="cuda") * 0.17
    disp = torch.linspace(0.05, 2.3, 15, device="cuda").expand(views, -1)
    with torch.autocast("cuda", dtype=torch.float16):
        expected = correlation(feat, intrinsics, camera, disp, dtype=torch.float16)
        actual = correlation(feat, intrinsics, camera, disp, dtype=torch.float16, fused=cuda_accumulate)
        scalar = correlation(feat, intrinsics, camera, disp, dtype=torch.float16, scalar_maps=True)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=5e-6)
    # The alternative uses fp32 dot products and interpolation. Compare it to the same projections
    # with a float sample and multiply, keeping the camera grid in the original autocast precision.
    with torch.autocast("cuda", dtype=torch.float16):
        fp32 = correlation(feat, intrinsics, camera, disp, dtype=torch.float32)
    torch.testing.assert_close(scalar, fp32, rtol=2e-5, atol=5e-6)


@pytest.mark.mps
@pytest.mark.parametrize("views", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_metal_plane_sweep(views: int, dtype: torch.dtype) -> None:
    """`mvsplat_metal.accumulate` against the portable `grid_sample` sweep (in float64 on the CPU)."""
    if not torch.backends.mps.is_available():
        pytest.skip("needs PyTorch MPS")
    import functools  # noqa: PLC0415

    from fastforks.kernels import mvsplat_metal  # noqa: PLC0415 - device-specific library
    from fastforks.multiview.models.mvsplat.model import correlation  # noqa: PLC0415

    torch.manual_seed(25)
    feat = torch.randn(views, 36, 9, 13).to(dtype)
    intrinsics = torch.eye(3).repeat(views, 1, 1)
    intrinsics[:, 0, 0] = 10.5
    intrinsics[:, 1, 1] = 8.75
    camera = torch.eye(4).repeat(views, 1, 1)
    camera[:, 0, 3] = torch.arange(views) * 0.17
    disp = torch.linspace(0.05, 2.3, 15).expand(views, -1)
    want = correlation(feat.double(), intrinsics, camera, disp, dtype=torch.float64).float()
    fused = functools.partial(mvsplat_metal.accumulate, mvsplat_metal.load(torch.device("mps")))
    mps = [t.to("mps") for t in (feat, intrinsics, camera, disp)]
    got = correlation(*mps, dtype=dtype, fused=fused).cpu()
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_kernels_transformer_matches_upstream() -> None:
    """Kernels: fused window attention, cross-view keys / values by row index (no per-layer neighbour stacks)."""
    torch.manual_seed(0)
    net = MultiViewFeatureTransformer(num_layers=2, d_model=32, nhead=1, ffn_dim_expansion=4).eval()
    views = [torch.randn(2, 32, 8, 12) for _ in range(3)]
    with torch.no_grad():
        want = net(views, attn_num_splits=2)
        override(net, _portable_transformer)
        portable = net(views, attn_num_splits=2)
        torch.testing.assert_close(portable, want, rtol=0, atol=0)
        for layer in net.modules():
            if isinstance(layer, TransformerLayer):
                override(layer, window_attention, "window_attention")
        override(net, _transformer_forward)
        got = net(views, attn_num_splits=2)
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("numpy", [False, True])
def test_large_world_offsets_keep_the_scene(tmp_path, monkeypatch, *, numpy: bool) -> None:
    """Float64 poses reach every Gaussian model relative to the first camera; the centres are in the user's frame."""
    seen = []

    def forward(_self: Runner, images: torch.Tensor, _k: object, c2w: torch.Tensor, _range: object) -> dict:
        seen.append(c2w[:, :3, 3].float())
        g = len(images)
        fields = {"scales": (g, 3), "rotations": (g, 4), "harmonics": (g, 3, 1), "opacities": (g,)}
        maps = {f"gaussians/{name}": torch.ones(shape) for name, shape in fields.items()}
        maps["gaussians/means"] = c2w[:, :3, 3].float()
        return maps | {"depth": images[:, 0], "confidence": images[:, 0]}

    monkeypatch.setattr(Portable, "__init__", Runner.__init__)
    monkeypatch.setattr(Portable, "forward", forward)
    (tmp_path / "w.safetensors").touch()
    model = multiview.load("mvsplat-re10k", device="cpu", mode="portable", weights=tmp_path / "w.safetensors")
    poses = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    poses[:, 0, 3] = 5_400_000.0 + torch.tensor([0.0, 0.125], dtype=torch.float64)
    k = torch.tensor([[60.0, 0, 32], [0, 60, 32], [0, 0, 1]])
    given = poses.numpy() if numpy else poses
    out = model(torch.rand(2, 3, 64, 64), intrinsics=k, cam_to_world=given, depth_range=(1, 100))
    torch.testing.assert_close(seen[0][:, 0], torch.tensor([0.0, 0.125]), rtol=0, atol=0)
    torch.testing.assert_close(out.gaussians.means, poses[:, :3, 3].float(), rtol=0, atol=0)
    torch.testing.assert_close(torch.as_tensor(out.cam_to_world), poses, rtol=0, atol=0)
    assert poses[1, 0, 3] == 5_400_000.125  # the caller's array is untouched
