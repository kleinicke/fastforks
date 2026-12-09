"""AnySplat: the card, the voxel fusion against a per-voxel loop of upstream's formula, and the Gaussians PLY export."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import torch

from fastforks import multiview
from fastforks._core import registry
from fastforks._core.errors import InputError
from fastforks._core.outputs import NumpyOutputs
from fastforks.multiview._gaussians import pop_gaussians
from fastforks.multiview.models.anysplat import mlx, model


def test_card() -> None:
    card, variant = registry.cards("multiview")["anysplat"]
    assert "gaussians" in variant.outputs
    assert card.licence.weights == "MIT"
    assert card.options["voxel_size"] == pytest.approx(0.002)


@pytest.mark.parametrize(
    ("aggregator", "patch", "enabled"), [("hh", "hh", True), ("ff", "hh", False), ("hh", "ff", False)]
)
def test_widest_attention_retry_uses_wider_gemm(aggregator: str, patch: str, enabled: bool) -> None:  # noqa: FBT001
    """Either attention launcher widening to FF must widen the retry's matrix accumulation."""
    from types import SimpleNamespace  # noqa: PLC0415

    runner = SimpleNamespace(
        flash=SimpleNamespace(variant=aggregator), patch_embed=SimpleNamespace(attn=SimpleNamespace(variant=patch))
    )
    assert model.Kernels._use_fp16_gemm(runner) is enabled


def test_voxelize_matches_loop() -> None:
    """Upstream `voxelizaton_with_fusion`: per voxel, the points and features weighted by the softmax of `conf`."""
    g = torch.Generator().manual_seed(0)
    pts = torch.rand(200, 3, generator=g) * 0.015
    feats = torch.randn(200, 5, generator=g)
    conf = torch.randn(200, generator=g) * 3
    vp, vf = model.voxelize(pts, feats, conf, 0.005)
    keys = (pts / 0.005).round().int()
    uniq = torch.unique(keys, dim=0)
    assert vp.shape == (len(uniq), 3)
    for i, key in enumerate(uniq):
        sel = (keys == key).all(1)
        e = torch.exp(conf[sel] - conf[sel].max())
        w = (e / (e.sum() + 1e-6))[:, None]
        torch.testing.assert_close(vp[i], (pts[sel] * w).sum(0), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(vf[i], (feats[sel] * w).sum(0), atol=1e-6, rtol=1e-5)


@pytest.mark.mlx
@pytest.mark.parametrize("size", [0.0, 0.005])
def test_numpy_host_steps_match_torch(size: float) -> None:
    """The MLX runner's cameras, unprojection, voxel fusion and Gaussian decode against `model.py`'s."""
    pytest.importorskip("mlx.core")
    from fastforks._core.mlx import mx  # noqa: PLC0415 - needs mlx
    from fastforks.multiview.models.anysplat import mlx_host  # noqa: PLC0415 - needs mlx

    g = torch.Generator().manual_seed(1)
    views, h, w = 2, 14, 28
    pose = torch.randn(views, 9, generator=g) * 0.1 + torch.tensor([0, 0, 0, 0, 0, 0, 1, 0.8, 1.1])
    depth = torch.rand(views, h, w, generator=g) * 0.02 + 1
    ext, k = model.pose_encoding_to_extri_intri(pose[None], (h, w))
    got_ext, got_k = mlx.cameras(pose.numpy(), (h, w))
    np.testing.assert_array_equal(got_ext, ext[0].numpy())
    np.testing.assert_allclose(got_k, k[0].numpy(), rtol=3e-7)  # `tan` differs by one float32 step
    c2w = mlx.invert(mlx.world_to_camera(got_ext))
    pts = model.unproject(depth, ext[0], k[0])
    np.testing.assert_array_equal(np.array(mlx_host.unproject(depth.numpy(), c2w, k[0].numpy())), pts.numpy())
    raw = torch.randn(views * h * w, model.GS_DIM + 1, generator=g)
    want = model.gaussians(raw, pts.reshape(-1, 3), size)
    got = mlx_host.gaussians(mx.array(raw.numpy()), mx.array(pts.reshape(-1, 3).numpy()), size)
    assert got.keys() == want.keys()
    for name, value in want.items():
        assert got[name].dtype == np.float32
        if size == 0:
            np.testing.assert_array_equal(got[name], value.numpy(), err_msg=name)
        else:  # `exp` of the voxel weights differs by one float32 step
            np.testing.assert_allclose(got[name], value.numpy(), atol=2e-6, err_msg=name)


@pytest.mark.mlx
@pytest.mark.parametrize("spread", [50, 2**30])
def test_numpy_voxel_order(spread: int) -> None:
    """The voxels in `torch.unique(dim=0)` order, also when their indices do not fit one integer."""
    pytest.importorskip("mlx.core")
    from fastforks.multiview.models.anysplat import mlx_host  # noqa: PLC0415 - needs mlx

    points = np.random.default_rng(0).integers(-3, 3, (500, 3)).astype(np.int32)
    points[0], points[1] = -spread, spread
    order, rank = mlx_host.voxels(points)
    _, want = torch.unique(torch.from_numpy(points), dim=0, return_inverse=True)
    np.testing.assert_array_equal(rank, want.numpy()[order])
    assert (np.diff(rank) >= 0).all()
    assert (np.diff(order)[np.diff(rank) == 0] > 0).all()  # each voxel's points keep their order


def test_gaussians_fields_and_ply(tmp_path) -> None:
    raw = torch.randn(10, model.GS_DIM + 1)
    out = model.gaussians(raw, torch.randn(10, 3), 0.0)
    g = pop_gaussians(out)
    assert out == {}
    assert isinstance(g, multiview.Gaussians)
    assert len(g) == 10
    assert g.sh_degree == model.SH_DEGREE
    torch.testing.assert_close(g.rotations.norm(dim=1), torch.ones(10))
    assert bool((g.opacities > 0).all() and (g.opacities < 1).all())
    g.save(tmp_path / "s.ply")
    data = (tmp_path / "s.ply").read_bytes()
    head, body = data.split(b"end_header\n", 1)
    names = [line.split()[-1] for line in head.decode().splitlines() if line.startswith("property")]
    assert len(names) == 3 + 3 + 3 * 16 + 1 + 3 + 4  # SH cut to degree 3: the 3DGS PLY maximum
    rows = np.frombuffer(body, "<f4").reshape(10, len(names))
    np.testing.assert_allclose(rows[:, names.index("rot_0")], g.rotations[:, 0].numpy(), rtol=1e-6)
    np.testing.assert_allclose(1 / (1 + np.exp(-rows[:, names.index("opacity")])), g.opacities.numpy(), rtol=1e-5)
    np.testing.assert_allclose(np.exp(rows[:, names.index("scale_0")]), g.scales[:, 0].numpy(), rtol=1e-5)
    with pytest.raises(InputError):
        g.save(tmp_path / "s.npz")


@dataclass(frozen=True)
class _Result(NumpyOutputs):
    gaussians: multiview.Gaussians | None


def test_result_moves_dataclass_fields() -> None:
    """`.to()` / `.cpu()` of any result move the tensors of a dataclass field (`MultiViewResult.gaussians`)."""
    g = pop_gaussians(model.gaussians(torch.randn(4, model.GS_DIM + 1), torch.randn(4, 3), 0.0))
    moved = _Result(g).to("meta")
    assert isinstance(moved.gaussians, multiview.Gaussians)
    assert {getattr(moved.gaussians, k).device.type for k in multiview.Gaussians.__dataclass_fields__} == {"meta"}
    assert _Result(None).cpu().gaussians is None
    assert _Result(g).numpy() == {}
