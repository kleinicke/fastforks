"""TripoSR without weights (CPU): `object_view` vs upstream's preparation, the factorised grid vs per-point queries."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import fastforks
from fastforks._core.bench import BenchSize
from fastforks._core.errors import InputError
from fastforks.multiview import object_view
from fastforks.multiview._api import bench_inputs
from fastforks.multiview.models.triposr.model import RADIUS, density_grid, extract_mesh, query
from test_torch_free import _blocked, _ok


def _upstream_view(rgba: np.ndarray, ratio: float) -> np.ndarray:
    """TripoSR `tsr/utils.py` `resize_foreground` + the grey composite of `run.py`."""
    alpha = np.where(rgba[..., 3] > 0)
    y1, y2, x1, x2 = alpha[0].min(), alpha[0].max(), alpha[1].min(), alpha[1].max()
    fg = rgba[y1:y2, x1:x2]
    size = max(fg.shape[0], fg.shape[1])
    ph0, pw0 = (size - fg.shape[0]) // 2, (size - fg.shape[1]) // 2
    ph1, pw1 = size - fg.shape[0] - ph0, size - fg.shape[1] - pw0
    new = np.pad(fg, ((ph0, ph1), (pw0, pw1), (0, 0)), mode="constant", constant_values=0)
    new_size = int(new.shape[0] / ratio)
    ph0, pw0 = (new_size - size) // 2, (new_size - size) // 2
    ph1, pw1 = new_size - size - ph0, new_size - size - pw0
    new = np.pad(new, ((ph0, ph1), (pw0, pw1), (0, 0)), mode="constant", constant_values=0)
    f = new.astype(np.float32) / 255.0
    f = f[:, :, :3] * f[:, :, 3:4] + (1 - f[:, :, 3:4]) * 0.5
    return (f * 255.0).astype(np.uint8)


@pytest.mark.parametrize(("h", "w", "ratio"), [(40, 60, 0.85), (37, 23, 0.5), (32, 32, 1.0)])
def test_object_view_matches_upstream(h: int, w: int, ratio: float) -> None:
    g = np.random.default_rng(h * w)
    rgba = g.integers(0, 256, (h, w, 4), dtype=np.uint8)
    rgba[..., 3] = 0
    rgba[5 : h - 7, 3 : w - 4, 3] = g.integers(1, 256, (h - 12, w - 7), dtype=np.uint8)
    np.testing.assert_array_equal(object_view(rgba, ratio=ratio), _upstream_view(rgba, ratio))
    alpha = rgba[..., 3].copy()
    np.testing.assert_array_equal(object_view(rgba[..., :3], alpha, ratio=ratio), _upstream_view(rgba, ratio))


def test_object_view_errors() -> None:
    with pytest.raises(InputError, match="foreground"):
        object_view(np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(InputError, match="no foreground"):
        object_view(np.zeros((8, 8, 4), np.uint8))
    with pytest.raises(InputError, match="ratio"):
        object_view(np.zeros((8, 8, 4), np.uint8), ratio=0)


def _decoder(seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    layers: list[nn.Module] = [nn.Linear(120, 64), nn.SiLU()]
    for _ in range(8):
        layers += [nn.Linear(64, 64), nn.SiLU()]
    return nn.Sequential(*layers, nn.Linear(64, 4))


def test_density_grid_is_the_pointwise_query() -> None:
    dec, res = _decoder(0), 9
    planes = torch.randn(3, 40, 8, 8)
    t = torch.linspace(-RADIUS, RADIUS, res)
    pts = torch.stack(torch.meshgrid(t, t, t, indexing="ij"), dim=-1).reshape(-1, 3)
    with torch.no_grad():
        ref = torch.exp(query(dec, planes, pts)[:, 0] - 1).reshape(res, res, res)
        got = density_grid(dec, planes, res)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-6)


def test_extract_mesh_iso_surface() -> None:
    """At the median density the mesh is non-empty, in the object frame, with valid faces and the decoder's colours."""
    dec, res = _decoder(1), 12
    planes = torch.randn(3, 40, 8, 8)
    with torch.no_grad():
        level = density_grid(dec, planes, res).median().item()
        v, f, c = extract_mesh(dec, planes, res, level)
        rgb = torch.sigmoid(query(dec, planes, v)[:, 1:4])
    assert len(v) > 0
    assert len(f) > 0
    assert v.abs().max() <= RADIUS + 1e-5
    assert f.min() >= 0
    assert f.max() < len(v)
    assert c.dtype == torch.uint8
    assert (c.int() - (rgb * 255).round().int()).abs().max() <= 1


@pytest.mark.parametrize(("lo", "hi", "want"), [(1, 1, 1), (2, None, 8), (1, 4, 4), (12, None, 12)])
def test_bench_inputs_clamp_the_view_count(lo: int, hi: int | None, want: int) -> None:
    """`fastforks bench` / bench_sizes give each multi-view model a view count it accepts (8 by default)."""
    cams = {"intrinsics": "optional", "cam_to_world": "optional", "depth_range": "optional"}
    model = SimpleNamespace(_runner=SimpleNamespace(min_views=lo, max_views=hi, **cams), _device=torch.device("cpu"))
    (images,), _ = bench_inputs(model, BenchSize(32, 48))  # ty: ignore[invalid-argument-type]
    assert images.shape[0] == want


# the child: TripoSR on MLX with NumPy outputs, torch blocked
_CHILD = """
import numpy as np
import fastforks
fastforks.set_outputs("numpy")
m = fastforks.multiview.load("triposr", device="mlx", dtype="float32", resolution=64)
r = m(np.load(sys.argv[1]))
assert isinstance(r.mesh.vertices, np.ndarray) and len(r.mesh.faces) > 0
np.savez(sys.argv[2], triplane=r.extras["triplane"], vertices=r.mesh.vertices, faces=r.mesh.faces, colors=r.mesh.colors)
done()
"""


@pytest.mark.model
@pytest.mark.mlx
def test_mlx_runs_without_torch(tmp_path) -> None:
    """A warm MLX run imports no torch; its NumPy mesh is the one the default torch outputs hold."""
    pytest.importorskip("mlx.core")
    rgba = np.zeros((96, 80, 4), np.uint8)
    y, x = np.mgrid[:96, :80]
    inside = ((y - 48) / 34) ** 2 + ((x - 40) / 26) ** 2 < 1
    rgba[inside] = np.stack([(3 * x) % 256, (2 * y) % 256, np.full_like(x, 90), np.full_like(x, 255)], -1)[inside]
    images = object_view(rgba)[None]
    m = fastforks.multiview.load("triposr", device="mlx", dtype="float32", resolution=64)  # warms the cache
    want = m(images)
    np.save(tmp_path / "in.npy", images)
    _ok(_blocked(_CHILD, str(tmp_path / "in.npy"), str(tmp_path / "out.npz")))
    with np.load(tmp_path / "out.npz") as got:
        np.testing.assert_array_equal(got["triplane"], want.extras["triplane"].cpu().numpy())
        np.testing.assert_array_equal(got["vertices"], want.mesh.vertices.cpu().numpy())
        np.testing.assert_array_equal(got["faces"], want.mesh.faces.cpu().numpy())
        np.testing.assert_array_equal(got["colors"], want.mesh.colors.cpu().numpy())
