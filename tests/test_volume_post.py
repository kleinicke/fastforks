"""Label post-processing: connected components as scipy, island removal, statistics and closed meshes in mm."""

import json

import numpy as np
import pytest
import torch

from fastforks import volume
from fastforks._core.errors import InputError
from fastforks._core.model import Backend
from fastforks.volume import VolumeMeta, VolumeResult


def _result(labels, spacing=(2.0, 1.0, 0.5), names=None, meta=None):
    labels = torch.as_tensor(labels)
    names = names or {int(v): f"c{int(v)}" for v in torch.unique(labels).tolist() if v}
    backend = Backend("portable", "cpu", "float32")
    return VolumeResult(labels, names, "test@1", backend, {}, meta, spacing)


def _ball(shape, centre, r, spacing=(1.0, 1.0, 1.0)):
    grids = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, spacing, strict=True)], indexing="ij")
    c = [ci * s for ci, s in zip(centre, spacing, strict=True)]
    return sum((g - ci) ** 2 for g, ci in zip(grids, c, strict=True)) <= r**2


def _volume(mesh):
    v, f = mesh.vertices.double(), mesh.faces
    return float(torch.einsum("ij,ij->i", v[f[:, 0]], torch.cross(v[f[:, 1]], v[f[:, 2]], dim=1)).sum() / 6)


@pytest.mark.parametrize("connectivity", [6, 18, 26])
def test_components_match_scipy(connectivity):
    ndimage = pytest.importorskip("scipy.ndimage")
    mask = np.random.default_rng(connectivity).random((12, 13, 14)) < 0.3
    parts = volume.connected_components(mask, connectivity)
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    ref, n = ndimage.label(mask, structure)
    assert int(parts.max()) == n
    assert parts.dtype == torch.int32
    pairs = np.unique(np.stack([parts.numpy()[mask], ref[mask]]), axis=1)
    assert pairs.shape[1] == n  # the same partition
    sizes = torch.bincount(parts.flatten())[1:]
    assert bool((sizes[:-1] >= sizes[1:]).all())  # largest first
    assert not bool(parts[~torch.as_tensor(mask)].any())


@pytest.mark.parametrize("connectivity", [6, 18, 26])
@pytest.mark.parametrize("shape", [(1, 21, 33), (9, 1, 13), (11, 13, 1), (6, 9, 14)])
def test_run_labels_match_raster_order_on_strided_masks(connectivity, shape):
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(connectivity)
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    for density in (0.05, 0.4, 0.9, 1.0):
        mask = torch.from_numpy(rng.random(shape[::-1]) < density).permute(2, 1, 0)
        ref, count = ndimage.label(mask.numpy(), structure)
        sizes = np.bincount(ref.ravel())[1:]
        rank = np.zeros(count + 1, np.int32)
        rank[np.argsort(-sizes, kind="stable") + 1] = np.arange(1, count + 1)
        np.testing.assert_array_equal(volume.connected_components(mask, connectivity).numpy(), rank[ref])


def test_run_boundaries_and_bridges():
    # The first long run joins three islands. Opposite edges of adjacent rows and slices must never wrap.
    mask = np.zeros((2, 4, 9), bool)
    mask[0, 0, ::4] = True
    mask[0, 1, :] = True
    mask[0, 3, 2] = mask[1, 0, 2] = mask[1, 2, -1] = mask[1, 3, 0] = True
    parts = volume.connected_components(mask, 6)
    assert parts[0, 0, ::4].tolist() == [1, 1, 1]
    assert parts[0, 1].tolist() == [1] * 9
    assert parts[0, 3, 2] == 2
    assert parts[1, 0, 2] == 3
    assert parts[1, 2, -1] == 4
    assert parts[1, 3, 0] == 5


@pytest.mark.parametrize("connectivity", [6, 18, 26])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_clean_treats_each_label_on_its_own(connectivity, device):
    """All labels in one pass: the same as `scipy.ndimage.label` on one label after the other."""
    ndimage = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(connectivity)
    structure = ndimage.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    lab = (rng.integers(1, 5, (13, 11, 17)) * (rng.random((13, 11, 17)) < 0.8)).astype(np.uint8)
    small, largest = lab.copy(), lab.copy()
    for value in range(1, 5):
        parts, _ = ndimage.label(lab == value, structure)
        sizes = np.bincount(parts.ravel())
        sizes[0] = 0
        small[(lab == value) & (sizes[parts] < 6)] = 0
        largest[(lab == value) & (parts != sizes.argmax())] = 0
    given = torch.from_numpy(lab).to(device)
    out = volume.clean(given, min_ml=0.006, spacing=(1, 1, 1), connectivity=connectivity)
    assert out.device == given.device
    np.testing.assert_array_equal(out.cpu().numpy(), small)
    out = volume.clean(given, largest=True, connectivity=connectivity)
    np.testing.assert_array_equal(out.cpu().numpy(), largest)


def test_components_long_snake_and_errors():
    mask = np.zeros((3, 40, 40), bool)
    mask[1, ::2, :] = True  # rows joined at alternating ends: one part with a path of ~800 voxels
    mask[1, 1::4, -1] = mask[1, 3::4, 0] = True
    assert int(volume.connected_components(mask, 6).max()) == 1
    assert int(volume.connected_components(np.zeros((2, 2, 2), bool)).max()) == 0
    with pytest.raises(InputError, match="bool"):
        volume.connected_components(np.zeros((2, 2, 2), np.uint8))
    with pytest.raises(InputError, match="connectivity"):
        volume.connected_components(mask, 8)


def test_clean_islands_largest_and_holes():
    lab = np.zeros((20, 20, 20), np.uint8)
    lab[2:10, 2:10, 2:10] = 1  # 512 voxels = 0.512 ml at 1 mm
    lab[15:17, 15:17, 15:17] = 1  # island of 8 voxels
    lab[4:6, 4:6, 4:6] = 0  # a hole
    lab[12:14, 2:4, 2:4] = 2  # a second class: 8 voxels
    out = volume.clean(lab, min_ml=0.01, spacing=(1, 1, 1))
    assert int((out == 1).sum()) == 512 - 8
    assert int((out == 2).sum()) == 0
    out = volume.clean(lab, largest=True, fill_holes=True)
    assert int((out == 1).sum()) == 512
    assert int((out == 2).sum()) == 8
    res = volume.clean(_result(lab, spacing=(1.0, 1.0, 1.0)), min_ml=0.005)
    assert isinstance(res, VolumeResult)
    assert int((res.labels == 2).sum()) == 8
    assert torch.equal(torch.as_tensor(lab), _result(lab).labels)  # input untouched
    with pytest.raises(InputError, match="min_ml"):
        volume.clean(lab)
    with pytest.raises(InputError, match="voxel size"):
        volume.clean(lab, min_ml=1)
    with pytest.raises(InputError, match="plain label arrays"):
        volume.clean(_result(lab), min_ml=1, spacing=(1, 1, 1))
    with pytest.raises(InputError, match="integer"):
        volume.clean(lab.astype(np.float32), largest=True)


def test_statistics(tmp_path):
    lab = np.zeros((10, 12, 14), np.uint8)
    lab[2:6, 3:5, 4:12] = 1  # 64 voxels
    ct = np.where(lab == 1, 40.0, -1000.0).astype(np.float32)
    ct[2, 3, 4] = 50.0
    res = _result(lab, spacing=(2.0, 1.0, 0.5), names={1: "liver", 2: "spleen"})
    stats = volume.statistics(res, ct, path=tmp_path / "s.json")
    liver = stats["liver"]
    assert liver.voxels == 64
    assert liver.volume_ml == pytest.approx(64 * 1.0 / 1000)
    assert liver.bbox == ((2, 6), (3, 5), (4, 12))
    assert liver.centroid == pytest.approx((3.5 * 2.0, 3.5 * 1.0, 7.5 * 0.5))
    assert liver.intensity == pytest.approx((63 * 40 + 50) / 64)
    assert liver.cut  # two voxels from the border
    inner = np.zeros((10, 12, 14), np.uint8)
    inner[3:7, 3:9, 3:11] = 1
    assert not volume.statistics(inner, spacing=(1, 1, 1))["1"].cut
    assert stats["spleen"].voxels == 0
    assert stats["spleen"].centroid is None
    saved = json.loads((tmp_path / "s.json").read_text())
    assert saved["liver"]["volume"] == pytest.approx(64.0)
    assert saved["spleen"]["volume"] == 0
    assert (saved["liver"]["cut"], saved["spleen"]["cut"]) == (True, False)
    assert set(volume.statistics(lab, spacing=(1, 1, 1))) == {"1"}
    with pytest.raises(InputError, match="voxel size"):
        volume.statistics(lab)
    with pytest.raises(InputError, match="grid"):
        volume.statistics(res, ct[:5])


def test_meshes_closed_in_mm(tmp_path):
    spacing = (2.0, 1.0, 0.75)
    lab = np.zeros((20, 36, 48), np.uint8)
    lab[_ball(lab.shape, (10, 18, 24), 12.0, spacing)] = 3
    out = volume.meshes(_result(lab, spacing, names={3: "ball", 4: "none"}), tmp_path, suffix=".glb")
    assert list(out) == ["ball"]
    assert (tmp_path / "ball.glb").exists()
    mesh = out["ball"]
    assert _volume(mesh) == pytest.approx(4 / 3 * np.pi * 12**3, rel=0.05)
    assert torch.allclose(
        mesh.vertices.mean(0).double(), torch.tensor([20.0, 18.0, 18.0], dtype=torch.float64), atol=0.3
    )
    raw = volume.meshes(lab, smooth=0, spacing=spacing)["3"]
    assert len(raw.faces) == len(mesh.faces)
    with pytest.raises(InputError, match="unknown classes"):
        volume.meshes(_result(lab, spacing), classes=["liver"])
    with pytest.raises(InputError, match="suffix"):
        volume.meshes(_result(lab, spacing), suffix=".nii")


def test_meshes_and_centroids_in_scanner_coordinates():
    nib = pytest.importorskip("nibabel")
    affine = np.array([[0, 0, -2.0, 30], [-0.8, 0, 0, 10], [0, 1.5, 0, -5], [0, 0, 0, 1]])  # oblique axis order, flips
    data = np.zeros((16, 12, 10), np.float32)  # file axes (i, j, k)
    data[3:9, 2:8, 4:7] = 1
    img = nib.Nifti1Image(data, affine)
    arr, meta = volume._nifti._canonical(img, "test")
    lab = (arr > 0.5).astype(np.uint8)
    world = volume._nifti.index_to_world(meta)
    canonical = nib.as_closest_canonical(img).affine
    assert np.allclose(world, canonical @ np.eye(4)[[2, 1, 0, 3]])
    ijk = np.argwhere(data > 0.5).mean(0)
    expected = affine[:3, :3] @ ijk + affine[:3, 3]
    stats = volume.statistics(lab, meta=meta)
    assert stats["1"].centroid == pytest.approx(tuple(expected))
    mesh = volume.meshes(lab, meta=meta, smooth=0)["1"]
    assert _volume(mesh) == pytest.approx(6 * 6 * 3 * abs(np.linalg.det(affine[:3, :3])), rel=0.15)  # outward
    assert isinstance(meta, VolumeMeta)
