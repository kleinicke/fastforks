"""Marching cubes and `Mesh`: closed, outward-oriented surfaces that match scikit-image, and readable files."""

import json
import struct

import numpy as np
import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.stereo.geometry import Mesh, marching_cubes
from fastforks.stereo.geometry.mesh import _CORNERS, _EDGES, _edges, _table


def _grid(n=32, spacing=(1.0, 1.0, 1.0)):
    axes = [(np.arange(n) - (n - 1) / 2) * s for s in spacing]
    return np.meshgrid(*axes, indexing="ij")


def _sphere(n=32, r=10.0, spacing=(1.0, 1.0, 1.0)):
    x, y, z = _grid(n, spacing)
    return r - np.sqrt(x**2 + y**2 + z**2)  # positive inside


def _torus(n=40, big=10.0, small=4.0):
    x, y, z = _grid(n)
    return small - np.sqrt((np.sqrt(x**2 + y**2) - big) ** 2 + z**2)


def _volume(mesh):
    v, f = mesh.vertices.double(), mesh.faces
    return float(torch.einsum("ij,ij->i", v[f[:, 0]], torch.cross(v[f[:, 1]], v[f[:, 2]], dim=1)).sum() / 6)


def _closed(mesh):
    """Every undirected edge is used by exactly two faces, once in each direction."""
    f = mesh.faces
    directed = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    if len(torch.unique(directed, dim=0)) != len(directed):
        return False
    undirected, counts = torch.unique(directed.sort(dim=1).values, dim=0, return_counts=True)
    return bool((counts == 2).all()) and len(undirected) * 2 == len(directed)


def test_table_cases():
    table = _table()
    assert table.shape[0] == 256
    assert not (table[0] >= 0).any()
    assert not (table[255] >= 0).any()
    for case in range(1, 255):
        tris = table[case][table[case, :, 0] >= 0]
        assert len(tris), case
        boundary = torch.cat([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        assert len(torch.unique(boundary, dim=0)) == len(boundary), case  # each directed edge once per case


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # scikit-image on NumPy 2.5
@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (0.75, 1.0, 1.5)])
def test_sphere_closed_outward_and_close_to_skimage(spacing):
    field = _sphere(n=32 if spacing[0] == 1 else 36, spacing=spacing)
    mesh = marching_cubes(field, spacing=spacing)
    assert _closed(mesh)
    vol = _volume(mesh)
    assert vol == pytest.approx(4 / 3 * np.pi * 10**3, rel=0.02)  # positive: normals point outward
    r = (mesh.vertices - mesh.vertices.mean(0)).norm(dim=1)
    assert float((r - 10).abs().max()) < 0.1
    measure = pytest.importorskip("skimage.measure")
    sv, sf, _, _ = measure.marching_cubes(field, 0.0, spacing=spacing)
    assert len(mesh.vertices) == len(sv)  # same vertices (one per crossed edge), same positions
    ours = np.unique(np.round(mesh.vertices.numpy(), 3), axis=0)
    theirs = np.unique(np.round(sv.astype(np.float32), 3), axis=0)
    assert np.abs(ours - theirs).max() < 2e-3
    theirs = Mesh(torch.as_tensor(sv.copy()), torch.as_tensor(sf.copy(), dtype=torch.int64))
    assert vol == pytest.approx(abs(_volume(theirs)), rel=1e-3)  # their winding is the opposite


def test_torus_closed_genus_one():
    mesh = marching_cubes(_torus())
    assert _closed(mesh)
    euler = len(mesh.vertices) - len(_edges(mesh.faces)) + len(mesh.faces)
    assert euler == 0
    assert _volume(mesh) == pytest.approx(2 * np.pi**2 * 10 * 4**2, rel=0.02)


def test_random_field_closed():
    """Saddle faces in noise: still a closed, consistently oriented surface (field negative on the border)."""
    g = np.random.default_rng(0).standard_normal((14, 14, 14))
    g[[0, -1]] = g[:, [0, -1]] = g[:, :, [0, -1]] = -1
    mesh = marching_cubes(g)
    assert _closed(mesh)
    assert _volume(mesh) > 0


def test_table_diagonals_cross_the_cube():
    """A diagonal on a cube face could be built again by the neighbouring cube: 4 faces on 1 edge."""
    corners = np.array(_CORNERS)
    table = _table()
    for case in range(256):
        tris = table[case][table[case, :, 0] >= 0]
        pairs, counts = torch.unique(
            torch.cat([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]).sort(dim=1).values, dim=0, return_counts=True
        )
        for a, b in pairs[counts == 2].tolist():  # inner edges of the case
            ends = corners[[*_EDGES[a], *_EDGES[b]]]
            assert not (ends == ends[0]).all(axis=0).any(), (case, a, b)  # the 4 corners span no common face


@pytest.mark.parametrize("seed", [*range(30), 34, 145, 147, 187, 198])
def test_small_random_fields_closed(seed):
    """Fields where fanning every loop from its first edge left an edge with four faces."""
    g = np.random.default_rng(seed).standard_normal((5 + seed % 4, 6, 7 + seed % 3))
    g[[0, -1]] = g[:, [0, -1]] = g[:, :, [0, -1]] = -1
    mesh = marching_cubes(g)
    assert _closed(mesh)
    assert _volume(mesh) > 0


def test_mask_colors_origin_and_errors():
    field = _sphere(16, 5.0)
    rgb = np.zeros((*field.shape, 3), np.uint8)
    rgb[..., 0] = 200
    mesh = marching_cubes(torch.as_tensor(field), origin=(1, 2, 3), colors=rgb)
    assert len(marching_cubes(field[::-1]).faces) == len(mesh.faces)  # negative strides
    assert mesh.colors.dtype == torch.uint8
    assert (mesh.colors[:, 0] == 200).all()
    assert torch.allclose(mesh.vertices.mean(0), torch.tensor([8.5, 9.5, 10.5]), atol=0.05)
    half = np.zeros(field.shape, bool)
    half[:8] = True
    assert len(marching_cubes(field, mask=half).faces) < len(mesh.faces)
    assert len(marching_cubes(np.zeros((4, 4, 4))).faces) == 0
    for bad in (np.zeros((4, 4)), np.zeros((1, 4, 4))):
        with pytest.raises(InputError, match="field"):
            marching_cubes(bad)
    with pytest.raises(InputError, match="NaN"):
        marching_cubes(np.full((3, 3, 3), np.nan))
    holes = field.copy()
    holes[8, 8, 8], holes[0, 0, 0] = np.nan, np.inf
    for inside in (np.ones(field.shape, bool), None):  # used samples: raise, not NaN vertices
        with pytest.raises(InputError, match="NaN"):
            marching_cubes(holes, mask=inside)
    valid = np.isfinite(holes)
    assert torch.isfinite(marching_cubes(holes, mask=valid).vertices).all()
    with pytest.raises(InputError, match="spacing"):
        marching_cubes(field, spacing=(1, 0, 1))
    with pytest.raises(InputError, match="mask"):
        marching_cubes(field, mask=half[:4])


def test_smooth_keeps_volume_and_reduces_steps():
    binary = (_sphere(32, 10.0) > 0).astype(np.float32)
    mesh = marching_cubes(binary, 0.5)
    smooth = mesh.smooth(20)
    assert torch.equal(smooth.faces, mesh.faces)

    def spread(m):
        return float((m.vertices - m.vertices.mean(0)).norm(dim=1).std())

    assert spread(smooth) < spread(mesh) / 2
    assert _volume(smooth) == pytest.approx(_volume(mesh), rel=0.03)
    with pytest.raises(InputError, match="strength"):
        mesh.smooth(strength=1.5)


def test_remove_islands():
    field = _sphere(32, 8.0)
    x, y, z = _grid(32)
    small = 1.5 - np.sqrt((x - 12) ** 2 + (y - 12) ** 2 + (z - 12) ** 2)
    mesh = marching_cubes(np.maximum(field, small))
    kept = mesh.remove_islands(200)
    assert 0 < len(kept.faces) < len(mesh.faces)
    assert _closed(kept)
    assert float((kept.vertices - 15.5).norm(dim=1).max()) < 9  # the small sphere in the corner is gone


def test_glb_colours_are_linear_light_on_a_non_metal(tmp_path):
    """glTF 2.0: COLOR_0 is linear, and a mesh without a material is shown as metal."""
    mesh = marching_cubes(_sphere(12, 4.0))
    grey = Mesh(mesh.vertices, mesh.faces, torch.full((len(mesh.vertices), 3), 128, dtype=torch.uint8))
    grey.save(tmp_path / "c.glb")
    raw = (tmp_path / "c.glb").read_bytes()
    n_json = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20 : 20 + n_json])
    view = gltf["bufferViews"][2]
    start = 28 + n_json + view["byteOffset"]
    rgba = np.frombuffer(raw[start : start + view["byteLength"]], "<u2").reshape(-1, 4) / 65535
    assert np.allclose(rgba, [0.2159, 0.2159, 0.2159, 1], atol=1e-4)  # sRGB 128 as linear light
    material = gltf["materials"][gltf["meshes"][0]["primitives"][0]["material"]]
    assert material["pbrMetallicRoughness"]["metallicFactor"] == 0


def test_writers(tmp_path):
    mesh = marching_cubes(_sphere(12, 4.0), colors=np.full((12, 12, 12, 3), 0.5))
    v, f = len(mesh.vertices), len(mesh.faces)
    mesh.save(tmp_path / "m.ply")
    raw = (tmp_path / "m.ply").read_bytes()
    head, body = raw.split(b"end_header\n", 1)
    assert f"element vertex {v}\n".encode() in head
    assert f"element face {f}\n".encode() in head
    assert len(body) == v * 15 + f * 13
    mesh.save(tmp_path / "m.obj")
    lines = (tmp_path / "m.obj").read_text().splitlines()
    assert sum(ln.startswith("v ") for ln in lines) == v
    assert sum(ln.startswith("f ") for ln in lines) == f
    mesh.save(tmp_path / "m.stl")
    raw = (tmp_path / "m.stl").read_bytes()
    assert struct.unpack("<I", raw[80:84])[0] == f
    assert len(raw) == 84 + 50 * f
    mesh.save(tmp_path / "m.glb")
    raw = (tmp_path / "m.glb").read_bytes()
    magic, version, total = struct.unpack("<III", raw[:12])
    assert (magic, version, total) == (0x46546C67, 2, len(raw))
    n_json = struct.unpack("<I", raw[12:16])[0]
    gltf = json.loads(raw[20 : 20 + n_json])
    assert gltf["accessors"][0]["count"] == v
    assert gltf["accessors"][-1]["count"] == 3 * f
    assert n_json % 4 == 0
    assert gltf["buffers"][0]["byteLength"] == len(raw) - 28 - n_json
    with pytest.raises(InputError, match=r"\.ply"):
        mesh.save(tmp_path / "m.xyz")
    with pytest.raises(InputError, match="no faces"):
        marching_cubes(np.zeros((3, 3, 3))).save(tmp_path / "e.ply")
    far = Mesh(mesh.vertices + torch.tensor([512_345.6, -4_321.0, 98.7]), mesh.faces)  # e.g. UTM metres
    far.save(tmp_path / "far.obj")
    back = [ln.split()[1:4] for ln in (tmp_path / "far.obj").read_text().splitlines() if ln.startswith("v ")]
    assert torch.equal(torch.tensor(np.array(back, np.float32)), far.vertices)  # float32 round trip
    extra = Mesh(torch.cat([mesh.vertices, torch.zeros(1, 3)]), mesh.faces)  # an unused vertex
    extra.save(tmp_path / "x.glb")
    raw = (tmp_path / "x.glb").read_bytes()
    n_json = struct.unpack("<I", raw[12:16])[0]
    view = json.loads(raw[20 : 20 + n_json])["bufferViews"][1]
    start = 28 + n_json + view.get("byteOffset", 0)
    normals = np.frombuffer(raw[start : start + view["byteLength"]], "<f4").reshape(-1, 3)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)  # glTF: NORMAL is unit length
    broken = mesh.vertices.clone()
    broken[0, 1] = float("nan")  # would be NaN in the GLB JSON (not JSON) and in the PLY
    for suffix in (".ply", ".glb"):
        with pytest.raises(InputError, match="finite"):
            Mesh(broken, mesh.faces).save(tmp_path / f"n{suffix}")
    trimesh = pytest.importorskip("trimesh")
    for suffix in (".ply", ".stl", ".glb", ".obj"):
        loaded = trimesh.load(tmp_path / f"m{suffix}", force="mesh", process=False)
        assert len(loaded.faces) == f, suffix


@pytest.mark.mlx
@pytest.mark.parametrize(
    "field",
    [_sphere(), _torus(), np.random.default_rng(0).standard_normal((9, 7, 11)), np.zeros((4, 5, 6))],
    ids=["sphere", "torus", "noise", "empty"],
)
def test_mlx_marching_cubes_is_bit_exact(field):
    mx = pytest.importorskip("mlx.core")
    from fastforks.stereo.geometry import mesh_mlx  # noqa: PLC0415 - imports mlx

    f = field.astype(np.float32)
    # a constant field: an empty surface; else an integer level (samples exactly on it where the field has them)
    level = 1.0 if f.max() == f.min() else float(np.round(np.median(f)))
    spacing, origin = (0.5, 1.25, 2.0), (-1.0, 0.25, 3.0)
    want = marching_cubes(torch.from_numpy(f), level, spacing=spacing, origin=origin)
    v, faces = mesh_mlx.marching_cubes(mx.array(f), level, spacing, origin)
    assert v.dtype == np.float32
    assert faces.dtype == np.int64
    np.testing.assert_array_equal(v, want.vertices.numpy())
    np.testing.assert_array_equal(faces, want.faces.numpy())


@pytest.mark.mlx
def test_mlx_marching_cubes_rejects_non_finite():
    mx = pytest.importorskip("mlx.core")
    from fastforks.stereo.geometry import mesh_mlx  # noqa: PLC0415 - imports mlx

    with pytest.raises(InputError, match="NaN / inf"):
        mesh_mlx.marching_cubes(mx.full((3, 3, 3), float("nan")), 0.0, (1.0, 1.0, 1.0), (0.0, 0.0, 0.0))


def test_numpy_mesh_smooth_and_remove_islands():
    """A mesh of NumPy arrays (torch-free outputs) processes like the torch one and stays NumPy."""
    mesh = marching_cubes(torch.from_numpy(_sphere(16, 5.0).astype(np.float32)), 0.0)
    host = Mesh(mesh.vertices.numpy(), mesh.faces.numpy())
    for got, want in ((host.smooth(3), mesh.smooth(3)), (host.remove_islands(10), mesh.remove_islands(10))):
        assert isinstance(got.vertices, np.ndarray)
        np.testing.assert_array_equal(got.vertices, want.vertices.numpy())
        np.testing.assert_array_equal(got.faces, want.faces.numpy())
