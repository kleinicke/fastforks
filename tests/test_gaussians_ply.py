"""The Gaussians `.ply` against the INRIA 3DGS convention, read back by an independent reader and re-rendered."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import torch

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks.multiview._api import MultiViewResult
from fastforks.multiview._gaussians import FIELDS, Gaussians
from fastforks.multiview._render import CLASSIC, render

C0 = 0.28209479177387814


def _gaussians(g: int, degree: int, seed: int = 0) -> Gaussians:
    gen = torch.Generator().manual_seed(seed)
    k = (degree + 1) ** 2
    q = torch.randn(g, 4, generator=gen)
    sh = torch.randn(g, 3, k, generator=gen) * 0.3
    sh[..., 16:] *= 4e-4  # AnySplat's degree-4 mask (0.1 * 0.25 ** 4)
    return Gaussians(
        means=torch.randn(g, 3, generator=gen) * 0.3 + torch.tensor([0.0, 0.0, 3.0]),
        scales=torch.rand(g, 3, generator=gen) * 0.15 + 0.03,
        rotations=q / q.norm(dim=1, keepdim=True),
        harmonics=sh,
        opacities=torch.rand(g, generator=gen) * 0.9 + 0.05,
    )


def _read_ply(path):
    """Independent minimal binary-PLY reader: `(names, {name: column})`; asserts a plain float vertex layout."""
    raw = path.read_bytes()
    head, body = raw.split(b"end_header\n", 1)
    lines = head.decode("ascii").splitlines()
    assert lines[:2] == ["ply", "format binary_little_endian 1.0"]
    n = int(lines[2].split()[-1])
    assert lines[2] == f"element vertex {n}"
    props = [line.split() for line in lines[3:]]
    assert all(p[:2] == ["property", "float"] for p in props)
    names = [p[2] for p in props]
    assert len(body) == n * len(names) * 4  # no trailing bytes
    arr = np.frombuffer(body, "<f4").reshape(n, len(names))
    return names, {name: arr[:, i] for i, name in enumerate(names)}


def _cov(g: Gaussians) -> torch.Tensor:
    w, x, y, z = g.rotations.unbind(-1)
    r = torch.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
         2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
         2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1,
    ).reshape(-1, 3, 3)  # fmt: skip
    m = r * g.scales[:, None, :]
    return m @ m.mT


def _from_ply(path) -> Gaussians:
    """What a 3DGS loader does with the file: exp(scale), sigmoid(opacity), normalised quaternion, f_rest regrouped."""
    names, c = _read_ply(path)

    def col(prefix: str) -> torch.Tensor:
        cols = [c[n].copy() for n in names if n.startswith(prefix)]
        return torch.from_numpy(np.stack(cols, 1)) if cols else torch.zeros(len(c["x"]), 0)

    rest = col("f_rest_")
    k = 1 + rest.shape[1] // 3
    sh = torch.cat([col("f_dc_")[:, :, None], rest.reshape(len(rest), 3, k - 1)], 2)  # INRIA: f_rest is channel-major
    q = col("rot_")
    return Gaussians(
        means=torch.from_numpy(np.stack([c["x"], c["y"], c["z"]], 1).copy()),
        scales=col("scale_").exp(),
        rotations=q / q.norm(dim=1, keepdim=True),
        harmonics=sh,
        opacities=torch.from_numpy(c["opacity"].copy()).sigmoid(),
    )


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    return 10 * math.log10(1 / max(float(((a - b) ** 2).mean()), 1e-12))


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4])
def test_ply_is_inria_3dgs(tmp_path, degree: int) -> None:
    g = _gaussians(40, degree)
    g.save(tmp_path / "s.ply")
    degree = min(degree, 3)
    names, c = _read_ply(tmp_path / "s.ply")
    nrest = 3 * ((degree + 1) ** 2 - 1)
    assert names == (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(nrest)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )
    assert not np.any([c[n] for n in ("nx", "ny", "nz")])
    np.testing.assert_allclose(c["opacity"], torch.logit(g.opacities).numpy(), rtol=1e-5, atol=1e-6)  # logit
    np.testing.assert_allclose(c["scale_1"], g.scales[:, 1].log().numpy(), rtol=1e-6)  # log
    q = np.stack([c[f"rot_{i}"] for i in range(4)], 1)
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-6)  # normalised, w first
    np.testing.assert_array_equal(q, g.rotations.numpy())
    for ch in range(3):  # DC: colour = 0.5 + C0 * f_dc (the 3DGS convention); f_rest channel-major
        np.testing.assert_array_equal(c[f"f_dc_{ch}"], g.harmonics[:, ch, 0].numpy())
        if nrest:
            k1 = (degree + 1) ** 2 - 1
            np.testing.assert_array_equal(c[f"f_rest_{ch * k1 + 1}"], g.harmonics[:, ch, 2].numpy())


@pytest.mark.parametrize("degree", [0, 3, 4])
def test_ply_roundtrip_renders_identically(tmp_path, degree: int) -> None:
    """The file's activations inverted the way viewers do, then our rasteriser: same pixels as the in-memory splat."""
    g = _gaussians(60, degree)
    g.save(tmp_path / "s.ply")
    back = _from_ply(tmp_path / "s.ply")
    hw, f = 48, 40.0
    k = torch.tensor([[f / hw, 0, 0.5], [0, f / hw, 0.5], [0, 0, 1.0]])[None]
    c2w = torch.eye(4)[None]

    def rend(x: Gaussians) -> torch.Tensor:
        sh = torch.zeros(len(x), 3, 16)
        sh[..., : min(16, x.harmonics.shape[-1])] = x.harmonics[..., :16]
        return render(x.means, _cov(x), x.opacities, sh, c2w, k, hw, hw, 0.1, 100.0, *CLASSIC)

    a, b = rend(g), rend(back)
    assert float(a.std()) > 0.01  # something was drawn
    assert _psnr(a, b) > 40  # degree 4 is cut to 3 in the file, the rasteriser (gsplat basis) has 16 terms
    if degree == 0:  # DC colour of one big opaque splat at the centre: 0.5 + C0 * f_dc, times alpha
        one = Gaussians(torch.tensor([[0.0, 0.0, 3.0]]), torch.full((1, 3), 0.5), g.rotations[:1], g.harmonics[:1],
                        torch.tensor([0.99]))  # fmt: skip
        centre = rend(_from_ply_roundtrip(tmp_path, one))[0][:, hw // 2, hw // 2]
        torch.testing.assert_close(centre, (0.5 + C0 * one.harmonics[0, :, 0]).clamp_min(0) * 0.99, atol=0.02, rtol=0)


@pytest.mark.parametrize("degree", [0, 3, 4])
def test_render_draws_the_scene_in_opencv_cameras(degree: int) -> None:
    """`Gaussians.render` = the rasteriser with `K` moved by half a pixel; one view or several, tensors or arrays."""
    g = _gaussians(60, degree)
    h, w, f = 40, 56, 45.0
    k = torch.tensor([[f, 0, 27.0], [0, f, 19.0], [0, 0, 1.0]])
    norm = torch.tensor([[f / w, 0, 27.5 / w], [0, f / h, 19.5 / h], [0, 0, 1.0]])[None]
    away = torch.eye(4)
    away[0, 3] = 0.4
    poses = torch.stack([torch.eye(4), away])
    sh = torch.zeros(60, 3, 16)
    sh[..., : min(16, g.harmonics.shape[-1])] = g.harmonics[..., :16]
    want = render(g.means, _cov(g), g.opacities, sh, poses, norm.expand(2, 3, 3), h, w, 0.01, 1e10, *CLASSIC).clamp(
        0, 1
    )
    got = g.render(poses, k, h, w)
    assert float(want[0].std()) > 0.01
    torch.testing.assert_close(got, want, atol=2e-4, rtol=0)
    torch.testing.assert_close(g.render(away.tolist(), k, h, w), got[1], atol=0, rtol=0)
    as_arrays = Gaussians(**{n: getattr(g, n).numpy() for n in FIELDS})
    host = as_arrays.render(poses.numpy(), k.numpy(), h, w)
    assert isinstance(host, np.ndarray)
    np.testing.assert_array_equal(host, got.numpy())
    assert float((dataclasses.replace(g, antialiased=True).render(poses, k, h, w) - got).abs().max()) > 0.01
    # a small splat at the centre of pixel (30, 10) lights that pixel most
    z = 2.0
    spot = Gaussians(torch.tensor([[(30 - 27) * z / f, (10 - 19) * z / f, z]]), torch.full((1, 3), 0.02),
                     g.rotations[:1], torch.ones(1, 3, 1), torch.tensor([0.9]))  # fmt: skip
    assert divmod(int(spot.render(torch.eye(4), k, h, w)[0].argmax()), w) == (10, 30)


def test_render_refuses_wrong_cameras() -> None:
    g, k = _gaussians(3, 0), torch.eye(3)
    for pose, intr, size, text in (
        (torch.eye(3), k, (8, 8), r"\[4, 4\]"),
        (torch.eye(4) * 2, k, (8, 8), "last row"),
        (torch.eye(4), k[None].expand(2, 3, 3), (8, 8), "intrinsics"),
        (torch.eye(4), k, (0, 8), "1 x 1"),
    ):
        with pytest.raises(InputError, match=text):
            g.render(pose, intr, *size)


def _from_ply_roundtrip(tmp_path, g: Gaussians) -> Gaussians:
    g.save(tmp_path / "one.ply")
    return _from_ply(tmp_path / "one.ply")


def test_ply_axes_documented() -> None:
    doc = Gaussians.__doc__ or ""
    assert "OpenCV" in doc  # x right, y down, z forward: the COLMAP / 3DGS training convention, viewers flip on import


@pytest.mark.parametrize("gaussians", [True, False], ids=["gaussians", "none"])
def test_numpy_runner_gaussians_follow_the_result_container(*, gaussians: bool) -> None:
    """An array runner hands out NumPy Gaussians: torch results (and `.to`) turn them into tensors, NumPy keeps them."""
    n = 5
    shapes = {"means": (n, 3), "scales": (n, 3), "rotations": (n, 4), "harmonics": (n, 3, 4), "opacities": (n,)}
    g = Gaussians(**{k: np.zeros(s, np.float32) for k, s in shapes.items()}) if gaussians else None
    result = MultiViewResult(
        depth=np.ones((2, 4, 4), np.float32),
        world_points=None,
        confidence=None,
        mask=None,
        intrinsics=None,
        cam_to_world=None,
        extras={},
        views=(0,),
        kind="metric",
        model="x@1",
        backend="portable",
        gaussians=g,
    )
    torched = result.to("cpu")
    assert isinstance(torched.depth, torch.Tensor)
    if not gaussians:
        assert torched.gaussians is None
        return
    assert all(isinstance(getattr(torched.gaussians, k), torch.Tensor) for k in shapes)
    back = torched.numpy()
    assert back["depth"].shape == (2, 4, 4)
    assert isinstance(arrays.convert(torched, "numpy").gaussians.means, np.ndarray)
