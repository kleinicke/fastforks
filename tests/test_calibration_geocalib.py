"""GeoCalib: the card, the pre-processing (resize / crop) and the device LM step."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastforks import calibration
from fastforks._core import registry
from fastforks._core.patch import override
from fastforks.calibration.models.geocalib import host
from fastforks.calibration.models.geocalib.fused_net import _hamburger
from fastforks.calibration.models.geocalib.model import _last_system, _resized, _tapped, preprocess
from fastforks.calibration.models.geocalib.net.camera import Pinhole
from fastforks.calibration.models.geocalib.net.gravity import Gravity
from fastforks.calibration.models.geocalib.net.lm_optimizer import LMOptimizer, optimizer_step
from fastforks.calibration.models.geocalib.net.misc import J_vecnorm, SphericalManifold
from fastforks.calibration.models.geocalib.net.modules import Hamburger
from fastforks.calibration.models.geocalib.net.perspective_fields import get_perspective_field
from fastforks.kernels import nmf, pinhole_fit
from fastforks.shared import mscan


def test_card() -> None:
    card, variant = registry.cards("calibration")["geocalib-pinhole"]
    assert variant.outputs[:5] == ("intrinsics", "gravity", "roll", "pitch", "vfov")
    assert card.params["camera_model"] == "pinhole"
    assert card.licence.code == "Apache-2.0"
    assert "geocalib-pinhole" in calibration.list_models()


def test_gravity_points_up_and_the_signs_of_roll_and_pitch() -> None:
    """As documented in `CalibrationResult`: x right, y down, z forward."""
    zero, angle = torch.zeros(()), torch.tensor(0.1)
    torch.testing.assert_close(Gravity.from_rp(zero, zero).vec3d, torch.tensor([0.0, -1.0, 0.0]))
    assert Gravity.from_rp(zero, angle).z > 0  # up leans forward: the camera looks up
    assert Gravity.from_rp(angle, zero).x < 0  # up leans to the left


def test_vecnorm_jacobian_exports_batch_wide_zero_guard() -> None:
    """One zero vector applies the upstream epsilon to the whole batch, including nonzero vectors."""

    class Jacobian(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return J_vecnorm(x)

    normal = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]])
    zero = normal.clone()
    zero[0] = 0
    exported = torch.export.export(Jacobian(), (normal,)).module()
    for x in (normal, zero):
        norm = torch.norm(x, dim=-1, keepdim=True).unsqueeze(-1)
        if (norm == 0).any():
            norm = norm + 1e-6
        expected = torch.eye(3) / norm - torch.einsum("...i,...j->...ij", x, x) / norm**3
        torch.testing.assert_close(J_vecnorm(x), expected, rtol=0, atol=0)
        torch.testing.assert_close(exported(x), expected, rtol=0, atol=0)


def test_householder_exports_small_sigma_guard() -> None:
    """The exported transform applies the same small-sigma adjustment as eager."""

    class Householder(torch.nn.Module):
        def forward(self, x: torch.Tensor):
            return SphericalManifold.householder_vector(x)

    normal = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, -3.0]])
    small = normal.clone()
    small[0] = torch.tensor([0.0, 0.0, 1.0])
    exported = torch.export.export(Householder(), (normal,)).module()
    for x in (normal, small):
        expected = Householder()(x)
        actual = exported(x)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(64, 97), (320, 499), (700, 1093), (1, 5)])
def test_kernel_resize(size: tuple[int, int]) -> None:
    """The kernel over the taps alone against the matrix products, for smaller and larger outputs and a batch."""
    image = torch.rand(2, 3, 480, 749, device="cuda")
    torch.testing.assert_close(_tapped(image, *size), _resized(image, *size), rtol=0, atol=2e-6)


def test_preprocess_shapes() -> None:
    """Shorter side to 320, crop to multiples of 32; scales and crop map back to the input."""
    x, scales, crop = preprocess(torch.rand(1, 3, 1920, 1440), 320, 32)
    assert x.shape == (1, 3, 416, 320)  # 426 -> 416
    torch.testing.assert_close(scales, torch.tensor([320 / 1440, 426 / 1920]))
    torch.testing.assert_close(crop, torch.tensor([0.0, -10.0]))
    x, _, crop = preprocess(torch.rand(2, 3, 300, 400), 320, 32)  # upscaled: no blur
    assert x.shape == (2, 3, 320, 416)
    assert crop.tolist() == [-10.0, 0.0]


@pytest.mark.parametrize("size", [(270, 480), (500, 330), (64, 70), (321, 1200)])
def test_resize_equals_kornias_blur_and_bilinear(size: tuple[int, int]) -> None:
    """One product per axis = the blur of the whole photo (reflect borders), then the bilinear resize."""
    x = torch.rand(2, 3, *size, generator=torch.Generator().manual_seed(0))
    side = 64
    new = [int(n * side / min(size)) for n in size]
    y = x
    if min(size) > side:
        for dim, n, m in ((3, size[1], new[1]), (2, size[0], new[0])):
            sigma = max((n / m - 1) / 2, 0.001)
            k = int(max(4 * sigma, 3)) | 1
            g = torch.exp(-((torch.arange(k) - k // 2.0) ** 2) / (2 * sigma**2))
            pad = [k // 2, k // 2, 0, 0] if dim == 3 else [0, 0, k // 2, k // 2]
            weight = (g / g.sum()).view(1, 1, *((1, k) if dim == 3 else (k, 1))).expand(3, 1, -1, -1)
            y = F.conv2d(F.pad(y, pad, mode="reflect"), weight, groups=3)
    want = F.interpolate(y, size=new, mode="bilinear")
    got, _, _ = preprocess(x, side, 1)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6)
    np.testing.assert_allclose(host.preprocess(x.numpy(), side, 1)[0], want.numpy(), rtol=0, atol=1e-6)


def test_optimizer_step_solves_and_fails_to_zero() -> None:
    torch.manual_seed(0)
    a = torch.randn(2, 3, 3)
    h = a @ a.transpose(1, 2) + torch.eye(3)
    g = torch.randn(2, 3)
    lamb = torch.zeros(2)
    d = optimizer_step(g, h, lamb)
    h_damped = h + h.diagonal(dim1=-2, dim2=-1).mul(0).clamp(min=1e-6).diag_embed()
    torch.testing.assert_close(d, torch.linalg.solve(h_damped, g), atol=1e-5, rtol=1e-5)
    bad = h.clone()
    bad[1] = -torch.eye(3)  # not positive definite: the whole batch takes a zero step (as upstream)
    assert not optimizer_step(g, bad, lamb).any()


def _fields(batch: int, h: int, w: int, noise: float) -> dict[str, torch.Tensor]:
    """Perspective fields of cameras with different lenses and tilts, with random confidences."""
    torch.manual_seed(h + batch)
    focal = torch.tensor([0.6, 1.1, 2.5])[:batch] * h
    camera = Pinhole.from_dict({"width": torch.full((batch,), w), "height": torch.full((batch,), h), "f": focal})
    gravity = Gravity.from_rp(torch.tensor([0.1, -0.5, 1.2])[:batch], torch.tensor([-0.3, 0.6, 0.05])[:batch])
    up, latitude = get_perspective_field(camera, gravity)
    fields = {"up_field": up + noise * torch.randn_like(up)}
    fields |= {"latitude_field": latitude + noise * torch.randn_like(latitude)}
    return fields | {"up_confidence": torch.rand(batch, h, w), "latitude_confidence": torch.rand(batch, h, w)}


ANGLES = ("roll", "pitch", "vfov")


def _upstream_uncertainties(out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Upstream's, from its system in roll, pitch and focal length; it divides the field of view's by sqrt(2)."""
    return {f"{k}_uncertainty": out[f"{k}_uncertainty"] * (2**0.5 if k == "vfov" else 1) for k in ANGLES}


def test_uncertainties_equal_upstreams() -> None:
    """The closed form from the fit's own system, in PyTorch and in NumPy, for a batch."""
    scales = torch.tensor([0.5, 0.5], dtype=torch.float64)  # upstream ignores that the fit keeps fx / fy
    fields = {k: v.double() for k, v in _fields(3, 32, 64, 0.05).items()}
    want = _upstream_uncertainties(LMOptimizer({"camera_model": "pinhole"}).eval()(fields | {"scales": scales}))
    fitter = LMOptimizer({"camera_model": "pinhole"}).eval()
    override(fitter, _last_system, "estimate_uncertainty")
    out = fitter(fields | {"scales": scales})
    got = host.uncertainties(out["hess"], out["tangent"], out["gravity"].vec3d, out["camera"].vfov.sin())
    fit = host._Fit({k: v.numpy() for k, v in fields.items()}, scales.numpy())
    fit.run()
    sine = np.sin(2 * np.arctan(16 / fit.f[:, 1]))
    host_got = host.uncertainties(fit.hess, host._j_plus(fit.g), fit.g, sine)
    for name, value in want.items():
        torch.testing.assert_close(got[name], value, rtol=1e-4, atol=0)
        np.testing.assert_allclose(host_got[name], value.numpy(), rtol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize(("h", "w"), [(32, 64), (320, 416)])
@pytest.mark.parametrize("noise", [0.0, 0.05])
@pytest.mark.parametrize("batch", [1, 3])
def test_kernel_fit_matches_optimizer(h: int, w: int, noise: float, batch: int) -> None:
    """The kernels stop at upstream's camera and gravity, for a batch too (one damping per image, one stop)."""
    fields = _fields(batch, h, w, noise)
    up, latitude, *confidences = (t.half().cuda() for t in fields.values())
    scales = torch.tensor([0.5, 0.5], device="cuda")
    fitter = LMOptimizer({"camera_model": "pinhole"}).eval()
    want = fitter({k: v.half().double().cuda() for k, v in fields.items()} | {"scales": scales.double()})
    f, g, hess, tangent = pinhole_fit.fit_perspective(up, latitude, tuple(confidences), scales, fitter.num_steps)
    torch.testing.assert_close(f.double(), want["camera"].f, rtol=1e-4, atol=0)
    torch.testing.assert_close(g.double(), want["gravity"].vec3d, rtol=0, atol=1e-4)
    got = host.uncertainties(hess, tangent, g, want["camera"].vfov.sin())
    for name, value in _upstream_uncertainties(want).items():
        torch.testing.assert_close(got[name], value, rtol=5e-3, atol=0)


@pytest.mark.gpu
def test_kernel_fit_checks_its_input() -> None:
    fields = [torch.zeros(1, c, 4, 4, device="cuda") for c in (2, 1, 1, 1)]
    with pytest.raises(ValueError, match="fp16 fields"):
        pinhole_fit.fit_perspective(fields[0], fields[1], (fields[2], fields[3]), torch.ones(2, device="cuda"), 1)


@pytest.mark.gpu
@pytest.mark.parametrize(("n", "d"), [(1, 64), (77, 128), (1300, 512)])
def test_kernel_nmf_matches_float32(n: int, d: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    x = 3 * torch.rand(n, d, device="cuda") * (torch.rand(n, d, device="cuda") > 0.4)
    bases = F.normalize(torch.rand(d, nmf.RANK, device="cuda"), dim=0)
    want_c, want_b = mscan.nmf(x.half().float()[None], bases[None])
    want = (want_c @ want_b.mT)[0]
    coef, b = nmf.factorise(x.half(), bases, mscan.NMF_STEPS)
    error = (coef.float() @ b.float() - want).norm() / want.norm()
    assert error < 2e-3, float(error)


@pytest.mark.gpu
def test_kernel_hamburger_matches_modules() -> None:
    """A batch of two, of an odd size."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    ham = Hamburger().cuda().eval()
    ham.bases = F.normalize(torch.rand(1, 512, nmf.RANK, device="cuda"), dim=1)
    x = torch.rand(2, 512, 9, 13, device="cuda")
    with torch.inference_mode():
        want = ham(x)
        ham.ham_in.half(), ham.ham_out.half()
        got = _hamburger(ham, x.half().contiguous(memory_format=torch.channels_last))
    torch.testing.assert_close(got.float(), want, rtol=0, atol=1e-2)
