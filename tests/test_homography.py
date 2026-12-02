"""`estimate_homography`: synthetic homographies, affine maps and similarities with noise and outliers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastforks._core.errors import InputError
from fastforks.matching import Homography, estimate_homography


def random_model(model: str, gen: torch.Generator) -> torch.Tensor:
    """A random `[3, 3]` transform of an 800x600 image onto a similar view."""
    a = float(torch.rand(1, generator=gen)) * 0.6 - 0.3
    s = 0.8 + 0.4 * float(torch.rand(1, generator=gen))
    t = torch.randn(2, generator=gen) * 40
    h = torch.eye(3, dtype=torch.float64)
    h[:2, :2] = s * torch.tensor([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    h[:2, 2] = t
    if model != "similarity":
        h[:2, :2] += torch.randn(2, 2, generator=gen, dtype=torch.float64) * 0.08
    if model == "homography":
        h[2, :2] = torch.randn(2, generator=gen, dtype=torch.float64) * 2e-4
    return h


def scene(model: str, n: int = 400, outliers: float = 0.4, noise: float = 0.5, seed: int = 0) -> tuple:
    gen = torch.Generator().manual_seed(seed)
    h = random_model(model, gen)
    p1 = torch.rand(n, 2, generator=gen, dtype=torch.float64) * torch.tensor([800.0, 600.0], dtype=torch.float64)
    q = torch.cat((p1, torch.ones(n, 1, dtype=torch.float64)), 1) @ h.T
    p2 = q[:, :2] / q[:, 2:] + torch.randn(n, 2, generator=gen, dtype=torch.float64) * noise
    bad = torch.rand(n, generator=gen) < outliers
    p2[bad] = torch.rand(int(bad.sum()), 2, generator=gen, dtype=torch.float64) * 800
    return p1.float(), p2.float(), h, ~bad


def corner_error(h: torch.Tensor, ref: torch.Tensor) -> float:
    """Largest distance of the mapped image corners, in pixels."""
    c = torch.tensor([[0, 0, 1], [800, 0, 1], [0, 600, 1], [800, 600, 1]], dtype=torch.float64)
    a, b = c @ h.double().T, c @ ref.double().T
    return float((a[:, :2] / a[:, 2:] - b[:, :2] / b[:, 2:]).norm(dim=1).max())


def numpy_dlt(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Reference: normalised DLT (Hartley-Zisserman alg. 4.2), SVD null vector."""

    def norm(p: np.ndarray) -> np.ndarray:
        c, s = p.mean(0), np.sqrt(2) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    t1, t2 = norm(p1), norm(p2)
    a = np.c_[p1, np.ones(len(p1))] @ t1.T
    b = np.c_[p2, np.ones(len(p2))] @ t2.T
    rows = []
    for (x, y, _), (u, v, _) in zip(a, b, strict=True):
        rows += [[-x, -y, -1, 0, 0, 0, u * x, u * y, u], [0, 0, 0, -x, -y, -1, v * x, v * y, v]]
    h = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    h = np.linalg.inv(t2) @ h @ t1
    return h / h[2, 2]


@pytest.mark.parametrize("model", ["homography", "affine", "similarity"])
def test_recovers_the_model_through_outliers(model: str) -> None:
    p1, p2, h, good = scene(model)
    est = estimate_homography(p1, p2, model=model)
    assert isinstance(est, Homography)
    assert bool(est.ok)
    assert est.H.shape == (3, 3)
    assert corner_error(est.H, h) < 1.0
    assert float(est.H[2, 2]) == pytest.approx(1.0)
    # the inliers are the true inliers within the threshold
    recall = float((est.inliers & good).sum() / good.sum())
    assert recall > 0.97
    assert float((est.inliers & ~good).sum()) <= 3
    if model == "similarity":  # a rotation times a scale
        a = est.H[:2, :2]
        assert torch.allclose(a[0, 0], a[1, 1], atol=1e-5)
        assert torch.allclose(a[0, 1], -a[1, 0], atol=1e-5)  # float32: a rotation near 0 differs in the last bits
    if model != "homography":
        assert torch.equal(est.H[2], torch.tensor([0.0, 0.0, 1.0]))


def test_matches_the_numpy_dlt_on_the_inliers() -> None:
    p1, p2, _, _ = scene("homography", noise=1.0)
    est = estimate_homography(p1, p2)
    ref = numpy_dlt(p1[est.inliers].double().numpy(), p2[est.inliers].double().numpy())
    assert corner_error(est.H, torch.from_numpy(ref)) < 0.5


def test_matches_opencv() -> None:
    cv2 = pytest.importorskip("cv2")
    p1, p2, h, _ = scene("homography", noise=1.0)
    ref, _ = cv2.findHomography(p1.numpy(), p2.numpy(), cv2.RANSAC, 3.0, maxIters=2000, confidence=0.99999)
    est = estimate_homography(p1, p2)
    assert corner_error(est.H, h) <= corner_error(torch.from_numpy(ref), h) + 0.5


def test_batch_equals_single_pairs_and_mask_pads() -> None:
    scenes = [scene("homography", seed=s) for s in range(3)]
    p1, p2 = torch.stack([s[0] for s in scenes]), torch.stack([s[1] for s in scenes])
    mask = torch.ones(3, 400, dtype=torch.bool)
    mask[1, 300:] = False  # pair 1 has only 300 matches
    est = estimate_homography(p1, p2, mask=mask)
    assert est.H.shape == (3, 3, 3)
    assert est.inliers.shape == (3, 400)
    assert est.ok.all()
    assert not est.inliers[1, 300:].any()
    for i, (_, _, h, _) in enumerate(scenes):
        assert corner_error(est.H[i], h) < 1.0
    one = estimate_homography(p1[1, :300], p2[1, :300])
    assert corner_error(one.H, est.H[1]) < 0.2


def test_numpy_inputs() -> None:
    p1, p2, h, _ = scene("affine")
    est = estimate_homography(p1.numpy(), p2.numpy(), model="affine")
    assert corner_error(est.H, h) < 1.0


def test_random_matches_give_few_inliers() -> None:
    gen = torch.Generator().manual_seed(1)
    p1, p2 = torch.rand(200, 2, generator=gen) * 800, torch.rand(200, 2, generator=gen) * 800
    est = estimate_homography(p1, p2, model="similarity", threshold=1.0)
    assert int(est.inliers.sum()) < 20


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"model": "projective"}, "model must be"),
        ({"threshold": 0.0}, "threshold must be positive"),
    ],
)
def test_bad_options(kwargs: dict, message: str) -> None:
    p1, p2, _, _ = scene("affine", n=20)
    with pytest.raises(InputError, match=message):
        estimate_homography(p1, p2, **kwargs)


def test_too_few_matches() -> None:
    with pytest.raises(InputError, match="at least 4 matches"):
        estimate_homography(torch.zeros(3, 2), torch.zeros(3, 2))
