"""`matching.detect_changes` on a synthetic scene: a known box changed between two views related by a homography."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as tf

from fastforks._core.errors import InputError
from fastforks.matching import detect_changes
from fastforks.matching.changes import _otsu

H, W = 240, 320
BOX = (150, 80, 210, 130)  # x0, y0, x1, y1 in pixels of `before`
HOM = np.array([[1.03, 0.02, -6.0], [-0.015, 1.02, 4.0], [1e-5, 0, 1.0]])  # before -> after pixels


def _render(x: np.ndarray, y: np.ndarray, *, changed: bool) -> torch.Tensor:
    """The scene at `before` pixel coordinates `x, y`: smooth colour waves, and a red object inside BOX when changed."""
    g = np.random.default_rng(0)
    f = g.uniform(0.02, 0.12, (3, 4, 2))
    ph = g.uniform(0, 6.3, (3, 4))
    rgb = np.stack([0.5 + 0.12 * sum(np.sin(f[c, k, 0] * x + f[c, k, 1] * y + ph[c, k]) for k in range(4))
                    for c in range(3)])  # fmt: skip
    if changed:
        x0, y0, x1, y1 = BOX
        inside = (x >= x0 - 0.5) & (x < x1 - 0.5) & (y >= y0 - 0.5) & (y < y1 - 0.5)
        rgb = np.where(inside, np.array([0.95, 0.1, 0.1])[:, None, None], rgb)
    return torch.from_numpy(rgb).float().clamp(0, 1)


def _pair() -> tuple[torch.Tensor, torch.Tensor]:
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    before = _render(xs, ys, changed=False)
    src = _apply(np.linalg.inv(HOM), np.c_[xs.ravel(), ys.ravel()]).T.reshape(2, H, W)  # after pixel -> scene
    after = _render(src[0], src[1], changed=True)  # the second camera: the object appeared, another exposure
    return before, after * 0.8 + 0.05


def _apply(hom: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.c_[p, np.ones(len(p))] @ hom.T
    return q[:, :2] / q[:, 2:]


class _Sparse:
    sparse = True

    def __call__(self, b: torch.Tensor, a: torch.Tensor) -> SimpleNamespace:
        assert b.shape[-2:] == a.shape[-2:]
        assert min(b.min(), a.min()) >= 0  # models refuse values off [0, 1] (resampling ulps)
        assert max(b.max(), a.max()) <= 1
        s = b.shape[-1] / W  # the photos may be compared at a smaller size
        ys, xs = np.mgrid[5:H:12, 5:W:12]
        p1 = np.c_[xs.ravel(), ys.ravel()].astype(np.float64)
        p2 = _apply(HOM, p1)
        p1, p2 = ((p + 0.5) * s - 0.5 for p in (p1, p2))
        return SimpleNamespace(matches=lambda: (torch.from_numpy(p1).float(), torch.from_numpy(p2).float()))


class _Dense:
    sparse = False

    def __call__(self, b: torch.Tensor, a: torch.Tensor) -> SimpleNamespace:  # noqa: ARG002
        ys, xs = np.mgrid[0:H, 0:W]
        warp = _apply(HOM, np.c_[xs.ravel(), ys.ravel()].astype(np.float64)).T.reshape(2, H, W)
        cert = np.ones((H, W), np.float32)
        x0, y0, x1, y1 = BOX
        cert[y0:y1, x0:x1] = 0.01  # a dense matcher finds no match on the new object
        return SimpleNamespace(warp=torch.from_numpy(warp).float(), certainty=torch.from_numpy(cert))


class _Features:
    """Patch features: 8x8 average-pooled colour, normalised per channel (a stand-in for a backbone)."""

    def __call__(self, x: torch.Tensor, size: int) -> SimpleNamespace:  # noqa: ARG002
        assert x.min() >= 0
        assert x.max() <= 1
        f = tf.avg_pool2d(x[None], 8)[0]
        f = f - f.mean((1, 2), keepdim=True)
        return SimpleNamespace(feature_map=lambda: f)


def _iou(box: list[float], ref: tuple[int, ...]) -> float:
    ix = max(0.0, min(box[2], ref[2]) - max(box[0], ref[0]))
    iy = max(0.0, min(box[3], ref[3]) - max(box[1], ref[1]))
    union = (box[2] - box[0]) * (box[3] - box[1]) + (ref[2] - ref[0]) * (ref[3] - ref[1]) - ix * iy
    return ix * iy / union


@pytest.mark.parametrize(("align", "matcher", "features"), [("homography", _Sparse(), None),
                                                             ("warp", _Dense(), _Features())])  # fmt: skip
def test_detect_changes_finds_the_box(align: str, matcher, features) -> None:
    before, after = _pair()
    ch = detect_changes(before, after, align=align, matcher=matcher, features=features, device="cpu")
    assert ch.mask.shape == (H, W)
    assert ch.aligned.shape == (3, H, W)
    assert len(ch.boxes) == 1, ch.to_dict()
    assert _iou(ch.boxes[0].tolist(), BOX) > 0.85
    x0, y0, x1, y1 = BOX
    truth = torch.zeros(H, W, dtype=torch.bool)
    truth[y0:y1, x0:x1] = True
    precision = (ch.mask & truth).sum() / ch.mask.sum()
    recall = (ch.mask & truth).sum() / truth.sum()
    assert precision > 0.9
    assert recall > 0.8  # the one-patch search (misalignment tolerance) trims the border of the box
    assert not ch.valid[0, 0]  # the second view does not cover the top-left corner
    assert ch.valid[H // 2, W // 2]
    if align == "homography":
        np.testing.assert_allclose(ch.homography / ch.homography[2, 2], HOM, atol=1e-3)
        assert ch.matches > 400
    d = json.loads(json.dumps(ch.to_dict()))
    assert d["boxes"][0]["area"] == int(ch.areas[0])
    assert d["align"] == align


def test_detect_changes_working_size_and_no_change() -> None:
    before, after = _pair()
    big = [tf.interpolate(x[None], (2 * H, 2 * W), mode="bilinear", align_corners=False)[0] for x in (before, after)]
    ch = detect_changes(*big, matcher=_Sparse(), features=None, max_size=W, device="cpu")
    assert ch.mask.shape == (2 * H, 2 * W)  # outputs at `before`'s size
    assert _iou((ch.boxes[0] / 2).tolist(), BOX) > 0.8
    np.testing.assert_allclose(ch.homography[:2, 2], HOM[:2, 2] * 2, atol=0.2)  # original pixels
    same = detect_changes(before, before * 0.9, align="none", features=None, device="cpu")
    assert len(same.boxes) == 0
    assert same.threshold >= 0.25
    assert not same.mask.any()


def test_detect_changes_errors() -> None:
    before, after = _pair()
    with pytest.raises(InputError, match="align must be"):
        detect_changes(before, after, align="affine", device="cpu")  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="needs a dense matcher"):
        detect_changes(before, after, align="warp", matcher=_Sparse(), features=None, device="cpu")
    with pytest.raises(InputError, match="threshold must be"):
        detect_changes(before, after, threshold=2.0, device="cpu")

    class _Few(_Sparse):
        def __call__(self, b: torch.Tensor, a: torch.Tensor) -> SimpleNamespace:  # noqa: ARG002
            return SimpleNamespace(matches=lambda: (torch.zeros(3, 2), torch.zeros(3, 2)))

    with pytest.raises(InputError, match="not enough to align"):
        detect_changes(before, after, matcher=_Few(), features=None, device="cpu")
    with pytest.raises(InputError, match="one photo"):
        detect_changes(torch.zeros(2, 3, H, W), after, align="none", device="cpu")


def test_otsu_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    v = np.clip(np.concatenate([rng.normal(0.15, 0.05, 5000), rng.normal(0.7, 0.08, 1000)]), 0, 1)
    cands = np.arange(1, 256) / 256
    cands = cands[(cands >= v.min()) & (cands < v.max())]  # both classes non-empty
    best = max(cands, key=lambda t: (v <= t).mean() * (v > t).mean() * (v[v <= t].mean() - v[v > t].mean()) ** 2)
    assert abs(_otsu(torch.from_numpy(v)) - best) <= 2 / 256
    assert 0.3 < best < 0.55
