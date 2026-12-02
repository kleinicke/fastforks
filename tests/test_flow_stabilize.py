"""`flow.stabilize` on synthetic shaky videos: a camera panning over a texture with known jitter, exact flow."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torch.nn.functional as tf
from PIL import Image

from fastforks import flow
from fastforks._core.errors import InputError

if TYPE_CHECKING:
    from pathlib import Path

H, W, T = 96, 128, 40


def _texture() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.rand(1, 3, 60, 80, generator=g)
    x = tf.interpolate(x, size=(240, 320), mode="bicubic", align_corners=False)
    return (x + 0.3 * tf.interpolate(torch.rand(1, 3, 120, 160, generator=g), size=(240, 320))).clamp(0, 1) / 1.3


def _camera(t: torch.Tensor, rng: np.random.Generator) -> np.ndarray:
    """`[T, 3, 3]` frame pixel -> texture pixel: a steady pan plus shake (shift +-3 px, roll +-1 degree)."""
    n = len(t)
    shake = rng.uniform(-1, 1, (n, 3)) * np.array([3, 3, math.radians(1)])
    out = np.zeros((n, 3, 3))
    for k in range(n):
        a = math.radians(2) * k / n + shake[k, 2]
        c, s = math.cos(a), math.sin(a)
        to_centre = np.array([[1, 0, -(W - 1) / 2], [0, 1, -(H - 1) / 2], [0, 0, 1]])
        move = np.array([[c, -s, 100 + 1.5 * k + shake[k, 0]], [s, c, 120 + 0.3 * k + shake[k, 1]], [0, 0, 1]])
        out[k] = move @ to_centre
    return out


def _render(texture: torch.Tensor, cams: np.ndarray) -> torch.Tensor:
    ys, xs = np.mgrid[0:H, 0:W]
    pts = np.stack((xs, ys, np.ones_like(xs)), -1).reshape(-1, 3) @ cams.transpose(0, 2, 1)
    th, tw = texture.shape[-2:]
    grid = torch.from_numpy(pts[..., :2] / np.array([tw - 1, th - 1]) * 2 - 1).float().view(len(cams), H, W, 2)
    return tf.grid_sample(texture.expand(len(cams), -1, -1, -1), grid, align_corners=True)


class _Flow:
    """Exact flow from the known cameras (each frame found by its pixels), 20 % of the pixels random."""

    device = torch.device("cpu")

    def __init__(self, frames: torch.Tensor, cams: np.ndarray, junk: int | None = None) -> None:
        self.frames, self.cams, self.junk = frames, cams, junk

    def _index(self, x: torch.Tensor) -> int:
        return int((self.frames - x).abs().flatten(1).mean(1).argmin())

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> SimpleNamespace:
        ys, xs = np.mgrid[0:H, 0:W]
        p = np.stack((xs, ys, np.ones_like(xs)), -1).reshape(-1, 3).astype(np.float64)
        rng = np.random.default_rng(len(a))
        out = []
        for x, y in zip(a, b, strict=True):
            i, j = self._index(x), self._index(y)
            q = p @ (np.linalg.inv(self.cams[j]) @ self.cams[i]).T
            f = q[:, :2] / q[:, 2:] - p[:, :2]
            bad = rng.random(len(f)) < (1.0 if self.junk in (i, j) else 0.2)
            f[bad] = rng.uniform(-20, 20, (int(bad.sum()), 2))
            out.append(torch.from_numpy(f.T.reshape(2, H, W)).float())
        return SimpleNamespace(flow=torch.stack(out))


def _video(seed: int = 0) -> tuple[torch.Tensor, np.ndarray]:
    cams = _camera(torch.arange(T), np.random.default_rng(seed))
    return _render(_texture(), cams), cams


def _apply(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.c_[p, np.ones(len(p))] @ m.T
    return q[:, :2] / q[:, 2:]


CORNERS = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1], [(W - 1) / 2, (H - 1) / 2]], float)


@pytest.mark.parametrize("motion", ["similarity", "affine", "homography"])
def test_path_and_steady_output(motion: str) -> None:
    frames, cams = _video()
    out = flow.stabilize(frames, flow=_Flow(frames, cams), motion=motion)  # ty: ignore[invalid-argument-type]
    assert out.frames.shape == (T, 3, H, W)
    assert out.frames.dtype == torch.uint8
    # the path: frame t -> frame 0
    for t in range(T):
        truth = _apply(np.linalg.inv(cams[0]) @ cams[t], CORNERS)
        assert np.abs(_apply(out.path[t].numpy(), CORNERS) - truth).max() < 0.1
    assert (out.inliers > 0.7).all()
    # the output camera (output pixel -> texture) is steady: second differences of its centre and roll vs the input
    view = cams @ out.warps.numpy()
    centre = np.array([_apply(m, CORNERS[4:])[0] for m in view])
    roll = np.arctan2(view[:, 1, 0], view[:, 0, 0])
    shaky = np.array([_apply(m, CORNERS[4:])[0] for m in cams])
    jerk = np.abs(np.diff(centre, 2, axis=0)).mean() / np.abs(np.diff(shaky, 2, axis=0)).mean()
    assert jerk < 0.15
    assert np.abs(np.diff(roll, 2)).mean() < 0.15 * np.abs(np.diff(np.arctan2(cams[:, 1, 0], cams[:, 0, 0]), 2)).mean()
    # the crop: within the budget and no border shows
    assert 1 < out.zoom <= 1 / 0.9 + 1e-9
    assert out.mask.all()


def test_steady_pan_is_kept_up_to_the_ends() -> None:
    """A shake-free pan needs no correction: the smooth path is the path, also at the first and last frames."""
    k = np.arange(T)
    cams = np.tile(np.eye(3), (T, 1, 1))
    cams[:, 0, 2], cams[:, 1, 2] = 40 + 2.0 * k, 50 + 0.5 * k
    frames = _render(_texture(), cams)
    out = flow.stabilize(frames, flow=_Flow(frames, cams), smoothing=8)  # ty: ignore[invalid-argument-type]
    shift = np.array([np.abs(_apply(m, CORNERS) - CORNERS).max() for m in out.warps.numpy()])
    assert shift.max() < 0.05
    assert out.zoom < 1.001


def test_frames_follow_the_warps() -> None:
    """Every output pixel is input frame t bilinearly sampled at `warps[t] @ pixel` (numpy reference)."""
    frames, cams = _video(1)
    out = flow.stabilize(frames, flow=_Flow(frames, cams), smoothing=5)  # ty: ignore[invalid-argument-type]
    ys, xs = np.mgrid[0:H, 0:W]
    pix = np.stack((xs, ys), -1).reshape(-1, 2).astype(np.float64)
    for t in (0, 17, T - 1):
        q = _apply(out.warps[t].numpy(), pix)
        x0, y0 = np.floor(q).astype(int).T
        fx, fy = (q - np.floor(q)).T
        img = frames[t].permute(1, 2, 0).double().numpy()
        x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
        ref = (
            img[y0, x0] * ((1 - fx) * (1 - fy))[:, None]
            + img[y0, x1] * (fx * (1 - fy))[:, None]
            + img[y1, x0] * ((1 - fx) * fy)[:, None]
            + img[y1, x1] * (fx * fy)[:, None]
        )
        got = out.frames[t].permute(1, 2, 0).reshape(-1, 3).numpy().astype(int)
        assert np.abs(got - np.round(ref * 255)).max() <= 1


def test_no_crop_shows_borders_and_keeps_the_full_correction() -> None:
    frames, cams = _video(2)
    out = flow.stabilize(frames, flow=_Flow(frames, cams), max_crop=None)  # ty: ignore[invalid-argument-type]
    assert out.zoom == 1
    assert not out.mask.all()
    assert (out.frames.permute(1, 0, 2, 3)[:, ~out.mask] == 0).all()
    np.testing.assert_allclose((out.path @ out.warps).numpy(), out.smoothed.numpy(), atol=1e-9)


def test_small_budget_pulls_towards_the_shaky_path() -> None:
    frames, cams = _video(3)
    full = flow.stabilize(frames, flow=_Flow(frames, cams), max_crop=None)  # ty: ignore[invalid-argument-type]
    tight = flow.stabilize(frames, flow=_Flow(frames, cams), max_crop=0.02)  # ty: ignore[invalid-argument-type]
    assert tight.zoom <= 1 / 0.98 + 1e-9
    assert tight.mask.float().mean() > 0.999

    def shift(v: flow.StabilizedVideo) -> np.ndarray:  # the correction before the zoom, px at the corners and centre
        m = np.linalg.solve(v.path.numpy(), v.smoothed.numpy())
        return np.array([np.abs(_apply(x, CORNERS) - CORNERS).max() for x in m])

    assert (shift(tight) <= shift(full) + 1e-6).all()
    assert shift(tight).max() > 0.5  # still corrected, less


def test_unmatched_frame_is_taken_as_still(tmp_path: Path) -> None:
    frames, cams = _video(4)
    with pytest.warns(UserWarning, match=r"frames \[19, 20\]"):
        out = flow.stabilize(frames, flow=_Flow(frames, cams, junk=20))  # ty: ignore[invalid-argument-type]
    assert out.inliers[19] == out.inliers[20] == 0
    assert (out.inliers[:19] > 0.7).all()
    # a folder of frames (uint8 PNGs) gives the same path
    for t in range(6):
        Image.fromarray((frames[t].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(tmp_path / f"{t}.png")
    small = flow.stabilize(tmp_path, flow=_Flow(frames[:6], cams[:6]))  # ty: ignore[invalid-argument-type]
    assert small.frames.shape == (6, 3, H, W)
    np.testing.assert_allclose(small.path.numpy(), out.path[:6].numpy(), atol=0.2)


def test_errors() -> None:
    frames, cams = _video()
    fake = _Flow(frames, cams)
    with pytest.raises(InputError, match="at least 2 frames"):
        flow.stabilize(frames[:1], flow=fake)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="smoothing"):
        flow.stabilize(frames, flow=fake, smoothing=0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="max_crop"):
        flow.stabilize(frames, flow=fake, max_crop=0.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="motion"):
        flow.stabilize(frames, flow=fake, motion="rigid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="one size"):
        flow.stabilize([frames[0], frames[1, :, :64]], flow=fake)  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="folder"):
        flow.stabilize("no/such/folder", flow=fake)  # ty: ignore[invalid-argument-type]
