"""`multiview.keyframes` / `video_scene`: sharp frames at the set motion; windows chained back into one Sim(3) frame."""

import math
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from fastforks import multiview
from fastforks._core.errors import InputError
from fastforks._core.image import video_frames
from fastforks._core.model import Backend
from fastforks.multiview import _video

H, W = 24, 32
K = torch.tensor([[30.0, 0, (W - 1) / 2], [0, 30.0, (H - 1) / 2], [0, 0, 1]], dtype=torch.float64)


def _rotation(axis, angle):
    a = torch.as_tensor(axis, dtype=torch.float64)
    a = a / a.norm()
    x = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(angle) * x + (1 - math.cos(angle)) * x @ x


def _sim(s, rot, t):
    m = torch.eye(4, dtype=torch.float64)
    m[:3, :3], m[:3, 3] = s * rot, torch.as_tensor(t, dtype=torch.float64)
    return m


class _Model:
    """Stand-in feed-forward model: each window's cameras in the frame of its first view, at its own scale."""

    def __init__(self, c2w, depth, *, cam_to_world="unused"):
        self.c2w, self.depth = c2w, depth
        self._runner = SimpleNamespace(per_view=True, intrinsics="unused", cam_to_world=cam_to_world, min_views=1,
                                       max_views=None)  # fmt: skip
        self.variant = SimpleNamespace(ref="stub@1")
        self.calls = []

    def __call__(self, frames):
        ids = list(frames)
        self.calls.append(ids)
        s = 0.5 + 0.5 * len(self.calls) if len(self.calls) > 1 else 1.0  # an unknown scale per later window
        to_win = torch.linalg.inv(self.c2w[ids[0]] @ _sim(s, torch.eye(3, dtype=torch.float64), (0, 0, 0)))
        c2w = to_win @ self.c2w[ids]
        c2w[:, :3, :3] *= s  # undo the scale on the rotation part: back to a rotation
        n = len(ids)
        res = multiview.MultiViewResult(
            self.depth[ids] / s, None, None, None, K.float().expand(n, 3, 3), c2w.float(), {}, tuple(range(n)),
            "scale_invariant", "stub@1", Backend("portable", "cpu", "float32"),
        )  # fmt: skip
        object.__setattr__(res, "_image", torch.full((len(ids), 3, H, W), float(ids[0]) / 100))
        return res


def _scene(n):
    """Cameras along a curve inside a sphere of radius 10 (camera 0 = world), and their depth of the sphere."""
    c2w = torch.eye(4, dtype=torch.float64).repeat(n, 1, 1)
    for i in range(n):
        c2w[i, :3, :3] = _rotation((0.2, 1, 0.1), 0.05 * i)
        c2w[i, :3, 3] = torch.tensor([0.1 * i, 0.02 * i**1.5 / 3, math.sin(i / 5)], dtype=torch.float64)
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    rays = torch.stack([(xs - K[0, 2]) / K[0, 0], (ys - K[1, 2]) / K[1, 1], torch.ones_like(xs)], -1)
    depth = []
    for m in c2w:
        d, o = rays @ m[:3, :3].T, m[:3, 3]
        a, b, c = (d * d).sum(-1), (d * o).sum(-1), o @ o - 100
        depth.append((-b + (b * b - a * c).sqrt()) / a)  # inside the sphere: the far root
    return c2w, torch.stack(depth).float()


def test_video_scene_chains_windows():
    c2w, depth = _scene(30)
    model = _Model(c2w, depth)
    res = multiview.video_scene(model, list(range(30)), step=None, window=10, overlap=3)  # ty: ignore[invalid-argument-type]
    assert [c[0] for c in model.calls] == [0, 7, 14, 20]  # the last window ends at the last frame
    assert res.views == tuple(range(30))
    assert torch.allclose(res.cam_to_world.double(), c2w, atol=1e-4)
    assert torch.allclose(res.depth, depth, rtol=1e-4)
    assert res.world_points is None
    assert res.kind == "scale_invariant"
    assert float(res.__dict__["_image"][8, 0, 0, 0]) == pytest.approx(0.0)  # view 8: kept from the first window
    assert float(res.__dict__["_image"][12, 0, 0, 0]) == pytest.approx(0.07)


def test_video_releases_the_previous_window_before_predicting_the_next():
    class WatchingModel(_Model):
        previous = None

        def __call__(self, frames):
            assert self.previous is None or self.previous() is None
            result = super().__call__(frames)
            self.previous = weakref.ref(result)
            return result

    c2w, depth = _scene(9)
    model = WatchingModel(c2w, depth)
    result = multiview.video_scene(model, list(range(9)), step=None, window=4, overlap=2)  # ty: ignore[invalid-argument-type]
    assert result.views == tuple(range(9))
    assert len(model.calls) == 4


@pytest.mark.parametrize(("width", "overlap"), [(2, 1), (4, 1), (4, 2), (4, 3), (8, 7)])
@pytest.mark.parametrize("extra", range(1, 17))
def test_overlapping_image_features_keep_the_original_encoder_batch(width: int, overlap: int, extra: int):
    total = width + extra
    inputs = torch.arange(total)
    encoded = []

    def load(start: int) -> torch.Tensor:
        return inputs[start : start + width]

    def encode(x: torch.Tensor) -> torch.Tensor:
        assert len(x) == width
        encoded.append(x.tolist())
        return x.square()

    cache = _video._WindowTokens(total, width, load, encode)
    for start in _video._starts(total, width, overlap):
        got = cache.window(start, load(start))
        assert torch.equal(got, load(start).square())
        assert len(cache.blocks) <= 2
    assert len(encoded) == math.ceil(total / width)


def test_lingbot_video_uses_its_causal_forward():
    from fastforks.multiview.models.lingbot_map.model import Portable  # noqa: PLC0415

    c2w, depth = _scene(7)
    model = _Model(c2w, depth)
    model._runner = object.__new__(Portable)  # exercise real runner dispatch without the checkpoint
    res = multiview.video_scene(model, list(range(7)), step=None, window=4, overlap=2)  # ty: ignore[invalid-argument-type]
    assert [ids[0] for ids in model.calls] == [0, 2, 3]
    torch.testing.assert_close(res.depth, depth)


def test_a_model_with_a_memory_of_its_own_gets_the_whole_video():
    c2w, depth = _scene(30)
    for most, starts in ((None, [0, 6]), (1024, [0]), (28, [0, 2])):
        model = _Model(c2w, depth)
        model._runner.max_views = most
        multiview.video_scene(model, list(range(30)), step=None)  # ty: ignore[invalid-argument-type]
        assert [ids[0] for ids in model.calls] == starts


def test_out_of_memory_names_the_window():
    class Full(_Model):
        def __call__(self, frames):
            msg = f"CUDA out of memory at {len(frames)}"
            raise torch.OutOfMemoryError(msg)

    model = Full(*_scene(30))
    model._runner.max_views = 1024
    with pytest.raises(torch.OutOfMemoryError, match=r"30 keyframes per call .* window=24"):
        multiview.video_scene(model, list(range(30)), step=None)  # ty: ignore[invalid-argument-type]
    with pytest.raises(torch.OutOfMemoryError, match=r"a smaller window="):
        multiview.video_scene(model, list(range(30)), step=None, window=20)  # ty: ignore[invalid-argument-type]


def test_video_scene_errors(tmp_path):
    c2w, depth = _scene(8)
    calibrated = _Model(c2w, depth, cam_to_world="required")
    with pytest.raises(InputError, match="needs cameras"):
        multiview.video_scene(calibrated, list(range(8)), step=None)  # ty: ignore[invalid-argument-type]
    for kw in ({"window": 4, "overlap": 4}, {"overlap": 0}, {"window": 1}):
        with pytest.raises(InputError, match=r"window|overlap"):
            multiview.video_scene(_Model(c2w, depth), list(range(8)), step=None, **kw)  # ty: ignore[invalid-argument-type]
    (tmp_path / "clip.mp4").write_bytes(b"")
    with pytest.raises(InputError, match=r"ffmpeg -i clip\.mp4"):
        multiview.keyframes(tmp_path / "clip.mp4")
    with pytest.raises(InputError, match="has no frames"):
        multiview.keyframes(tmp_path)
    with pytest.raises(InputError, match="no frames"):
        multiview.keyframes([])
    with pytest.raises(InputError, match="step"):
        multiview.keyframes(np.zeros((2, H, W, 3), np.uint8), step=0)


def _texture(h, w):
    g = torch.Generator().manual_seed(1)
    t = torch.nn.functional.interpolate(torch.rand(1, 3, h // 4, w // 4, generator=g), (h, w), mode="bicubic")
    return t[0].clamp(0, 1)


def test_keyframes_sharp_and_spaced(tmp_path):
    big = _texture(160, 480)
    frames = []
    for t in range(40):
        f = big[:, 32:128, 2 * t : 2 * t + 128]  # pans 2 px per frame over 128 px: step 0.1 = 12.8 px
        if t % 2:
            f = torch.nn.functional.avg_pool2d(f[None], 5, 1, 2)[0]  # odd frames blurred
        frames.append(f)
    picks = multiview.keyframes(frames, step=0.1)
    assert all(p % 2 == 0 for p in picks)
    assert 5 <= len(picks) <= 7  # 78 px of motion / 12.8
    assert picks == sorted(picks)
    assert len(multiview.keyframes(frames, step=10.0, max_gap=8)) == 5  # 40 frames / 8
    for t, f in enumerate(frames[:6]):
        Image.fromarray((f.permute(1, 2, 0) * 255).round().byte().numpy()).save(tmp_path / f"{t:05d}.png")
    (pick,) = multiview.keyframes(tmp_path, step=10.0)  # a folder: its sorted frames, one segment
    assert pick % 2 == 0


def test_frame_folder_in_natural_order(tmp_path):
    """`ffmpeg ... %d.png` names: frame 10 comes after frame 9, not after frame 1; other files are skipped."""
    for t in range(12):
        Image.new("RGB", (8, 8)).save(tmp_path / f"frame_{t}.png")
    (tmp_path / "notes.txt").write_text("x")
    names = [Path(p).name for p in video_frames(tmp_path)]
    assert names == [f"frame_{t}.png" for t in range(12)]


def test_keyframes_step_is_relative_on_small_frames():
    """Frames below the 128 px thumbnail size: `step` is still a fraction of their own long side."""
    big = _texture(80, 200)
    frames = [big[:, 8:56, t : t + 64] for t in range(40)]  # 64 px wide, 1 px per frame: step 0.1 = 6.4 px
    assert 5 <= len(multiview.keyframes(frames, step=0.1)) <= 7  # 39 px of motion / 6.4


def test_compiled_video_uses_full_runner() -> None:
    model = _Model(*_scene(9))
    model._runner._ff_eager = object()
    model._runner.encoded_video_window = object()
    model._runner.video_window = object()
    result = multiview.video_scene(model, list(range(9)), step=None, window=4, overlap=2)  # ty: ignore[invalid-argument-type]
    assert result.views == tuple(range(9))
    assert model.calls == [list(range(i, i + 4)) for i in (0, 2, 4, 5)]
