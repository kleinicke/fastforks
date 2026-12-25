"""Pi3 decoder block streaming."""

from types import SimpleNamespace

import pytest
import torch

from fastforks import multiview
from fastforks._core.errors import OptionsError
from fastforks.multiview.models.pi3.model import Params, _net
from fastforks.shared.pi3.resize import network_size


@pytest.mark.parametrize(("device", "dtype"), [("cpu", "float16"), ("cuda", "float32")])
def test_stream_requires_cuda_fp16_before_build(device: str, dtype: str) -> None:
    ctx = SimpleNamespace(device=torch.device(device), dtype=dtype, params=Params(255000, stream=True))
    with pytest.raises(OptionsError, match="requires CUDA and float16"):
        _net(ctx)  # ty: ignore[invalid-argument-type] - no checkpoint access should occur


@pytest.mark.parametrize(("h", "w"), [(1, 9600), (9600, 1), (64, 64), (10, 4)])
@pytest.mark.parametrize("budget", [196, 784, 255000])
def test_patch_aligned_resolution_respects_the_pixel_budget(h: int, w: int, budget: int) -> None:
    hn, wn = network_size(h, w, budget)
    assert min(hn, wn) >= 14
    assert hn % 14 == wn % 14 == 0
    assert hn * wn <= budget


def test_exported_camera_rotation_preserves_half_turns_and_nearest_rotation(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.multiview import _pi3  # noqa: PLC0415
    from fastforks.shared.pi3.net.camera_head import CameraHead  # noqa: PLC0415

    rotations = torch.diag_embed(torch.tensor([[1.0, -1, -1], [-1.0, 1, -1], [-1.0, -1, 1], [1.0, 1, 1]]))
    random = torch.randn(256, 3, 3, generator=torch.Generator().manual_seed(134))
    matrices = torch.cat((rotations, random)).flatten(1)
    head = CameraHead(dim=8)
    expected = head.svd_orthogonalize(matrices)
    assert torch.equal(_pi3.camera_rotation(head, matrices), expected)
    monkeypatch.setattr(_pi3, "in_onnx_export", lambda: True)
    actual = _pi3.camera_rotation(head, matrices)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=0)
    torch.testing.assert_close(actual[:4], rotations, atol=1e-6, rtol=0)


def test_exported_camera_rotation_tied_optima() -> None:
    from fastforks.multiview._pi3 import _rotation_without_svd  # noqa: PLC0415

    # Reflections and zero matrices can have multiple equally good projections.
    matrices = torch.diag_embed(torch.tensor([[-1.0, 1, 1], [0.0, 0, 0], [1.0, 0, 0]]))
    actual = _rotation_without_svd(matrices)
    torch.testing.assert_close(actual @ actual.mT, torch.eye(3).expand_as(actual))
    torch.testing.assert_close(torch.linalg.det(actual), torch.ones(3))
    torch.testing.assert_close((matrices * actual).sum((1, 2)), torch.tensor([1.0, 0, 1]))


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.slow
def test_portable_fp16_decoder_compiles() -> None:
    """Trace the decoder loop under autocast, including the branches that collect the last two layers."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    model = multiview.load("pi3", mode="portable", device="cuda", pixel_limit=112 * 168)
    (images,) = model.example_inputs(112, 168, batch=2)
    want = model(images)
    model.compile(backend="eager")
    got = model(images)
    torch.testing.assert_close(got.depth, want.depth)
    torch.testing.assert_close(got.cam_to_world, want.cam_to_world)


def test_scene_files_of_the_maps(tmp_path) -> None:
    """Pi3 predicts points and poses: the focal lengths fitted to them put every point on its pixel."""
    from fastforks.multiview import _pi3  # noqa: PLC0415

    (hn, wn), (h, w), f = (28, 42), (56, 84), 50.0
    y, x = torch.meshgrid(torch.arange(hn), torch.arange(wn), indexing="ij")
    z = (2 + x / wn + y / hn).expand(2, hn, wn)
    local = torch.stack(((x - (wn - 1) / 2) * z / f, (y - (hn - 1) / 2) * z / f, z), -1)
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, 0, 3] = 0.5
    pred = {
        "local_points": local[None], "points": (local + poses[:, None, None, :3, 3])[None],
        "conf": torch.zeros(1, 2, hn, wn, 1), "camera_poses": poses[None],
    }  # fmt: skip
    maps = _pi3.outputs(pred, hn, wn, h, w)
    torch.testing.assert_close(maps["intrinsics"][:, 0, 0], torch.full((2,), 2 * f))
    result = multiview.MultiViewResult(
        **maps, mask=None, extras={}, views=(0, 1), kind="scale_invariant", model="pi3", backend="portable"
    )
    seen = (result.world_points - poses[:, None, None, :3, 3]) @ maps["intrinsics"].mT[:, None]
    pixels = torch.stack(torch.meshgrid(torch.arange(w), torch.arange(h), indexing="xy"), -1).float()
    inner = (seen[..., :2] / seen[..., 2:] - pixels)[:, 2:-2, 2:-2]  # the resize repeats the border
    assert inner.abs().max() < 1
    result.save_scene(tmp_path, "colmap", image_names=["0.png", "1.png"])
    assert (tmp_path / "sparse/0/cameras.txt").is_file()
