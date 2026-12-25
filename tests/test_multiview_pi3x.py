"""Public Pi3X geometric priors, exercised without downloading the large checkpoint."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from fastforks import multiview
from fastforks._core.errors import InputError
from fastforks.multiview._runner import resize_views
from fastforks.multiview.models.pi3x import model as port
from fastforks.multiview.models.pi3x.net.layers.conv_head import ConvHead


class _DepthEcho(torch.nn.Module):
    def __init__(self, **_options):
        super().__init__()
        self.rope = SimpleNamespace()
        self.camera_head = torch.nn.Identity()
        self.register_buffer("anchor", torch.zeros(1))

    def forward(self, _images, **priors):
        self.priors = priors
        depth = priors["depths"][..., None]
        points = depth.expand(*depth.shape[:-1], 3)
        return {"points": points, "local_points": points, "conf": depth, "camera_poses": priors["poses"]}


def test_public_depth_priors_follow_the_reference_order(tmp_path, monkeypatch):
    monkeypatch.setattr(port, "Pi3X", _DepthEcho)
    weights = tmp_path / "weights.safetensors"
    save_file({"anchor": torch.zeros(1)}, weights)
    model = multiview.load("pi3x", device="cpu", pixel_limit=28 * 42, weights=weights)
    images = torch.zeros(3, 3, 28, 42)
    depths = torch.arange(3.0)[:, None, None].expand(3, 28, 42)
    k = torch.tensor([[42.0, 0, 20.5], [0, 42, 13.5], [0, 0, 1]]).repeat(3, 1, 1)
    k[:, 0, 0] += torch.arange(3)
    poses = torch.eye(4, dtype=torch.float64).repeat(3, 1, 1)
    poses[:, 0, 3] = 100_000_000.0 + torch.arange(3, dtype=torch.float64) * 0.125
    result = model(images, depths=depths, intrinsics=k, cam_to_world=poses, reference=2)
    order = [2, 0, 1]
    priors = model._runner.net.priors
    torch.testing.assert_close(priors["depths"][0], depths[order])
    torch.testing.assert_close(priors["mask_add_depth"][0], torch.tensor([True, False, True]))
    torch.testing.assert_close(priors["intrinsics"][0, :, 0, 0], k[order, 0, 0])
    torch.testing.assert_close(priors["poses"][0, :, 0, 3], torch.tensor([0.0, -0.25, -0.125]))
    torch.testing.assert_close(result.depth, depths)
    assert result.views == (0, 1, 2)
    for invalid in (depths[:, :-1], -torch.ones_like(depths), torch.full_like(depths, float("nan"))):
        with pytest.raises(InputError, match="depths"):
            model(images, depths=invalid)


def test_photos_stay_uint8_until_each_view_is_resized(tmp_path, monkeypatch):
    monkeypatch.setattr(port, "Pi3X", _DepthEcho)
    weights = tmp_path / "weights.safetensors"
    save_file({"anchor": torch.zeros(1)}, weights)
    model = multiview.load("pi3x", device="cpu", pixel_limit=28 * 42, weights=weights)
    photos = np.random.default_rng(0).integers(0, 256, (3, 50, 70, 3), dtype=np.uint8)
    want = model._images(photos / np.float32(255))
    for given in (photos, list(photos)):
        x = model._images(given)
        assert x.dtype == torch.uint8
        for size in ((28, 42), (50, 70)):
            torch.testing.assert_close(resize_views(x, size), resize_views(want, size), rtol=0, atol=1e-6)


def test_recover_intrinsics_in_input_pixel_coordinates():
    from fastforks.multiview.models.pi3x.model import _camera_intrinsics  # noqa: PLC0415

    h, w = 42, 70
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    depth = 1 + x.float() / w + y.float() / h
    local = torch.stack(((x - (w - 1) / 2) * depth / 49, (y - (h - 1) / 2) * depth / 37, depth), dim=-1)[None]
    expected = torch.tensor([[[98.0, 0, 69.5], [0, 111.0, 62.5], [0, 0, 1.0]]])
    torch.testing.assert_close(_camera_intrinsics(local, h * 3, w * 2), expected)


def test_pose_projection_allows_one_patch_per_camera():
    from fastforks.multiview.models.pi3x.net.layers.prope import _apply_tiled_projmat  # noqa: PLC0415

    values = torch.arange(64, dtype=torch.float32).reshape(1, 2, 4, 8)
    transforms = torch.eye(4).expand(1, 4, 4, 4)
    torch.testing.assert_close(_apply_tiled_projmat(values, transforms), values)


@pytest.mark.gpu
@torch.inference_mode()
def test_grid_rotation_uses_both_coordinates() -> None:
    layer = port.RotaryPositionEmbedding2D(frequency=100)
    layer.grid_limit = 6
    tokens = torch.randn(2, 9, 3, 64, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    positions = torch.randint(0, 6, (2, 9, 2), device="cuda")
    original = tokens.clone()
    expected = layer(tokens, positions)
    actual = port._grid_rotation(layer, tokens, positions)
    assert torch.equal(actual, expected)
    assert torch.equal(tokens, original)


@pytest.mark.gpu
@torch.inference_mode()
def test_kernels_dense_head_matches_upstream() -> None:
    """The fp16 convolutions, with the two UV channels padded to eight, are as close to float32 as PyTorch's in fp16."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    head = ConvHead(
        num_features=4, dim_in=64, dim_out=[2, 1], dim_proj=64, dim_upsample=[32, 32, 32],
        dim_times_res_block_hidden=2, num_res_blocks=2, projects=torch.nn.Identity(),
    ).cuda()  # fmt: skip
    tokens = torch.randn(2, 3 * 5, 64, device="cuda")
    expected = head.eval()(tokens, patch_h=3, patch_w=5)
    with torch.autocast("cuda", dtype=torch.float16):
        rounded = head(tokens, patch_h=3, patch_w=5)
    actual = port._DenseHead(head)(tokens.half(), 3, 5)  # last: it converts the weights
    assert [tuple(t.shape) for t in actual] == [(2, 2, 42, 70), (2, 1, 42, 70)]
    for got, half, want in zip(actual, rounded, expected, strict=True):
        assert (got - want).norm() < 2 * (half - want).norm() < 0.02 * want.norm()
