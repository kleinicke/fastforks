"""Dense unprojection preserves the full pixel grid, dtype promotion and gradients."""

import numpy as np
import pytest
import torch

from fastforks._core.small_linalg import linalg
from fastforks.multiview import unproject


@pytest.mark.parametrize("size", [(1, 7), (9, 2), (4, 5)])
@pytest.mark.parametrize("skew", [0.0, 0.125])
def test_host_camera_and_world_points(size, skew):
    h, w = size
    depth = np.arange(2 * w * h, dtype=np.float32).reshape(2, w, h).transpose(0, 2, 1)
    k = np.array([[8, skew, 1.5], [0, 4, 2], [0, 0, 1]], dtype=np.float32)
    y, x = np.indices(size, dtype=np.float32)
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1)
    expected = (pixels @ np.linalg.inv(k).T) * depth[..., None]
    actual = unproject(depth, k)
    np.testing.assert_array_equal(actual, expected)
    poses = np.stack([np.eye(4), np.eye(4)])
    poses[0, :3, 3] = [1e6, -2e6, 3]
    poses[1, :2, :2] = [[0, 1], [-1, 0]]
    world = unproject(depth, k, poses)
    assert world.dtype == np.float64
    want = expected.reshape(2, -1, 3) @ poses[:, :3, :3].transpose(0, 2, 1)
    np.testing.assert_array_equal(world, (want + poses[:, None, :3, 3]).reshape(expected.shape))


def _reference(depth, k, poses):
    n, h, w = depth.shape
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1).to(depth).reshape(1, -1, 3)
    rays = pixels @ linalg.inv(k).transpose(1, 2)
    points = rays * depth.reshape(n, -1, 1)
    return (points @ poses[:, :3, :3].transpose(1, 2) + poses[:, None, :3, 3]).reshape(n, h, w, 3)


@pytest.mark.parametrize("autocast", [False, True])
def test_tensor_unprojection_preserves_promotion_and_gradients(autocast):
    depth = torch.linspace(1, 3, 30).reshape(2, 3, 5).requires_grad_()
    k = torch.tensor([[[4.0, 0, 2], [0, 5, 1], [0, 0, 1]], [[3.0, 0.1, 1], [0, 6, 2], [0, 0, 1]]], requires_grad=True)
    poses = torch.eye(4).repeat(2, 1, 1).requires_grad_()
    inputs = depth, k, poses
    with torch.autocast("cpu", torch.bfloat16, enabled=autocast):
        got = unproject(*inputs)
        want = _reference(*inputs)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    actual = torch.autograd.grad(got.square().sum(), inputs)
    expected = torch.autograd.grad(want.square().sum(), inputs)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b)


def test_numpy_distinct_cameras_and_projective_matrix():
    depth = np.arange(60, dtype=np.float64).reshape(2, 6, 5)
    k = np.array([[[5, 0, 3], [0, 7, 2], [0, 0, 1]], [[9, 0, 1], [0, 4, 3], [0, 0, 1]]], dtype=np.float64)
    y, x = np.indices(depth.shape[-2:])
    pixels = np.stack((x, y, np.ones_like(x)), axis=-1).reshape(1, -1, 3)
    for projective in (0.0, 0.02):
        k[1, 2, 0] = projective
        rays = pixels @ np.linalg.inv(k).transpose(0, 2, 1)
        want = rays.reshape(*depth.shape, 3) * depth[..., None]
        np.testing.assert_allclose(unproject(depth, k), want, atol=1e-12, rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize("autocast", [False, True])
def test_cuda_unprojection_distinct_cameras(autocast):
    depth = torch.linspace(1, 3, 60, device="cuda").reshape(2, 5, 6)
    k = torch.tensor([[[4.0, 0, 2], [0, 5, 1], [0, 0, 1]], [[3.0, 0.1, 1], [0, 6, 2], [0, 0, 1]]], device="cuda")
    poses = torch.eye(4, device="cuda").repeat(2, 1, 1)
    poses[:, :3, 3] = 0.2345
    with torch.autocast("cuda", enabled=autocast):
        got = unproject(depth, k, poses)
        want = _reference(depth, k, poses)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
