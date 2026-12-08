"""Weight-free checks of the in-library SOMA body model's arithmetic (NumPy and MLX)."""

from __future__ import annotations

import numpy as np
import pytest

from fastforks.pose.models.gemx import soma_fit, soma_rig

TEMPLATE = """#usda 1.0
def SkelRoot "Asset"
{
    def Skeleton "Root"
    {
        uniform matrix4d[] bindTransforms = [( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) ), ( (0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 1, 0), (2, 3, 4, 1) )] (
        )
        uniform token[] joints = ["Root", "Root/Hips"]
        uniform matrix4d[] restTransforms = [( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1) ), ( (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 5, 0, 1) )]
    }
    def Mesh "c_skin_mid"
    {
        point3f[] points = [(0, 0, 0), (1, 2, 3)]
        int[] primvars:skel:jointIndices = [0, 1, 1, 0] (
            elementSize = 2
        )
        float[] primvars:skel:jointWeights = [1, 0, 0.25, 0.75] (
            elementSize = 2
        )
        uniform token[] skel:joints = ["Root/Hips", "Root"]
    }
}
"""  # noqa: E501 - USD writes each array on one line


def _rotations(rng: np.random.Generator, count: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((count, 3, 3)))
    q[:, :, 0] *= np.linalg.det(q)[:, None]
    return q.astype(np.float32)


def test_template_rig_reader():
    got = soma_rig.read_template(TEMPLATE)
    assert got.names == ["Root", "Hips"]
    np.testing.assert_array_equal(got.parents, [0, 0])
    # USD's row vectors become column vectors
    np.testing.assert_array_equal(got.bind_world[1][:, 3], [2, 3, 4, 1])
    np.testing.assert_array_equal(got.bind_world[1][:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_array_equal(got.rest_local[1][:3, 3], [0, 5, 0])
    # the mesh lists its joints in another order than the skeleton
    np.testing.assert_array_equal(got.weights, [[0, 1], [0.25, 0.75]])


def test_local_transforms_compose_back():
    rng = np.random.default_rng(0)
    parents = np.array([0, 0, 1, 1, 3])
    world = soma_fit.rigid(_rotations(rng, 5), rng.standard_normal((5, 3)).astype(np.float32))[None]
    local = soma_rig.to_local(world, parents)
    np.testing.assert_allclose(soma_fit.forward_kinematics(local, parents), world, atol=1e-5)
    np.testing.assert_allclose(world @ soma_rig.inverse(world), np.broadcast_to(np.eye(4), world.shape), atol=1e-5)


def test_quaternions_follow_composition_and_keep_w_positive():
    rng = np.random.default_rng(1)
    r = _rotations(rng, 200)
    x, y, z, w = soma_rig.quaternion(r).T
    assert w.min() >= 0
    column = np.stack((1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)), 1)
    np.testing.assert_allclose(column, r[:, :, 0], atol=1e-5)


@pytest.mark.parametrize("count", [2, 40])
def test_best_rotation_recovers_a_rotation(count):
    rng = np.random.default_rng(2)
    r = _rotations(rng, 3)
    origin = rng.standard_normal((3, count, 3))
    got = soma_fit.best_rotation(origin @ np.swapaxes(r, 1, 2), origin)
    np.testing.assert_allclose(got, r, atol=1e-5)


def test_shortest_rotation_between_directions():
    source = np.array([[1.0, 2, 3], [0, 1, 0], [1, 0, 0], [0, 0, 2]])
    target = np.array([[-3.0, 1, 0], [0, -4, 0], [-1, 0, 0], [0, 0, 5]])
    r = soma_fit.between(source, target)
    unit = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in (source, target)]
    np.testing.assert_allclose((r @ unit[0][..., None])[..., 0], unit[1], atol=1e-6)
    np.testing.assert_allclose(r @ np.swapaxes(r, 1, 2), np.broadcast_to(np.eye(3), r.shape), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-6)


def test_skinning_keeps_the_eight_largest_weights():
    rng = np.random.default_rng(3)
    weights = soma_fit.top_weights(rng.random((7, 12)).astype(np.float32))
    assert ((weights > 0).sum(1) == 8).all()
    np.testing.assert_allclose(weights.sum(1), 1, rtol=1e-6)
    bones = soma_fit.rigid(_rotations(rng, 12), rng.standard_normal((12, 3)).astype(np.float32))[None]
    points = rng.standard_normal((1, 7, 3)).astype(np.float32)
    want = np.einsum("vj,jrc,vc->vr", weights, bones[0, :, :3, :3], points[0]) + weights @ bones[0, :, :3, 3]
    np.testing.assert_allclose(soma_fit.skin(weights, bones, points)[0], want, atol=1e-5)


def _checkpoint():
    """A small `correctives_model.pt`, rotations for it and the offsets its dense layers give."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    joints, vertices, hidden = 4, 9, 3
    first, second = torch.rand(joints, joints) < 0.5, torch.rand(joints, vertices) < 0.4
    checkpoint = {
        "C_max": hidden,
        "use_tanh": False,
        "bindpose": torch.from_numpy(_rotations(np.random.default_rng(4), joints)),
        "W1": torch.randn(joints * 6, joints * hidden).to_sparse(),
        "W2": torch.randn(joints * hidden, vertices * 3).to_sparse(),
        "M1_mask": first.float().to_sparse(),
        "M2_mask": (second * torch.rand(joints, vertices)).to_sparse(),
    }
    rotations = torch.from_numpy(_rotations(np.random.default_rng(5), 2 * joints)).reshape(2, joints, 3, 3)
    x = checkpoint["bindpose"].transpose(1, 2) @ rotations - torch.eye(3)
    w1 = checkpoint["W1"].to_dense() * first.repeat_interleave(6, 0).repeat_interleave(hidden, 1)
    mask = checkpoint["M2_mask"].to_dense().repeat_interleave(hidden, 0).repeat_interleave(3, 1)
    z = torch.relu(x[..., :2].reshape(2, -1) @ w1)
    want = (z @ (checkpoint["W2"].to_dense() * mask)).reshape(2, vertices, 3) * 0.01
    return checkpoint, rotations, want.numpy()


def test_torch_correctives_equal_the_dense_layers():
    checkpoint, rotations, want = _checkpoint()
    torch = pytest.importorskip("torch")
    from fastforks.pose.models.gemx import soma, soma_correctives  # noqa: PLC0415 - needs torch

    p = {k: torch.from_numpy(v) for k, v in soma_correctives.arrays(checkpoint).items()}
    np.testing.assert_allclose(soma.correctives(p, rotations, want.shape[1]).numpy(), want, atol=1e-6)


@pytest.mark.mlx
def test_mlx_correctives_equal_the_dense_layers():
    mx = pytest.importorskip("mlx.core")
    from fastforks.pose.models.gemx import mlx_soma  # noqa: PLC0415 - needs MLX

    checkpoint, rotations, want = _checkpoint()
    got = mlx_soma.correctives(mlx_soma.correctives_arrays(checkpoint), mx.array(rotations.numpy()), want.shape[1])
    np.testing.assert_allclose(np.array(got), want, atol=1e-6)
