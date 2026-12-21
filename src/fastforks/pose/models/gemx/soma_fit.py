"""A person's SOMA rest shape in NumPy: the identity PCA, the skeleton fitted to it and the repose to the bind pose.

Adapted from `py-soma-x` 0.3.3 (`NVlabs/SOMA-X`, Apache-2.0, NVIDIA CORPORATION & AFFILIATES): `body/soma.py`,
`geometry/skeleton_transfer.py`, `interpolate.py`, `align_vectors_warp.py`, `batched_skinning.py` and `lbs.py`.
Changed: NumPy; the joint regressors are one dense matrix; each best-fit rotation is the polar factor from an SVD of
the regularised covariance (upstream iterates to the same factor in Warp).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .soma_rig import CM, inverse, to_local

if TYPE_CHECKING:
    import torch

    from .soma_rig import Rig

_INFLUENCES = 8  # fixed: bones per vertex (upstream's Warp skinning)
_ROOT = 1  # fixed: the joint that carries the translation (joint 0 is a virtual root)
_NEAR = 0.01  # fixed: vertices with more than this weight orient a joint
_TINY = 1e-12  # fixed: upstream's floor for weights and lengths
_PLANE = 1e-9  # fixed: shorter normals do not count
_STEEP = 0.6  # fixed: a half turn's axis starts from y when the vector is this close to x, else from x


class Identity(NamedTuple):
    """One person per row: the rest mesh `[B, V, 3]` and the 110 joints' bind transforms `[B, 110, 4, 4]` (metres)."""

    rest: np.ndarray | torch.Tensor
    bind: np.ndarray


def top_weights(weights: np.ndarray) -> np.ndarray:
    """Skinning weights `[V, J]` with each vertex's 8 largest bones only, renormalised."""
    w = np.where(weights > _TINY, weights, 0).astype(np.float32)
    drop = np.argsort(-w, axis=1, kind="stable")[:, _INFLUENCES:]
    np.put_along_axis(w, drop, 0, 1)
    return w / np.maximum(w.sum(1, keepdims=True), 1e-12)


def skin(weights: np.ndarray, bones: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Linear blend skinning: weights `[V, J]`, bone transforms `[B, J, 4, 4]`, points `[B, V, 3]`."""
    blended = (weights @ bones[:, :, :3].reshape(len(bones), -1, 12)).reshape(len(bones), -1, 3, 4)
    return (blended[..., :3] @ points[..., None])[..., 0] + blended[..., 3]


def rigid(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Transforms `[..., 4, 4]` from rotations `[..., 3, 3]` and translations `[..., 3]`."""
    shape = np.broadcast_shapes(rotation.shape[:-2], translation.shape[:-1])
    out = np.zeros((*shape, 4, 4), np.float32)
    out[..., :3, :3] = rotation
    out[..., :3, 3] = translation
    out[..., 3, 3] = 1
    return out


def forward_kinematics(local: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Local transforms `[B, J, 4, 4]` -> world transforms; every parent comes before its children."""
    world = local.copy()
    for j, p in enumerate(parents):
        if p != j:
            world[:, j] = world[:, p] @ local[:, j]
    return world


def best_rotation(target: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Rotations `[B, 3, 3]` taking vectors `origin` `[B, N, 3]` closest to `target` `[B, N, 3]`.

    The first two pairs also match the normals of the planes they span, and a nearly flat covariance is pulled towards
    the identity.
    """
    h = np.swapaxes(target, 1, 2) @ origin
    if target.shape[1] > 1:
        normals = [np.cross(v[:, 0], v[:, 1]) for v in (target, origin)]
        lengths = [np.linalg.norm(n, axis=1) for n in normals]
        a, b = (
            n * (np.linalg.norm(v[:, 0], axis=1) / (length + 1e-8))[:, None]
            for n, v, length in zip(normals, (target, origin), lengths, strict=True)
        )
        h = h + ((lengths[0] > _PLANE) & (lengths[1] > _PLANE))[:, None, None] * a[:, :, None] * b[:, None, :]
    size = np.maximum(np.abs(h).sum(2).max(1), 1e-8)
    flat = np.clip((1e-6 - np.abs(np.linalg.det(h)) / size**3) / 1e-6, 0, 1)
    h = h + (0.05 * flat * size)[:, None, None] * np.eye(3)
    u, _, vt = np.linalg.svd(h)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    return u @ vt


def between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The shortest rotations `[B, 3, 3]` taking the directions of `source` `[B, 3]` to those of `target`."""
    a, b = (v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8) for v in (source, target))
    dot = np.clip((a * b).sum(1), -1, 1)
    axis = np.cross(a, b)
    k = np.zeros((len(a), 3, 3), a.dtype)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k -= np.swapaxes(k, 1, 2)
    opposite = dot < -1 + 1e-6
    out = np.eye(3) + k + k @ k / np.where(opposite, 1, 1 + dot)[:, None, None]
    if opposite.any():
        other = np.where(np.abs(a[:, :1]) > _STEEP, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
        u = np.cross(a, other)
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        half_turn = 2 * u[:, :, None] * u[:, None, :] - np.eye(3)
        out = np.where(opposite[:, None, None], half_turn, out)
    return out


def _rbf(points: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Weights `[N]` of a linear radial basis interpolation with an affine term, from `points` `[N, 3]` at `query`."""
    n = len(points)
    system = np.zeros((n + 4, n + 4))
    squared = (points**2).sum(1)
    system[:n, :n] = np.sqrt(np.maximum(squared[:, None] + squared[None] - 2 * points @ points.T, 0))
    np.fill_diagonal(system[:n, :n], 1e-8)
    system[:n, n] = system[n, :n] = 1
    system[:n, n + 1 :] = points
    system[n + 1 :, :n] = points.T
    rhs = np.concatenate((np.linalg.norm(points - query, axis=1), (1,), query))
    return np.linalg.solve(system, rhs)[:n]


class Fitter:
    """A rig's precomputed parts of `prepare`."""

    def __init__(self, rig: Rig, regressor: np.ndarray | None = None) -> None:
        """Solve the radial basis systems of the joint positions once; `regressor`: an earlier `self.regressor`."""
        self.rig = rig
        parents = rig.public_parents
        joints = len(parents)
        self.children = [[c for c in range(1, joints) if parents[c] == j] for j in range(joints)]
        self.bind = rig.bind_world[rig.public].astype(np.float64)
        self.shape = rig.shape.astype(np.float64)
        weights = rig.public_weights
        self.near = [np.flatnonzero(weights[:, j] > _NEAR) for j in range(joints)]
        self.regressor = self._regressor(weights, parents) if regressor is None else regressor
        self.weights = top_weights(rig.weights)
        self.public_weights = top_weights(weights)

    def _regressor(self, weights: np.ndarray, parents: np.ndarray) -> np.ndarray:
        """The float32 `[J, V]` matrix taking a mesh to the joint positions (the virtual root's row stays 0)."""
        mask = self._support(weights, parents)
        out = np.zeros((len(parents), len(self.shape)), np.float32)
        for j in range(1, len(parents)):
            used = np.flatnonzero(mask[:, j])
            out[j, used] = _rbf(self.shape[used], self.bind[j, :3, 3])
        return out

    def _support(self, weights: np.ndarray, parents: np.ndarray) -> np.ndarray:
        """The vertices `[V, J]` each joint's position is interpolated from: those it shares with its parent."""
        mask = (weights > 0) & (weights[:, parents] > 0)
        empty = np.flatnonzero(mask.sum(0) == 0)
        mask[:, empty] = weights[:, empty] > 0
        ancestor = parents
        while len(empty) > 1:
            mask[:, empty] |= weights[:, ancestor][:, empty] > 0
            empty = np.flatnonzero(mask.sum(0) == 0)
            if np.array_equal(parents[ancestor], ancestor):
                break
            ancestor = parents[ancestor]
        if np.array_equal(empty, (0, _ROOT)):
            mask[:, _ROOT] = mask[:, self.children[_ROOT]].any(1)
        mask[self.rig.excluded] = False
        return mask

    def skeleton(self, mesh: np.ndarray) -> np.ndarray:
        """The public joints' world transforms `[B, 78, 4, 4]` that fit meshes `[B, V, 3]`."""
        batch, joints = len(mesh), len(self.children)
        position = self.regressor @ mesh
        rotation = np.repeat(self.bind[None, :, :3, :3], batch, 0)
        bind = self.bind[:, :3, 3]
        for j in range(1, joints):
            children = self.children[j]
            if not children:
                continue
            near = self.near[j]
            first = best_rotation(
                (mesh[:, near] - position[:, None, j]).astype(np.float64),
                np.broadcast_to(self.shape[near] - bind[j], (batch, len(near), 3)),
            )
            target = (position[:, children] - position[:, None, j]).astype(np.float64)
            origin = (bind[children] - bind[j]) @ np.swapaxes(first, 1, 2)
            second = between(origin[:, 0], target[:, 0]) if len(children) == 1 else best_rotation(target, origin)
            rotation[:, j] = second @ first @ self.bind[j, :3, :3]
        for j in range(1, joints):
            if not self.children[j]:
                rotation[:, j] = rotation[:, self.rig.public_parents[j]]
        return rigid(rotation, position)

    def expand(self, public: np.ndarray) -> np.ndarray:
        """All 110 joints' bind transforms from the public ones: twist joints keep the template's rotations."""
        rig = self.rig
        out = np.repeat(rig.bind_world[None], len(public), 0)
        out[:, rig.public] = public
        out[:, :, :3, 3] = rig.positions @ out[:, :, :3, 3]
        return out

    def settle(self, skeleton: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The fitted public skeleton `[B, 78, 4, 4]` -> it and the repose's world transforms (template rotations)."""
        rig = self.rig
        parents = rig.public_parents
        public = self.expand(skeleton)[:, rig.public]
        # repose: the fitted skeleton takes the template's local rotations, centred over x and z, feet on the ground
        local = to_local(public, parents)
        local[:, :, :3, :3] = rig.bind_local[rig.public, :3, :3]
        local[:, _ROOT, [0, 2], 3] = 0
        world = forward_kinematics(local, parents)
        world[:, :, 1, 3] -= world[:, :, 1, 3].min(1, keepdims=True)
        return public, world

    def __call__(self, identity: np.ndarray) -> Identity:
        """Identity coefficients `[B, 128]` -> the rest shape and skeleton in the bind pose."""
        rig = self.rig
        shape = (rig.mean + (np.asarray(identity, np.float32) @ rig.basis).reshape(len(identity), -1, 3)) * CM
        public, world = self.settle(self.skeleton(shape))
        rest = skin(self.public_weights, world @ inverse(public), shape)
        world[:, 0] = np.eye(4)
        return Identity(rest.astype(np.float32), self.expand(world).astype(np.float32))
