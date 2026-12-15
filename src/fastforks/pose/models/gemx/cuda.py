"""GEM-X Body Pose on a CUDA device: the person crop and the SOMA identity fit as torch code.

The same arithmetic as `host.crop` (integer, bit-exact) and `soma_fit.Fitter` (every joint's best-fit rotation is
independent of the others, so all joints are solved in one batch instead of a Python loop of small SVDs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from fastforks._core.small_linalg import host_linalg
from fastforks.kernels import soma_fit

from . import host
from .soma_fit import _PLANE, _STEEP, Fitter, Identity, rigid
from .soma_rig import CM, inverse

if TYPE_CHECKING:
    from .soma_rig import Rig

_TAB = host._TAB  # noqa: SLF001 - the same fixed-point grid as the NumPy crop
FAST_FIT = False  # kernels mode: the joint rotations on `soma_fit` (unpublished binary: off until it is published)


def shared_matmul(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """`w @ x` for one matrix `w` `[V, K]` and a batch `x` `[B, K, C]`, as one GEMM over `[K, B * C]`.

    The broadcast batched product runs a GEMM per item, each re-reading `w`.
    """
    b, k, c = x.shape
    return (w @ x.transpose(0, 1).reshape(k, b * c)).view(-1, b, c).transpose(0, 1).contiguous()


def affine(maps: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Affine maps `[B, V, 3, 4]` applied to points `[B, V, 3]`, elementwise (a `[3, 3] @ [3, 1]` bmm is slow)."""
    return (maps[..., :3] * points[..., None, :]).sum(-1) + maps[..., 3]


def prepare(image: torch.Tensor, squares: np.ndarray, device: torch.device) -> torch.Tensor:
    """Normalised crops `[B, 3, SIZE, SIZE]` float32 on `device` of a uint8 RGB image `[H, W, 3]` (any device)."""
    height, width = image.shape[:2]
    image = image.to(device)
    axes = [host._axes(b) for b in squares]  # noqa: SLF001
    x = torch.from_numpy(np.stack([a[0] for a in axes])).to(device)  # [B, SIZE] in 1/32 pixel
    y = torch.from_numpy(np.stack([a[1] for a in axes])).to(device)
    x0, fx = x // _TAB, x % _TAB
    y0, fy = y // _TAB, y % _TAB
    out = torch.zeros(len(squares), host.SIZE, host.SIZE, 3, dtype=torch.int64, device=device)
    for dy, ty in ((0, _TAB - fy), (1, fy)):
        yy = y0 + dy
        wy = ty * ((yy >= 0) & (yy < height))
        rows = yy.clamp(0, height - 1)
        for dx, tx in ((0, _TAB - fx), (1, fx)):
            xx = x0 + dx
            wx = tx * ((xx >= 0) & (xx < width))
            tap = image[rows[:, :, None], xx.clamp(0, width - 1)[:, None, :]].long()
            out += tap * (wy[:, :, None] * wx[:, None, :])[..., None]
    crops = ((out + _TAB * _TAB // 2) // (_TAB * _TAB)).to(torch.uint8).float()
    mean, std = (torch.from_numpy(v).to(device) for v in (host.MEAN, host.STD))
    return ((crops / 255 - mean) / std).permute(0, 3, 1, 2).contiguous()


def _best_rotation(target: torch.Tensor, origin: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """`soma_fit.best_rotation` for `[M, N, 3]` float64 pairs, of which a row's first `count` `[M]` are real."""
    # a batched [3, N] @ [N, 3] float64 GEMM runs one block per row (N is thousands): a parallel reduction is faster
    h = (target[:, :, :, None] * origin[:, :, None, :]).sum(1)
    if target.shape[1] > 1:
        normals = [torch.linalg.cross(v[:, 0], v[:, 1]) for v in (target, origin)]
        lengths = [n.norm(dim=1) for n in normals]
        a, b = (
            n * (v[:, 0].norm(dim=1) / (length + 1e-8))[:, None]
            for n, v, length in zip(normals, (target, origin), lengths, strict=True)
        )
        both = (lengths[0] > _PLANE) & (lengths[1] > _PLANE) & (count > 1)
        h = h + both[:, None, None] * a[:, :, None] * b[:, None, :]
    device = h.device
    if host_linalg(device):  # Jetson: its cuSOLVER does not load torch's CUDA linalg; [M, 3, 3] is small on the host
        h = h.cpu()
    size = h.abs().sum(2).amax(1).clamp_min(1e-8)
    flat = ((1e-6 - torch.linalg.det(h).abs() / size**3) / 1e-6).clamp(0, 1)
    h = h + (0.05 * flat * size)[:, None, None] * torch.eye(3, dtype=h.dtype, device=h.device)
    u, _, vt = torch.linalg.svd(h)
    u[:, :, 2] *= torch.sign(torch.linalg.det(u @ vt))[:, None]
    return (u @ vt).to(device)


def _between(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """`soma_fit.between` for `[M, 3]` float64 vectors."""
    a, b = (v / v.norm(dim=1, keepdim=True).clamp_min(1e-8) for v in (source, target))
    dot = (a * b).sum(1).clamp(-1, 1)
    axis = torch.linalg.cross(a, b)
    k = torch.zeros(len(a), 3, 3, dtype=a.dtype, device=a.device)
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    k = k - k.transpose(1, 2)
    eye = torch.eye(3, dtype=a.dtype, device=a.device)
    opposite = dot < -1 + 1e-6
    out = eye + k + k @ k / torch.where(opposite, 1.0, 1 + dot)[:, None, None]
    other = torch.where(
        (a[:, :1].abs() > _STEEP), torch.tensor((0.0, 1.0, 0.0), dtype=a.dtype, device=a.device), eye[0]
    )
    u = torch.linalg.cross(a, other)
    u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
    half_turn = 2 * u[:, :, None] * u[:, None, :] - eye
    return torch.where(opposite[:, None, None], half_turn, out)


class GpuFitter(Fitter):
    """`Fitter` with the mesh work and all joints' rotations on the device; the small skeleton chain stays NumPy."""

    def __init__(self, rig: Rig, device: torch.device) -> None:
        """Move the rig's constant arrays to `device` and pad the joints' vertex and child lists."""
        super().__init__(rig)
        self.device = device
        self.fast = False  # the `soma_fit` kernels (set by the kernels runner)

        def put(a: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

        self.mean_t, self.basis_t = put(rig.mean), put(rig.basis)
        self.regressor_t = put(self.regressor)
        self.weights_t = put(self.public_weights)
        joints = len(self.children)
        self.inner = [j for j in range(1, joints) if self.children[j]]  # joints that carry a rotation of their own
        most = max(1, *(len(self.near[j]) for j in self.inner))
        near = np.zeros((len(self.inner), most), np.int64)
        mask = np.zeros((len(self.inner), most), bool)
        for i, j in enumerate(self.inner):
            near[i, : len(self.near[j])] = self.near[j]
            mask[i, : len(self.near[j])] = True
        self.near_idx, self.near_mask = put(near, torch.int64), put(mask, torch.bool)
        self.near_count = self.near_mask.sum(1)
        self.shape_near = put(self.shape[near], torch.float64) * self.near_mask[..., None]
        self.bind_near = put(self.bind[self.inner, :3, 3], torch.float64)
        wide = max(len(self.children[j]) for j in self.inner)
        kids = np.zeros((len(self.inner), wide), np.int64)
        kid_mask = np.zeros((len(self.inner), wide), bool)
        for i, j in enumerate(self.inner):
            kids[i, : len(self.children[j])] = self.children[j]
            kid_mask[i, : len(self.children[j])] = True
        self.kids, self.kid_mask = put(kids, torch.int64), put(kid_mask, torch.bool)
        self.kid_count = self.kid_mask.sum(1)
        self.offset = (put(self.bind[:, :3, 3], torch.float64)[self.kids] - self.bind_near[:, None]) * self.kid_mask[
            ..., None
        ]
        self.inner_t = torch.as_tensor(self.inner, device=device)
        self.bind_rot = put(self.bind[self.inner, :3, :3], torch.float64)
        self.single = self.kid_count == 1

    def rotations(self, mesh: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        """The inner joints' rotations `[B, M, 3, 3]` (float64) that fit meshes `[B, V, 3]` and joint positions."""
        batch, count = len(mesh), len(self.inner)
        centre = position[:, self.inner_t]  # [B, M, 3]
        origin = self.shape_near - self.bind_near[:, None] * self.near_mask[..., None]
        first = soma_fit.first(mesh, centre, self.near_idx, origin, self.near_count) if self.fast else None
        if first is None:
            target = (mesh[:, self.near_idx] - centre[:, :, None]).double() * self.near_mask[None, :, :, None]
            first = _best_rotation(
                target.reshape(batch * count, -1, 3),
                origin.expand(batch, -1, -1, -1).reshape(batch * count, -1, 3),
                self.near_count.expand(batch, -1).reshape(-1),
            ).reshape(batch, count, 3, 3)
        goal = (position[:, self.kids] - centre[:, :, None]).double() * self.kid_mask[None, :, :, None]
        start = torch.einsum("mkc,bmdc->bmkd", self.offset, first)
        start, goal = (v.reshape(batch * count, *v.shape[2:]) for v in (start, goal))
        second = soma_fit.rotation(goal, start, self.kid_count) if self.fast else None
        if second is None:
            second = _best_rotation(goal, start, self.kid_count.expand(batch, -1).reshape(-1))
        one = _between(start[:, 0], goal[:, 0])
        second = torch.where(self.single.expand(batch, -1).reshape(-1)[:, None, None], one, second)
        return second.reshape(batch, count, 3, 3) @ first @ self.bind_rot

    def skeleton_device(self, mesh: torch.Tensor) -> np.ndarray:
        """The public joints' world transforms `[B, 78, 4, 4]` (NumPy) that fit meshes `[B, V, 3]`."""
        position = shared_matmul(self.regressor_t, mesh)
        rotation = np.repeat(self.bind[None, :, :3, :3], len(mesh), 0)
        rotation[:, self.inner] = self.rotations(mesh, position).cpu().numpy()
        for j in range(1, len(self.children)):
            if not self.children[j]:
                rotation[:, j] = rotation[:, self.rig.public_parents[j]]
        return rigid(rotation, position.cpu().numpy())

    def __call__(self, identity: np.ndarray) -> Identity:
        """Identity coefficients `[B, 128]` -> the rest shape `[B, V, 3]` (a device tensor) and bind transforms."""
        coefficients = torch.as_tensor(np.asarray(identity, np.float32), device=self.device)
        shape = (self.mean_t + (coefficients @ self.basis_t).reshape(len(coefficients), -1, 3)) * float(CM)
        public, world = self.settle(self.skeleton_device(shape))
        transforms = torch.from_numpy((world @ inverse(public)).astype(np.float32)).to(self.device)
        blended = shared_matmul(self.weights_t, transforms[:, :, :3].reshape(len(shape), -1, 12))
        rest = affine(blended.view(len(shape), -1, 3, 4), shape)
        world[:, 0] = np.eye(4)
        return Identity(rest, self.expand(world).astype(np.float32))  # type: ignore[arg-type]
