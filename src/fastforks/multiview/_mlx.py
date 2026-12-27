"""MLX runners of the multi-view models: shared host steps, NumPy in and out.

A call imports no PyTorch from a warm conversion cache. Around the networks (`mlx_net`) of the models that take images
only (VGGT, VGGT-Omega, Pi3, LingBot-Map: `UnposedRunner`) they do what the torch runners do: the antialiased bicubic
resize to the network size and the bilinear resize back (both bit for bit, `shared.mlx_resize`) and the camera
decoding in NumPy float32 in torch's order of operations (focal lengths can differ in the last place, where NumPy's
`tan` differs from torch's).
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks.multiview._runner import Runner

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from types import ModuleType

    from fastforks._core.mlx import mx
    from fastforks.multiview._runner import Context


def evaluated(v: mx.array) -> mx.array:
    """A network output in float32, computed now (one output at a time keeps the peak memory of a call low)."""
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

    v = v.astype(mx.float32)
    mx.eval(v)
    return v


def upsample(x: mx.array, size: Sequence[int], *, channels_last: bool = False) -> np.ndarray:
    """`[V, C, h, w]` bilinear (`align_corners=False`) to `size`, as a NumPy array (`[V, *size, C]` if asked)."""
    from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

    if x.shape[-2:] != tuple(size):
        x = mlx_resize.bilinear(x, size)
    return np.ascontiguousarray(np.array(x.transpose(0, 2, 3, 1) if channels_last else x))


def quaternion_matrices(q: np.ndarray) -> np.ndarray:
    """Rotation matrices `[V, 3, 3]` of float32 quaternions `[V, 4]` (`x y z w`), as VGGT's `quat_to_mat`."""
    i, j, k, r = (q[:, n] for n in range(4))
    two_s = np.float32(2) / (i * i + j * j + k * k + r * r)
    one = np.float32(1)
    return np.stack(
        (
            one - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            one - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            one - two_s * (i * i + j * j),
        ),
        -1,
    ).reshape(-1, 3, 3)


def fitted_intrinsics(points: np.ndarray, height: int, width: int) -> np.ndarray:
    """Pixel intrinsics `[V, 3, 3]` of the images from the local points `[V, hn, wn, 3]`: `_pi3.camera_intrinsics`.

    Each focal length is fitted to the predicted rays with a centred principal point (upstream `example_mm`).
    """
    p = points.astype(np.float32)
    rays = p / np.maximum(np.sqrt((p * p).sum(-1, keepdims=True)), np.float32(1e-12))
    hn, wn = rays.shape[1:3]
    z = np.abs(rays[..., 2]) + np.float32(1e-10)
    x, y = rays[..., 0] / z, rays[..., 1] / z
    col = np.arange(wn, dtype=np.float32) - np.float32((wn - 1) / 2)
    row = (np.arange(hn, dtype=np.float32) - np.float32((hn - 1) / 2))[:, None]
    fx = (x * col).sum((-2, -1)) / np.square(x).sum((-2, -1))
    fy = (y * row).sum((-2, -1)) / np.square(y).sum((-2, -1))
    k = np.zeros((len(rays), 3, 3), np.float32)
    k[:, 0, 0], k[:, 1, 1] = fx * np.float32(width / wn), fy * np.float32(height / hn)
    k[:, 0, 2], k[:, 1, 2], k[:, 2, 2] = (width - 1) / 2, (height - 1) / 2, 1
    return k


def cameras(
    pose: np.ndarray, net_hw: Sequence[int], image_hw: Sequence[int], side: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """VGGT's pose encodings `[V, 9]` -> `[R | t]` as `[V, 4, 4]` and the pixel intrinsics `[V, 3, 3]` of the images.

    The encoding is translation, rotation quaternion (XYZW), vertical and horizontal field of view of the network
    image (`net_hw`); the intrinsics are rescaled to the images (`image_hw`), pixel centres at integer coordinates
    (the encoding puts the principal point at `(W / 2, H / 2)` in corner-origin pixels). The network saw the image
    with `side` more columns on each side.
    """
    (hn, wn), (h0, w0) = net_hw, image_hw
    rotation = quaternion_matrices(pose[:, 3:7])
    rt = np.tile(np.eye(4, dtype=np.float32), (len(pose), 1, 1))
    rt[:, :3, :3], rt[:, :3, 3] = rotation, pose[:, :3]
    intrinsics = np.zeros((len(pose), 3, 3), np.float32)
    intrinsics[:, 0, 0] = np.float32(wn / 2 + side) / np.tan(pose[:, 8] / np.float32(2))
    intrinsics[:, 1, 1] = np.float32(hn / 2) / np.tan(pose[:, 7] / np.float32(2))
    intrinsics[:, 0, 2], intrinsics[:, 1, 2], intrinsics[:, 2, 2] = wn / 2, hn / 2, 1.0
    intrinsics[:, 0] *= w0 / wn
    intrinsics[:, 1] *= h0 / hn
    intrinsics[:, :2, 2] -= 0.5
    return rt, intrinsics


def matmul32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """`a @ b` of small float32 matrices summed with fused multiply-adds, as torch multiplies them on the CPU."""
    out = a[..., :, :1] * b[..., :1, :]
    for n in range(1, a.shape[-1]):
        out = (np.asarray(a[..., :, n : n + 1], np.float64) * b[..., n : n + 1, :] + out).astype(np.float32)
    return out


def invert(m: np.ndarray) -> np.ndarray:
    """`multiview._runner.invert` of float32 `[V, 3, 3]` or affine `[V, 4, 4]` matrices in NumPy (same closed form)."""
    a, b, c = m[:, 0, :3], m[:, 1, :3], m[:, 2, :3]  # rows

    def cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        (u0, u1, u2), (v0, v1, v2) = (u[:, 0], u[:, 1], u[:, 2]), (v[:, 0], v[:, 1], v[:, 2])
        return np.stack((u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0), -1)

    bc = cross(b, c)
    d = a * bc
    r = np.stack((bc, cross(c, a), cross(a, b)), -1) / (d[:, 0] + d[:, 1] + d[:, 2])[:, None, None]
    if m.shape[-1] == 3:  # noqa: PLR2004 - 3 x 3
        return r
    out = m.copy()
    out[:, :3, :3], out[:, :3, 3:] = r, matmul32(-r, m[:, :3, 3:])
    return out


def view_order(order: np.ndarray | None) -> list[int] | None:
    """A `Runner.scene` view order as the list the calibrated networks take."""
    return None if order is None else [int(i) for i in order]


def host_maps(out: dict[str, mx.array]) -> dict[str, np.ndarray]:
    """A calibrated network's maps as NumPy arrays, computed one at a time; `"mask"` as bool."""
    maps = {name: np.array(a) for name, a in out.items()}
    if "mask" in maps:
        maps["mask"] = maps["mask"].astype(np.bool_)
    return maps


class UnposedRunner(Runner):
    """Apple MLX: a network written in MLX operations (`mlx_net`) on all views of a scene, NumPy in and out.

    A family sets `size` (the network size for an image size) and `maps` (the network's outputs -> the result).
    """

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 128}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(
        self,
        ctx: Context,
        mlx_net: ModuleType,
        network: Callable[..., Any],
        keys: Callable[[Mapping[str, Any]], Mapping[str, Any]] = lambda sd: sd,
    ) -> None:
        """`network(keys(sd), dtype)` from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        path = ctx.weights()[0]
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: network(sd, ctx.dtype),
            real=lambda: keys(ctx.state_dict()),
            skeleton=lambda: keys(mlx_port.header_skeleton(path)),
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    @abc.abstractmethod
    def size(self, h: int, w: int) -> tuple[int, int]:
        """The network size for `h x w` images."""

    @abc.abstractmethod
    def maps(self, x: mx.array, net_hw: tuple[int, int], image_hw: tuple[int, int]) -> dict[str, np.ndarray]:
        """Network images `[V, 3, *net_hw]` in `[0, 1]` -> the runner's maps at `image_hw`."""

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self,
        images: np.ndarray,
        intrinsics: None,  # noqa: ARG002 - unused input of the common signature
        cam_to_world: None,  # noqa: ARG002
        depth_range: None,  # noqa: ARG002
    ) -> dict[str, np.ndarray]:
        """Every view, in the frame of `images[0]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        image_hw = (images.shape[-2], images.shape[-1])
        net_hw = self.size(*image_hw)
        x = mx.array(images)
        if net_hw != image_hw:
            x = mx.clip(mlx_resize.antialias_bicubic(x, net_hw), 0, 1)
            mx.eval(x)
        return self.maps(x, net_hw, image_hw)
