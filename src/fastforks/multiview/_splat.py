"""NumPy host steps of the splat families' MLX runners (MVSplat, DepthSplat, ReSplat): no PyTorch.

The torch runners' cameras and Gaussian decode in NumPy with torch's CPU arithmetic: float32 sigmoids of two or
three values and 3-vector norms (fused multiply-adds) as torch evaluates those slices, the camera products in the
same precision and order.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview._mlx import invert

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def per_view(decode: Callable[..., dict[str, np.ndarray]], *arrays: np.ndarray) -> dict[str, np.ndarray]:
    """`decode(*arrays)` run view by view on up to four threads (NumPy releases the GIL), concatenated by key.

    Every array leads with the view axis and `decode` treats the views independently, so the values are those of one
    call; torch evaluates the same decode on several threads.
    """
    views = len(arrays[0])
    with ThreadPoolExecutor(min(views, 4)) as pool:
        parts = list(pool.map(lambda i: decode(*(a[i : i + 1] for a in arrays)), range(views)))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def normalized_intrinsics(k: np.ndarray, h: int, w: int) -> np.ndarray:
    """OpenCV pixel intrinsics of an `h x w` image -> upstream's normalised ones (pixel centres at `(i + 0.5) / w`)."""
    k = np.array(k, np.float32)  # a copy
    k[:, :2, 2] += np.float32(0.5) * k[:, 2:, 2]
    k[:, 0] /= np.float32(w)
    k[:, 1] /= np.float32(h)
    return k


def sigmoid(x: np.ndarray) -> np.ndarray:
    """`1 / (1 + exp(-x))` in the precision of `x`."""
    one = x.dtype.type(1)
    return one / (one + np.exp(-x))


def norm3(v: np.ndarray) -> np.ndarray:
    """`v.norm(dim=-1, keepdim=True)` of float32 3-vectors: squares added with fused multiply-adds, as torch."""
    acc = v[..., 0] * v[..., 0]
    for n in (1, 2):
        acc = (np.float64(v[..., n]) * v[..., n] + acc).astype(np.float32)
    return np.sqrt(acc)[..., None]


def pixel_grid(h: int, w: int) -> np.ndarray:
    """The pixel centres `((i + 0.5) / w, (j + 0.5) / h)` of an `h x w` image, `[1, h w, 2]` float32."""
    ys, xs = ((np.arange(n, dtype=np.float32) + np.float32(0.5)) / np.float32(n) for n in (h, w))
    return np.stack(np.meshgrid(xs, ys, indexing="xy"), -1).reshape(1, h * w, 2)


def directions(harmonics: Callable[[np.ndarray], list[np.ndarray]], n: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """The torch runners' `n` fixed unit directions `S` `[3, n]` and `pinv(Y_l(S))` for every degree (float64)."""
    s = np.random.default_rng(0).standard_normal((3, n))
    s /= np.linalg.norm(s, axis=0)
    return s, [np.linalg.pinv(y.T) for y in harmonics(s.T)]


def wigner(
    r: np.ndarray, harmonics: Callable[[np.ndarray], list[np.ndarray]], fixed: tuple[np.ndarray, list[np.ndarray]]
) -> list[np.ndarray]:
    """`D_l = Y_l(R S) pinv(Y_l(S))` of rotations `[V, 3, 3]` (float64) for every degree of `harmonics`."""
    s, pinvs = fixed
    ys = harmonics((r @ s).swapaxes(1, 2))
    return [(y[..., None] * p[None, :, None, :]).sum(1) for y, p in zip(ys, pinvs, strict=True)]


def block_diagonal(blocks: Sequence[np.ndarray], size: int) -> np.ndarray:
    """`[V, size, size]` with `D_0 = 1` and the blocks `D_1, D_2, ...` along the diagonal (float64)."""
    d = np.zeros((blocks[0].shape[0], size, size))
    d[:, 0, 0] = 1
    for deg, b in enumerate(blocks, 1):
        d[:, deg**2 : (deg + 1) ** 2, deg**2 : (deg + 1) ** 2] = b
    return d


def matrix_quaternion(r: np.ndarray) -> np.ndarray:
    """Rotation matrices `[..., 3, 3]` -> unit quaternions `[..., 4]` `(w, x, y, z)` (float64)."""
    m = [r[..., i, j] for i in range(3) for j in range(3)]

    def sign(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(b < 0, -a, a)

    w = np.sqrt(np.maximum(1 + m[0] + m[4] + m[8], 0))
    x = sign(np.sqrt(np.maximum(1 + m[0] - m[4] - m[8], 0)), m[7] - m[5])
    y = sign(np.sqrt(np.maximum(1 - m[0] + m[4] - m[8], 0)), m[2] - m[6])
    z = sign(np.sqrt(np.maximum(1 - m[0] - m[4] + m[8], 0)), m[3] - m[1])
    q = np.stack((w, x, y, z), -1)
    return q / np.sqrt((q * q).sum(-1, keepdims=True))


def quaternion_product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of `(w, x, y, z)` quaternions (`a b`: rotation `b`, then `a`)."""
    aw, ax, ay, az = (a[..., i] for i in range(4))
    bw, bx, by, bz = (b[..., i] for i in range(4))
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def world_quaternions(c2w: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Camera-frame quaternions `[V, N, 4]` (`x y z w`, float32) -> world frame `(w, x, y, z)`, `w >= 0`, float32."""
    q = quaternion_product(
        matrix_quaternion(c2w[:, :3, :3].astype(np.float64))[:, None], np.roll(rot, 1, -1).astype(np.float64)
    )
    return (q * np.where(q[..., :1] < 0, -1.0, 1.0)).astype(np.float32)


def world_rays(xy: np.ndarray, k_norm: np.ndarray) -> np.ndarray:
    """Camera rays `[V, N, 3]` (not normalised) of the image points `xy` `[V, N, 2]`: `(x, y, 1) K^-T`."""
    points = np.concatenate((xy, np.ones_like(xy[..., :1])), -1)
    return points @ invert(k_norm).swapaxes(1, 2)


def shifted(c2w: np.ndarray, rays: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """World points at `depth` `[V, N, 1]` along the camera rays `[V, N, 3]`."""
    return c2w[:, None, :3, 3] + (rays @ c2w[:, :3, :3].swapaxes(1, 2)) * depth
