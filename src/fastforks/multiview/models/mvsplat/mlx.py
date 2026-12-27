"""MVSplat on Apple MLX: `mlx_net` (network and Metal kernels) on NumPy arrays, in and out.

The host steps are `model.py`'s in NumPy (`multiview._splat`): the antialiased bicubic resize to the network size and
the bilinear resize back (both bit for bit, `shared.mlx_resize`), the cameras, and upstream's Gaussian activations and
`GaussianAdapter` in float32 with torch's CPU arithmetic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.multiview import _splat
from fastforks.multiview._mlx import invert, matmul32, upsample
from fastforks.multiview._runner import Runner

from .harmonics import polynomials
from .params import NEAR, SCALE_MAX, SCALE_MIN, SH, SH_DEGREE, Params, network_size

if TYPE_CHECKING:
    from fastforks.multiview._runner import Context


def _y(d: np.ndarray) -> list[np.ndarray]:
    return polynomials(d, np.stack)


_FIXED = _splat.directions(_y, 64)  # as `model._directions`


def sh_rotation(r: np.ndarray) -> np.ndarray:
    """`model.sh_rotation` of rotations `[V, 3, 3]` (float64) in NumPy."""
    return _splat.block_diagonal(_splat.wigner(r, _y, _FIXED), SH)


def gaussians(
    raw: np.ndarray, depth: np.ndarray, opacity: np.ndarray, k_norm: np.ndarray, c2w: np.ndarray
) -> dict[str, np.ndarray]:
    """`model.gaussians` in NumPy; `raw` is channels-last `[V, h, w, RAW_DIM]` float32."""
    v, h, w, c = raw.shape
    raw = raw.reshape(v, h * w, c)
    pixel = np.float32(1) / np.array((w, h), np.float32)
    xy = _splat.pixel_grid(h, w) + (_splat.sigmoid(raw[..., :2]) - np.float32(0.5)) * pixel
    scales, rot, sh = raw[..., 2:5], raw[..., 5:9], raw[..., 9:]
    side = np.broadcast_to(pixel[None, :, None], (v, 2, 1))
    multiplier = np.float32(0.1) * matmul32(invert(k_norm)[:, :2, :2], side)[..., 0].sum(-1)  # [V]
    d = depth.reshape(v, h * w, 1)
    scales = (SCALE_MIN + (SCALE_MAX - SCALE_MIN) * _splat.sigmoid(scales)) * d * multiplier[:, None, None]
    rot = rot / (np.sqrt((rot * rot).sum(-1, keepdims=True)) + np.float32(1e-8))  # x y z w, camera frame
    mask = np.array(
        [1.0] + [0.1 * 0.25**deg for deg in range(1, SH_DEGREE + 1) for _ in range(2 * deg + 1)], np.float32
    )
    sh = (sh * np.tile(mask, 3)).reshape(v, h * w, 3, SH)
    rays = _splat.world_rays(xy, k_norm)
    rays = rays / _splat.norm3(rays)  # upstream get_world_rays: unit directions
    rotation = sh_rotation(c2w[:, :3, :3].astype(np.float64)).astype(np.float32)
    return {
        "gaussians/means": _splat.shifted(c2w, rays, d).reshape(-1, 3),
        "gaussians/scales": scales.reshape(-1, 3),
        "gaussians/rotations": _splat.world_quaternions(c2w, rot).reshape(-1, 4),
        "gaussians/harmonics": (sh.reshape(v, h * w * 3, SH) @ rotation.swapaxes(1, 2)).reshape(-1, 3, SH),
        "gaussians/opacities": opacity.reshape(-1),
    }


class MlxPortable(Runner):
    """The network written in MLX operations and Metal kernels (`mlx_net`) from the checkpoint's tensors."""

    arrays = "numpy"
    intrinsics = "required"
    cam_to_world = "required"
    depth_range = "required"
    per_view = True
    min_views = 2
    batch = None
    Params = Params
    dtypes = ("float32", "float16")
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 128}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def encoder() -> dict[str, object]:
            sd = ctx.state_dict(key="state_dict")
            return {k.removeprefix("encoder."): v for k, v in sd.items() if k.startswith("encoder.")}

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.MlxMvsplat(sd, ctx.dtype),
            real=encoder,
            skeleton=encoder,
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self,
        images: np.ndarray,
        intrinsics: np.ndarray | None,
        cam_to_world: np.ndarray | None,
        depth_range: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Depth and confidence of every view and the scene's Gaussians (one per network pixel), in the input frame."""
        if intrinsics is None or cam_to_world is None or depth_range is None:  # the core checks required inputs
            msg = "MVSplat needs intrinsics, cam_to_world and depth_range"
            raise ValueError(msg)
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        n, _, h0, w0 = images.shape
        net_hw = network_size(h0, w0, self.ctx.params.long_side)
        x = mx.array(images.astype(np.float32, copy=False))
        if net_hw != (h0, w0):
            x = mx.clip(mlx_resize.antialias_bicubic(x, net_hw), 0, 1)
            mx.eval(x)
        k = _splat.normalized_intrinsics(intrinsics, h0, w0)
        c2w = cam_to_world.astype(np.float32)
        limits = depth_range.astype(np.float32)
        s = np.float32(NEAR) / limits[0]  # the network is not scale invariant: depth residuals in 1 / scene units
        net_c2w = c2w.copy()
        net_c2w[:, :3, 3] *= s
        near, far = (np.full(n, limits[i] * s, np.float64) for i in (0, 1))
        depth, prob, opacity, raw = self.mlx(x, k.astype(np.float64), net_c2w.astype(np.float64), near, far)
        del x
        depth = np.array(depth.astype(mx.float32)) / s
        prob = upsample(prob.astype(mx.float32)[:, None], (h0, w0))[:, 0]
        raw, opacity = np.array(raw.astype(mx.float32)), np.array(opacity.astype(mx.float32))
        h, w = depth.shape[-2:]
        rays = _splat.world_rays(_splat.pixel_grid(h, w), k)  # the network's depth is along them, not z
        z = depth / _splat.norm3(rays).reshape(-1, h, w)
        full = upsample(mx.array(z[:, None]), (h0, w0))[:, 0]
        return {"depth": full, "confidence": prob} | _splat.per_view(gaussians, raw, depth, opacity, k, c2w)


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
