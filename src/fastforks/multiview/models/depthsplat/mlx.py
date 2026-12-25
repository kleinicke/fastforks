"""DepthSplat on Apple MLX: `mlx_net` (the network in MLX operations) on NumPy arrays, in and out.

The host steps are `model.py`'s in NumPy (`multiview._splat`): the antialiased bicubic resize to the network size and
the bilinear resize back (both bit for bit, `shared.mlx_resize`), the cameras, and upstream's Gaussian activations and
`GaussianAdapter` in float32 with torch's CPU arithmetic (the softplus of the scales is NumPy's, which differs from
torch's by at most one float32 step).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.multiview import _splat
from fastforks.multiview._mlx import upsample
from fastforks.multiview._runner import Runner

from .harmonics import degree2
from .params import C0, SH, SH_DEGREE, Params, network_size

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from fastforks.multiview._runner import Context

_SOFTPLUS_LINEAR = 20  # fixed: torch's softplus threshold


def _harmonics(d: np.ndarray) -> list[np.ndarray]:
    return [degree2(d, np.stack)]


_FIXED = _splat.directions(_harmonics, 32)  # as `model._directions`


def sh_rotation(r: np.ndarray) -> np.ndarray:
    """`model.sh_rotation` of rotations `[V, 3, 3]` (float64) in NumPy."""
    return _splat.block_diagonal([r, *_splat.wigner(r, _harmonics, _FIXED)], SH)


def gaussians(  # noqa: PLR0913 - network outputs, cameras and one limit
    raw: np.ndarray, depth: np.ndarray, images: np.ndarray, k_norm: np.ndarray, c2w: np.ndarray, *, scale_max: float
) -> dict[str, np.ndarray]:
    """`model.gaussians` in NumPy; `raw` is channels-last `[V, h, w, RAW_DIM]` float32."""
    v, h, w, c = raw.shape
    raw = raw.reshape(v, h * w, c)
    xy = _splat.pixel_grid(h, w) + (_splat.sigmoid(raw[..., 1:3]) - np.float32(0.5)) / np.array((w, h), np.float32)
    scales, rot = raw[..., 3:6] - np.float32(4), raw[..., 6:10]
    softplus = np.log1p(np.exp(np.minimum(scales, np.float32(_SOFTPLUS_LINEAR))))
    scales = np.clip(np.where(scales > _SOFTPLUS_LINEAR, scales, softplus), np.float32(1e-10), np.float32(scale_max))
    rot = rot / (np.sqrt((rot * rot).sum(-1, keepdims=True)) + np.float32(1e-8))  # x y z w, camera frame
    mask = np.array(
        [1.0] + [0.1 * 0.25**deg for deg in range(1, SH_DEGREE + 1) for _ in range(2 * deg + 1)], np.float32
    )
    sh = (raw[..., 10:] * np.tile(mask, 3)).reshape(v, h * w, 3, SH)
    rgb = images.transpose(0, 2, 3, 1).reshape(v, h * w, 3)
    sh[..., 0] += (rgb - np.float32(0.5)) / np.float32(C0)
    rays = _splat.world_rays(xy, k_norm)
    rays = rays / rays[..., 2:]
    rotation = sh_rotation(c2w[:, :3, :3].astype(np.float64)).astype(np.float32)
    return {
        "gaussians/means": _splat.shifted(c2w, rays, depth.reshape(v, h * w, 1)).reshape(-1, 3),
        "gaussians/scales": scales.reshape(-1, 3),
        "gaussians/rotations": _splat.world_quaternions(c2w, rot).reshape(-1, 4),
        "gaussians/harmonics": (sh.reshape(v, h * w * 3, SH) @ rotation.swapaxes(1, 2)).reshape(-1, 3, SH),
        "gaussians/opacities": _splat.sigmoid(raw[..., 0]).reshape(-1),
    }


class MlxPortable(Runner):
    """The network written in MLX operations (`mlx_net`); the Gaussian decode stays on the host (fp32)."""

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

        p, path = ctx.params, ctx.weights()[0]

        def strip(sd: Mapping[str, Any]) -> dict[str, Any]:
            return {k.removeprefix("encoder."): v for k, v in sd.items()}

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.MlxDepthSplat(sd, ctx.dtype, p.lowest),
            real=lambda: strip(ctx.state_dict(key="state_dict")),
            skeleton=lambda: strip(mlx_port.header_skeleton(path)["state_dict"]),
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
            msg = "DepthSplat needs intrinsics, cam_to_world and depth_range"
            raise RuntimeError(msg)
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        n, _, h0, w0 = images.shape
        net_hw = network_size(h0, w0, p)
        x = mx.array(images.astype(np.float32, copy=False))
        if net_hw != (h0, w0):
            x = mx.clip(mlx_resize.antialias_bicubic(x, net_hw), 0, 1)
        mx.eval(x)
        k = _splat.normalized_intrinsics(intrinsics, h0, w0)
        c2w = cam_to_world.astype(np.float32)
        limits = depth_range.astype(np.float32)
        s = np.float32(p.near) / limits[0]  # the network is not scale invariant: depth residuals in 1 / scene units
        net_c2w = c2w.copy()
        net_c2w[:, :3, 3] *= s
        near, far = (np.full(n, limits[i] * s, np.float32) for i in (0, 1))
        depth, prob, raw = self.mlx(x, k, net_c2w, near, far)
        resized = np.array(x)
        del x
        depth = np.array(depth.astype(mx.float32)) / s
        prob = upsample(prob.astype(mx.float32)[:, None], (h0, w0))[:, 0]
        full = upsample(mx.array(depth[:, None]), (h0, w0))[:, 0]
        g = _splat.per_view(
            functools.partial(gaussians, scale_max=p.scale_max),
            np.array(raw.astype(mx.float32)),
            depth,
            resized,
            k,
            c2w,
        )
        g["gaussians/scales"] = g["gaussians/scales"] / s  # upstream's clamp acts in the scaled scene
        return {"depth": full, "confidence": prob} | g


RUNNERS = {"portable_mlx": MlxPortable}
