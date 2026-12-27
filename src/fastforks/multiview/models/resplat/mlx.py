"""ReSplat on Apple MLX: `mlx_net` (the network and the refinement in MLX) on NumPy arrays, in and out.

The host steps are `model.py`'s in NumPy (`multiview._splat`): the antialiased bicubic resize to the network size and
the bilinear resize back (both bit for bit, `shared.mlx_resize`), the cameras in the middle view's frame and the
Gaussians' way back into the input frame, in torch's precision.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.multiview import _splat
from fastforks.multiview._harmonics import basis
from fastforks.multiview._mlx import invert, upsample
from fastforks.multiview._runner import Runner

from .params import SH, SPREAD, Params, network_size

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from fastforks.multiview._runner import Context

_DEGREES = ((0, 1), (1, 4), (4, 9), (9, 16))  # as `model._DEGREES`


def _basis(d: np.ndarray) -> np.ndarray:
    return basis(d[..., 0], d[..., 1], d[..., 2], np)


def _directions() -> tuple[np.ndarray, np.ndarray]:
    """`model._directions` in NumPy."""
    s = np.random.default_rng(0).standard_normal((64, 3))
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    return s, np.linalg.pinv(_basis(s).T)


_S, _P = _directions()


def sh_rotation(r: np.ndarray) -> np.ndarray:
    """`model.sh_rotation` of a rotation `[3, 3]` (float64) in NumPy."""
    full = _basis(_S @ r).T @ _P
    d = np.zeros_like(full)
    for a, b in _DEGREES:
        d[a:b, a:b] = full[a:b, a:b]
    return d


def middle_frame(c2w: np.ndarray) -> np.ndarray:
    """Cameras `[V, 4, 4]` (float64) in the frame of the middle view `V // 2` (upstream `pose_align_middle_view`)."""
    mid = c2w[len(c2w) // 2]
    inverse = mid.copy()
    inverse[:3, :3] = invert(mid[None, :3, :3])[0]
    inverse[:3, 3:] = -inverse[:3, :3] @ mid[:3, 3:]
    return inverse[None] @ c2w


def world(g: dict[str, np.ndarray], c2w: np.ndarray, s: float) -> dict[str, np.ndarray]:
    """The network's Gaussians (view-major, middle-view frame, scaled by `s`) -> the `gaussians/*` fields."""
    mid = c2w[len(c2w) // 2]
    rm, tm = mid[:3, :3], mid[:3, 3]
    means = (g["means"].astype(np.float64).reshape(-1, 3) / s @ rm.T + tm).astype(np.float32)
    rot = g["rotations"]  # x y z w, camera frame
    rot = rot / (np.sqrt((rot * rot).sum(-1, keepdims=True)) + np.float32(1e-8))
    rotation = sh_rotation(rm).astype(np.float32)
    return {
        "gaussians/means": means,
        "gaussians/scales": g["scales"].reshape(-1, 3) / np.float32(s),
        "gaussians/rotations": _splat.world_quaternions(c2w, rot).reshape(-1, 4),
        "gaussians/harmonics": (g["harmonics"].reshape(-1, SH) @ rotation).reshape(-1, 3, SH),
        "gaussians/opacities": g["opacities"].reshape(-1),
    }


class MlxPortable(Runner):
    """The network written in MLX operations (`mlx_net`) and the hand refinement (`net/mlx_refine.py`)."""

    arrays = "numpy"
    intrinsics = "required"
    cam_to_world = "required"
    depth_range = "optional"
    antialiased = True
    per_view = True
    min_views = 2
    batch = None
    Params = Params
    dtypes = ("float32", "float16")
    # The buffer cache this mode asks for, by variant ('*': all). The refinement reuses the same large buffers: the
    # base's 8-view call (256x256, float32) took 19.0 / 17.0 / 15.5 s at 128 / 1024 / 2048 MB; 1024 keeps the
    # footprint about 1 GB under the 2048 one (the small variant gains 9 % for 1.6 GB more: left at 128).
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 128, "resplat-base-re10k": 1024}

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        path = ctx.weights()[0]
        p = ctx.params

        def strip(sd: Mapping[str, Any]) -> dict[str, Any]:
            return {k.removeprefix("encoder."): v for k, v in sd.items()}

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.MlxReSplat(
                sd,
                ctx.dtype,
                latent=p.latent,
                fixed_latent=p.fixed_latent,
                m=p.gaussians_per_point,
                same_points=p.same_points,
                lowest=p.lowest,
            ),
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
        """Depth and confidence of every view and the scene's Gaussians, in the input frame."""
        if intrinsics is None or cam_to_world is None:  # the core checks required inputs
            msg = "ReSplat needs intrinsics and cam_to_world"
            raise RuntimeError(msg)
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        _, _, h0, w0 = images.shape
        net_hw = network_size(h0, w0, p)
        x = mx.array(images.astype(np.float32, copy=False))
        if net_hw != (h0, w0):
            x = mx.clip(mlx_resize.antialias_bicubic(x, net_hw), 0, 1)
        mx.eval(x)
        k = _splat.normalized_intrinsics(intrinsics, h0, w0)
        c2w = cam_to_world.astype(np.float64)
        net_c2w = middle_frame(c2w)
        spread = float(np.linalg.norm(net_c2w[:, :3, 3], axis=-1).max())
        s = SPREAD / spread if spread > 0 else 1.0  # as `model.forward`
        net_c2w[:, :3, 3] *= s
        near, far = (p.near, p.far) if depth_range is None else (float(depth_range[0]) * s, float(depth_range[1]) * s)
        depth, prob, g = self.mlx(x, k, net_c2w.astype(np.float32), near, far, p.iters)
        del x
        full = upsample(depth.astype(mx.float32)[:, None], (h0, w0))[:, 0]
        confidence = upsample(prob.astype(mx.float32)[:, None], (h0, w0))[:, 0]
        host = {name: np.array(a.astype(mx.float32)) for name, a in g.items()}
        return {"depth": full / np.float32(s), "confidence": confidence} | world(host, c2w, s)


RUNNERS = {"portable_mlx": MlxPortable}
