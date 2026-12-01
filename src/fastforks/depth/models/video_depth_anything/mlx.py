"""Video Depth Anything on Apple MLX, NumPy in and out: imports no PyTorch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner

from .params import ALIGN, INFER_LEN, INTERP_LEN, KEYFRAMES, OVERLAP, PATCH, STEP, Params, _key, network_size

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.depth._api import Clip
    from fastforks.depth._runner import Context


def _numpy_scale_shift(p: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    """`_scale_shift` on the host: least squares `t ~ s * p + b` (sums in float64); `(1, 0)` if singular."""
    p, t = p.ravel(), t.ravel()
    a00, a01, a11 = float((p * p).sum(dtype=np.float64)), float(p.sum(dtype=np.float64)), float(p.size)
    b0, b1 = float((p * t).sum(dtype=np.float64)), float(t.sum(dtype=np.float64))
    det = a00 * a11 - a01 * a01
    if det == 0:
        return 1.0, 0.0
    return (a11 * b0 - a01 * b1) / det, (-a01 * b0 + a00 * b1) / det


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2 encoder and the temporal DPT head in MLX operations, float32 or fp16.

    NumPy in and out (`arrays`): the window loop of `_Video._video` (keyframe feature cache, alignment and blending)
    with the frame resize (bicubic + normalisation), the head's resizes and the blending in MLX, the two-frame
    least-squares fit on the host. The depth is kept on the host as one `[L, H, W]` float32 array.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = 1  # a batch is independent images; `DepthModel.video` passes the whole video
    video = True
    clip_frames = True
    Params = Params
    cache_mb = 128  # the port's own buffer cache limit (MB); see the sweep in the commit message

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p32 = converted(
            ctx, mlx_net.LAYOUT, lambda: mlx_net.prepare(ctx.state_arrays()), dtype=ctx.dtype, fp32=mlx_net.dav2.fp32
        )
        self.engine = mlx_net.Engine(p32, ctx.params.arch, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"video_depth_anything: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = norm
        request_cache(self, self.cache_mb)

    def _encode_frames(self, image: Clip | np.ndarray, ids: list[int], size: tuple[int, int]) -> list[mx.array]:
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        x = mlx_resize.bicubic(mx.array(image[ids]), size, *self.norm)
        return self.engine.encode(x)

    def _write(self, out: np.ndarray, d: mx.array, reference: list[np.ndarray], start: int, *, more: bool) -> None:
        """Resize a window's depth `[frames, h, w]` to the frame size, align it to the previous window and write it."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        frames = d.shape[0]
        depth = mlx_resize.bilinear_aligned(d[:, None], out.shape[-2:])[:, 0]
        if not reference:
            mx.eval(depth)
            host = np.asarray(depth)
            out[:frames] = host
            if more:
                reference.extend((host[0].copy(), host[KEYFRAMES[1]].copy()))
            return
        if self.ctx.params.metric:
            factor, shift = 1.0, 0.0
        else:
            head = np.asarray(depth[:ALIGN])
            factor, shift = _numpy_scale_shift(head, np.stack(reference))
        new = mx.maximum(depth[ALIGN:] * factor + shift, 0)  # float32, as torch's `depth * factor + shift`
        blend = min(INTERP_LEN, frames - ALIGN)
        if blend > 0:
            weight = np.arange(blend, dtype=np.float32) / np.float32(INTERP_LEN - 1)
            old = mx.array(out[start + ALIGN : start + ALIGN + blend])
            w = mx.array(weight)[:, None, None]
            mixed = old * (1 - w) + new[:blend] * w
            new = mx.concatenate([mixed, new[blend:]]) if frames - ALIGN > blend else mixed
        mx.eval(new)
        out[start + ALIGN : start + frames] = np.asarray(new)
        if more:
            reference[1] = out[start + KEYFRAMES[1]].copy()

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: Clip | np.ndarray,
        _intrinsics: np.ndarray | None,
    ) -> dict[str, np.ndarray]:
        """Relative inverse depth (metric depth for metric checkpoints) of one video `[L, 3, H, W]`, aligned."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        n, _, hh, ww = image.shape
        h, w = network_size(hh, ww, self.ctx.params.short_side)
        out = np.empty((n, hh, ww), np.float32)
        cache_ids: list[int] = []
        cache: list[mx.array] = []
        ids: list[int] = []
        ref: list[np.ndarray] = []
        end = max(1, n - ALIGN)
        for start in range(0, end, STEP):
            valid = min(INFER_LEN, n - start)
            more = start + STEP < end
            prev, ids = ids, [min(start + i, n - 1) for i in range(INFER_LEN)]  # padded with the last frame
            if prev:
                ids[:OVERLAP] = [prev[k] for k in KEYFRAMES]
            new = [i for i in sorted(set(ids)) if i not in cache_ids]
            pool_ids, pool = cache_ids + new, cache
            if new:  # the last window may hold only seen frames (keyframes and padding)
                fresh = self._encode_frames(image, new, (h, w))
                pool = [mx.concatenate((c, f)) for c, f in zip(cache, fresh, strict=True)] if cache else fresh
                del fresh
            pos = {f: k for k, f in enumerate(pool_ids)}
            if ids == pool_ids:
                window = pool
            else:
                sel = mx.array([pos[i] for i in ids], dtype=mx.int32)
                window = [mx.take(t, sel, axis=0) for t in pool]
            cache_ids = sorted({ids[k] for k in KEYFRAMES}) if more else []
            if cache_ids:
                keep = mx.array([pos[i] for i in cache_ids], dtype=mx.int32)
                cache = [mx.take(t, keep, axis=0) for t in pool]
                mx.eval(cache)
            else:
                cache = []
            del pool
            d = self.engine.window(window, h // PATCH, w // PATCH, valid)
            del window
            self._write(out, d, ref, start, more=more)
            del d
        return {_key(self.ctx): out}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
