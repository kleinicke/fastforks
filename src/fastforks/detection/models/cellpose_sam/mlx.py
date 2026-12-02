"""Cellpose-SAM on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the tile network (`mlx_net`) is read from the conversion cache
(`converted`; the first load converts the checkpoint, which imports torch). Tiling and the flow following (200 steps of
`grid_sample`'s bilinear lookup, as MLX gathers) run here, the mask clustering, quality check, hole filling and the
instances in NumPy (`host`). `model.py` keeps the torch runner.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.detection._runner import Runner

from . import host
from .params import BATCH, NITER, TILE, Params, pads, starts

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]

EVAL_EVERY = 20  # fixed: flow-following steps per MLX evaluation (graph size, not numerics)


def follow(v: np.ndarray, yx: np.ndarray) -> np.ndarray:
    """Upstream `steps_interp`: `v` `[2, H, W]` (`dy, dx` / 5, masked), start pixels `yx` `[N, 2]` -> ends `[2, N]`.

    `F.grid_sample(align_corners=False, padding_mode="zeros")` on the points clamped to `[-1, 1]`, in MLX.
    """
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

    h, w = v.shape[-2:]
    im = np.stack([v[1] * np.float32(2.0 / (w - 1)), v[0] * np.float32(2.0 / (h - 1))]).astype(np.float32)
    padded = mx.array(np.pad(im, ((0, 0), (1, 1), (1, 1))).reshape(2, -1))  # a zero border: out-of-range corners
    wp = w + 2
    px = mx.array(yx[:, 1].astype(np.float32) / (w - 1) * 2 - 1)
    py = mx.array(yx[:, 0].astype(np.float32) / (h - 1) * 2 - 1)
    for it in range(NITER):
        ix = ((px + 1) * w - 1) / 2
        iy = ((py + 1) * h - 1) / 2
        x0, y0 = mx.floor(ix), mx.floor(iy)
        fx, fy = ix - x0, iy - y0
        x0i, y0i = x0.astype(mx.int32) + 1, y0.astype(mx.int32) + 1  # in the padded map
        ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy))
        out = []
        for c in range(2):
            acc = 0
            for dy, dx, wgt in (
                (0, 0, (1 - fx) * (1 - fy)),
                (0, 1, fx * (1 - fy)),
                (1, 0, (1 - fx) * fy),
                (1, 1, fx * fy),
            ):
                yy = mx.clip(y0i + dy, 0, h + 1)
                xx = mx.clip(x0i + dx, 0, w + 1)
                acc = acc + padded[c][yy * wp + xx] * wgt
            out.append(acc)
        px = mx.clip(px + out[0], -1, 1)
        py = mx.clip(py + out[1], -1, 1)
        if (it + 1) % EVAL_EVERY == 0:
            mx.eval(px, py)
    ex = (np.array(px) + 1) * 0.5
    ey = (np.array(py) + 1) * 0.5
    return np.stack([ey * (h - 1), ex * (w - 1)]).astype(np.int32)


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the tile network hand-written (`mlx_net`), float32 or float16; rest in NumPy."""

    arrays = "numpy"
    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - needs the mlx extra

        self.net = mlx_net.Engine(ctx)
        self.taper = host.taper()

    def flows(self, image: np.ndarray) -> np.ndarray:
        """`[1, 3, H, W]` in `[0, 1]` -> flows `[3, H, W]` float32 (`dy, dx`, cell-probability logit): `run_net`."""
        x = host.normalize(np.asarray(image, np.float32)[0])
        h, w = x.shape[-2:]
        (t, b), (left, right) = pads(h), pads(w)
        x = np.pad(x, ((0, 0), (t, b), (left, right)))
        hp, wp = x.shape[-2:]
        tiles = [(a, c) for a in starts(hp) for c in starts(wp)]
        out = np.zeros((3, hp, wp), np.float32)
        norm = np.zeros((hp, wp), np.float32)
        for i in range(0, len(tiles), BATCH):
            chunk = tiles[i : i + BATCH]
            y = self.net(np.stack([x[:, a : a + TILE, c : c + TILE] for a, c in chunk]))
            for (a, c), yi in zip(chunk, y, strict=True):
                out[:, a : a + TILE, c : c + TILE] += yi * self.taper
                norm[a : a + TILE, c : c + TILE] += self.taper
        return (out / norm)[:, t : hp - b, left : wp - right]

    def masks(self, flows: np.ndarray) -> np.ndarray:
        """Label map `[H, W]` int64 (`1 .. K`) of the flows `[3, H, W]` (`dy, dx`, cell-probability logit)."""
        p: Params = self.ctx.params
        dp, prob = flows[:2], flows[2]
        sel = prob > p.cellprob_threshold
        yx = np.argwhere(sel)
        if len(yx) == 0:
            return np.zeros(sel.shape, np.int64)
        m = host.cluster(follow(dp * sel / np.float32(5.0), yx), yx, sel.shape)
        return host.clean(m, dp, p)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """Cell instances of `[1, 3, H, W]` RGB in `[0, 1]`."""
        f = self.flows(image)
        return host.instances(self.masks(f), f[2], score_threshold)


RUNNERS = {"portable_mlx": MlxPortable}
