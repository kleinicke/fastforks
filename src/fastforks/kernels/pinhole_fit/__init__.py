"""The camera fits of AnyCalib and GeoCalib, in two launches per step: sums over the pixels, then the update.

PyTorch runs about 200 elementwise passes over the pixels' small Jacobians per step.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "pinhole_sums": "pppii",
    "pinhole_step": "ppiiiii",
    "perspective_init": "ppf",
    "perspective_sums": "ppppppii",
    "perspective_step": "ppiiiii",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_PIXELS, _ITEMS = 1024, 16  # of a block of `pinhole_sums`
_TERMS, _STATE = 10, 22  # of a block of `perspective_sums`; floats of a `Perspective`


def fit(rays: torch.Tensor, h: int, w: int, iters: int) -> torch.Tensor:
    """`(fx, fy, cx, cy)` `[B, 4]` of float32 unit rays `[B, h * w, 3]` through the pixel centres.

    The linear fit, then `iters` Gauss-Newton steps on the angular errors; the linear fit if they made it worse, NaN if
    it failed.
    """
    if rays.dtype is not torch.float32 or rays.shape[1:] != (h * w, 3) or not rays.numel():
        msg = f"Expected float32 rays [B, {h * w}, 3], got {rays.dtype} {tuple(rays.shape)}"
        raise ValueError(msg)
    b, blocks, launch = len(rays), -(-h * w // _PIXELS), load(rays.device).launch
    rays, cam, sums = rays.contiguous(), rays.new_empty((b, 9)), rays.new_empty((b, blocks, _ITEMS))
    for step in range(-1, iters + 1):
        launch("pinhole_sums", (blocks, b, 1), (256, 1, 1), rays, None if step < 0 else cam, sums, h, w)
        launch("pinhole_step", (b, 1, 1), (_ITEMS, 1, 1), sums, cam, blocks, h, w, step, iters)
    return cam[:, :4]


def fit_perspective(
    up: torch.Tensor,
    latitude: torch.Tensor,
    confidences: tuple[torch.Tensor, torch.Tensor],
    scales: torch.Tensor,
    steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Focal lengths `[B, 2]` (x, y) in pixels and gravity `[B, 3]`, both fp32, of fp16 perspective fields.

    Also the fit's last normal matrix by the two gravity parameters and the log focal length, its upper triangle
    `[B, 6]` in fp64, and d gravity / d its parameters `[B, 3, 2]`.

    `up` `[B, 2, h, w]`, `latitude` `[B, 1, h, w]` in radians, their `confidences` `[B, h, w]`; the ratio of the two
    fp32 `scales` is fx / fy. GeoCalib's Levenberg-Marquardt fit from a level camera, at most `steps` steps: once the
    cost stays the same, the launches left return at once.
    """
    b, _, h, w = up.shape
    fields = [t.reshape(b, h, w).contiguous() for t in (latitude, *confidences)]
    up = up.permute(0, 2, 3, 1).contiguous()
    half = all(t.dtype is torch.float16 for t in (up, *fields))
    if not half or up.shape[3] != 2 or not up.numel() or scales.shape != (2,) or scales.dtype is not torch.float32:  # noqa: PLR2004
        msg = f"Expected fp16 fields [B, 2, h, w] and fp32 scales [2], got {up.dtype} {(b, up.shape[3], h, w)}"
        raise ValueError(msg)
    blocks, launch = -(-h * w // _PIXELS), load(up.device).launch
    state = torch.empty((b, _STATE), device=up.device)
    sums = state.new_empty((b, blocks, _TERMS))
    launch("perspective_init", (b, 1, 1), (1, 1, 1), scales, state, 0.7 * max(h, w))
    for step in range(steps):
        launch("perspective_sums", (blocks, b, 1), (256, 1, 1), up, *fields, state, sums, h, w)
        launch("perspective_step", (1, 1, 1), (_TERMS, 1, 1), sums, state, b, blocks, h, w, step)
    return state[:, :2], state[:, 2:5], sums[..., :6].sum(1, dtype=torch.float64), state[:, 5:11].view(b, 3, 2)
