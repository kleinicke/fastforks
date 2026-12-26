"""Plane-sweep cost volumes of DepthSplat, ReSplat and MVSplat: projection, bilinear sampling and dot products."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {"plane_sweep": "pppppiiiiiifl", "sweep_maps": "ppppiiiiiiifl"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_MAP_BYTES = 16 * 1024**2  # score maps at once: RTX 5060 Ti, eight views, 22 ms with 64 MiB and 19 ms with 16


def _tensor(t: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype, *, channels_last: bool = False) -> None:
    form = torch.channels_last if channels_last else torch.contiguous_format
    if t.shape != shape or t.dtype != dtype or not t.is_cuda or not t.is_contiguous(memory_format=form):
        msg = f"depthsplat_corr: got {tuple(t.shape)} {t.dtype}, expected a packed CUDA {dtype} {shape}"
        raise ValueError(msg)


def accumulate(  # noqa: PLR0913, PLR0917 - cost volume, camera geometry and neighbour index
    ref: torch.Tensor,
    target: torch.Tensor,
    cameras: torch.Tensor,
    depth: torch.Tensor,
    volume: torch.Tensor,
    neighbor: int,
    neighbors: int,
    *,
    maps: bool = False,
) -> None:
    """Add one neighbour's share of `mean over neighbours of ref . warp(target) / sqrt(C)` to `volume`.

    Args:
        ref: Features `[V, C, h, w]`, float16, channels-last.
        target: The neighbour's features of each view, as `ref`.
        cameras: `K_j [R | t] K_i^-1` `[V, 3, 4]`: homogeneous pixel times depth -> pixel of the neighbour, float32.
        depth: Candidates `[V, D, 1]` or `[V, D, h * w]`, float32.
        volume: `[V, D, h, w]`, float32, channels-last; neighbour 0 overwrites it.
        neighbor: Index of this neighbour.
        neighbors: How many there are.
        maps: Interpolate in the maps of all dot products instead of the features: faster for small maps.
    """
    (v, c, h, w), d = ref.shape, depth.shape[1]
    _tensor(ref, (v, c, h, w), torch.float16, channels_last=True)
    _tensor(target, (v, c, h, w), torch.float16, channels_last=True)
    _tensor(cameras, (v, 3, 4), torch.float32)
    _tensor(depth, (v, d, 1 if depth.shape[2] == 1 else h * w), torch.float32)
    _tensor(volume, (v, d, h, w), torch.float32, channels_last=True)
    lib, pixels, scale = load(ref.device), h * w, 1 / (c**0.5 * neighbors)
    ends = d, int(depth.shape[2] > 1), int(neighbor == 0), scale
    if not maps:
        n = volume.numel()
        lib.launch("plane_sweep", *linear(n * 32), ref, target, cameras, depth, volume, c, h, w, *ends, n)
        return
    q, k = (t.permute(0, 2, 3, 1).reshape(v, pixels, c) for t in (ref, target))
    step = max(1, _MAP_BYTES // (4 * v * pixels))
    step = step // 64 * 64 or step  # whole tiles of cuBLAS
    with torch.autocast("cuda", enabled=False):
        for start in range(0, pixels, step):
            scores = torch.bmm(q[:, start : start + step], k.mT, out_dtype=torch.float32)
            rows = scores.shape[1]
            n = v * rows * d
            lib.launch("sweep_maps", *linear(n), scores, cameras, depth, volume, start, rows, h, w, *ends, n)
