"""Memory-bounded plane-sweep correlation for multiview networks."""

from __future__ import annotations

from contextlib import nullcontext

import torch

from fastforks._core.half import fp32_accumulate
from fastforks._core.tracing import in_onnx_export

_MAP_BYTES = 64 * 1024**2  # working set of float32 dot products

# On the RTX 5060 Ti, 16 MiB tiles cut eight-view MVSplat correlation from 22 ms to 19 ms.
_TILE_BYTES = 16 * 1024**2
_MAX_PIXELS = 4096
_MIN_VIEWS = 4


def use_cost_maps(feat: torch.Tensor, depths: int, *, fused: bool = False) -> bool:
    """Prefer a scalar map per query when it costs less than warping every channel for every depth."""
    views, channels, h, w = feat.shape
    if not feat.is_cuda or h * w > channels * depths or not torch.is_autocast_enabled("cuda"):
        return False
    # Against a fused warp and reduction the crossover is earlier than against grid_sample.
    # A two-view sweep has little work to amortize the extra launches.
    if fused and (views < _MIN_VIEWS or h * w > _MAX_PIXELS):
        return False
    return in_onnx_export() or not (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled())


def sample_costs(
    feat: torch.Tensor, other: torch.Tensor, grid: torch.Tensor, *, fast_tiles: bool = False
) -> torch.Tensor:
    """Bilinearly sample dot products instead of forming a warped [V, C, D, H, W] feature volume.

    For a fixed query pixel the reference vector is constant across the four source pixels in
    the interpolation. Dot it with the source map once, then interpolate one scalar per depth.
    The input grid [V, D, H*W, 2] already includes the camera projection and its original rounding.
    """
    v, _, h, w = feat.shape
    depths, pixels = grid.shape[1], h * w
    export = in_onnx_export()
    # TensorRT schedules all blocks together. One matmul avoids a chain of slice writes in its graph.
    # Keep portable blocks unchanged. Different GEMM shapes can change cuBLAS reduction order.
    budget = _TILE_BYTES if fast_tiles else _MAP_BYTES
    step = pixels if export else max(1, budget // (4 * v * pixels))
    if fast_tiles and not export and step >= 64:  # noqa: PLR2004 - aligned rows per cuBLAS tile
        step = step // 64 * 64
    half = not export and feat.is_cuda and feat.dtype == other.dtype == torch.float16
    # cuBLAS rejects a float output under allow_fp16_accumulation. Scope this to the dot
    # products so that projecting the next camera keeps the network's original precision.
    with torch.autocast(feat.device.type, enabled=False), fp32_accumulate() if half else nullcontext():
        q, k = feat.flatten(2).transpose(1, 2), other.flatten(2)
        if not half:
            q, k = q.float(), k.float()
        # Convert and transpose in one pass. Keep the explicit cast in the exported graph.
        points = (
            grid.float().transpose(1, 2).contiguous()
            if export
            else grid.transpose(1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)
        )
        parts = []
        for start in range(0, pixels, step):
            query = q[:, start : start + step]
            costs = torch.bmm(query, k, out_dtype=torch.float32) if half else torch.bmm(query, k)
            coords = points[:, start : start + step].reshape(-1, depths, 1, 2)
            # One map per query can exceed cuDNN's batch limit. Use the native bilinear, zero-padding op.
            y = torch.grid_sampler_2d(
                costs.view(-1, 1, h, w), coords, interpolation_mode=0, padding_mode=0, align_corners=True
            )
            parts.append(y.reshape(v, -1, depths))
            del costs
        return torch.cat(parts, 1).transpose(1, 2).reshape(v, depths, h, w)
