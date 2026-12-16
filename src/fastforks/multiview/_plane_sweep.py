"""Memory-bounded plane-sweep correlation for the portable multiview networks."""

from __future__ import annotations

import torch

from fastforks._core.tracing import in_onnx_export

_MAP_BYTES = 64 * 1024**2  # working set of float32 dot products


def use_cost_maps(feat: torch.Tensor, depths: int) -> bool:
    """Prefer a scalar map per query when it costs less than warping every channel for every depth."""
    _, channels, h, w = feat.shape
    if not feat.is_cuda or h * w > channels * depths or not torch.is_autocast_enabled("cuda"):
        return False
    return in_onnx_export() or not (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled())


def sample_costs(feat: torch.Tensor, other: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample dot products instead of forming a warped [V, C, D, H, W] feature volume.

    For a fixed query pixel the reference vector is constant across the four source pixels in
    the interpolation. Dot it with the source map once, then interpolate one scalar per depth.
    The input grid [V, D, H*W, 2] already includes the camera projection and its original rounding.
    """
    v, _, h, w = feat.shape
    depths, pixels = grid.shape[1], h * w
    export = in_onnx_export()
    # TensorRT schedules all blocks together. One matmul avoids a chain of slice writes in its graph.
    step = pixels if export else max(1, _MAP_BYTES // (4 * v * pixels))
    with torch.autocast(feat.device.type, enabled=False):
        q, k = feat.flatten(2).transpose(1, 2), other.flatten(2)
        half = not export and q.is_cuda and q.dtype == k.dtype == torch.float16
        if not half:
            q, k = q.float(), k.float()
        points = grid.float().transpose(1, 2).contiguous()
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
