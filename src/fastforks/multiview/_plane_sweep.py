"""Memory-bounded plane-sweep correlation for multiview networks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.tracing import in_onnx_export
from fastforks.multiview._runner import invert

if TYPE_CHECKING:
    from collections.abc import Sequence

_MAP_BYTES = 64 * 1024**2  # working set of float32 dot products
_MAX_PIXELS = 4096  # `fused_costs`: score maps up to here,
_MIN_VIEWS = 4  # and from here on: two views have little work to amortize the launches


def use_cost_maps(feat: torch.Tensor, depths: int) -> bool:
    """Prefer a scalar map per query when it costs less than warping every channel for every depth."""
    _, channels, h, w = feat.shape
    if not feat.is_cuda or h * w > channels * depths or not torch.is_autocast_enabled("cuda"):
        return False
    return in_onnx_export() or not (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled())


def fused_costs(
    ref: torch.Tensor, targets: Sequence[torch.Tensor], k: torch.Tensor, poses: torch.Tensor, depth: torch.Tensor
) -> torch.Tensor:
    """The plane-sweep cost volume of `m` neighbours per view by `depthsplat_corr`, projected and summed in float32.

    Args:
        ref: Features `[V, C, h, w]`; read as float16, like the targets.
        targets: The features of each view's neighbour `0 .. m - 1`, each as `ref`.
        k: `[V, 3, 3]` intrinsics in feature pixels, the neighbours' too.
        poses: `[V, m, 4, 4]` from a view's camera frame to its neighbours'.
        depth: Candidates `[V, D, 1 or h * w]`.

    Returns:
        `[V, D, h, w]` float32, channels-last: the mean over the neighbours of `ref . warp(target) / sqrt(C)`
        (bilinear, zeros outside, pixel centres on whole numbers).
    """
    from fastforks.kernels import depthsplat_corr  # noqa: PLC0415 - kernels only

    v, c, h, w = ref.shape
    d, cl = depth.shape[1], torch.channels_last
    maps = v >= _MIN_VIEWS and h * w <= min(_MAX_PIXELS, c * d)
    maps = maps and not torch.backends.cuda.matmul.allow_fp16_accumulation  # then cuBLAS refuses a float32 output
    with torch.autocast("cuda", enabled=False):
        k, poses = k.float()[:, None], poses.float()
        cameras = k @ torch.cat((poses[..., :3, :3] @ invert(k), poses[..., :3, 3:]), -1)
        ref, depth = ref.to(torch.float16, memory_format=cl), depth.float().contiguous()
        out = torch.empty((v, d, h, w), dtype=torch.float32, device=ref.device, memory_format=cl)
        for i, target in enumerate(targets):
            at, features = cameras[:, i].contiguous(), target.to(torch.float16, memory_format=cl)
            depthsplat_corr.accumulate(ref, features, at, depth, out, i, len(targets), maps=maps)
    return out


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
    # Keep portable blocks unchanged. Different GEMM shapes can change cuBLAS reduction order.
    step = pixels if export else max(1, _MAP_BYTES // (4 * v * pixels))
    half = not export and feat.is_cuda and feat.dtype == other.dtype == torch.float16
    half = half and not torch.backends.cuda.matmul.allow_fp16_accumulation  # then cuBLAS refuses a float32 output
    with torch.autocast(feat.device.type, enabled=False):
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
