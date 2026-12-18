"""RAFT optical-flow kernels (`raft_flow_kernels.cu`).

Normalization, the correlation lookup without a volume, GRU gates, the flow head output and the upsampling (RAFT);
the depthwise conv + LayerNorm of SEA-RAFT's ConvNeXt blocks; the one-level lookup of NeuFlow v2 and MegaFlow;
the 1024-channel lookup of MEMFOF.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core.kernels import cubin_library, linear

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from fastforks._core.kernels import CubinModule

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in raft_flow_kernels.cu)
SIGNATURES = {
    "prep_image": "ppl",
    "in_stats_partial": "pliip",
    "in_stats_final": "piilifp",
    "in_apply": "ppppplii",
    "affine_act": "pipipipppilii",
    "avgpool2": "piipiii",
    "corr_lookup_c256_r4": "pppppiippif",
    "corr_lookup_c128_r3": "pppppiippif",
    "corr_lookup_c1024_r4": "pppppiippif",
    "corr_tile_c256_r4": "pppppiippif",
    "corr_tile_c1024_r4": "pppppiippif",
    "corr_tile_c128_r3": "pppppiippif",
    "corr_lookup_flowformer": "ppiipp",
    "corr_lookup_c128_r4_l1": "ppiippif",
    "corr_tile_c128_r4_l1": "ppiippif",
    "init_coords": "pil",
    "write_flow": "pilppii",
    "convflow1": "piipppi",
    "gru_zr": "pipppili",
    "gru_update": "pppipipli",
    "flow_head_out_256": "piippp",
    "flow_head_out_128": "piippp",
    "upsample_convex": "ppiip",
    "upsample_bilinear": "piip",
    "dwconv7_ln_384": "piiippppfp",
    "bias_res_relu8": "ppplii",
}

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

# fixed: corr_tile's two cp.async stages of [32 query + 256 window] rows x 40 fp16 (CORR_TILE_* in the .cu)
CORR_TILE_SMEM = 2 * (32 + 256) * 40 * 2


# The eight-channel load pays for its launch around two million half values on the RTX 5060 Ti.
_POOL_ELEMENTS = 1 << 21


def pool2x(x: torch.Tensor) -> torch.Tensor:
    """Average adjacent 2x2 blocks in a BCHW feature map, dropping incomplete rows and columns."""
    n, c, h, w = x.shape
    # The kernel reads one HWC image. Even heights can stack all images in the row dimension.
    # An odd last row must be discarded separately in each image.
    separate = n > 1 and h % 2 != 0
    if (
        x.numel() < _POOL_ELEMENTS * (n if separate else 1)
        or not x.is_cuda
        or x.dtype != torch.float16
        or c % 8
        or min(h, w) < 2  # noqa: PLR2004 - one complete pooling window
        or not x.is_contiguous(memory_format=torch.channels_last)
        or x.data_ptr() % 16
    ):
        return torch.nn.functional.avg_pool2d(x, 2)
    y = torch.empty((n, c, h // 2, w // 2), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    k = load(x.device)
    if separate:
        grid = linear(y[0].numel() // 8)
        for i in range(n):
            k.launch("avgpool2", *grid, x[i], h, w, y[i], h // 2, w // 2, c)
    else:
        k.launch("avgpool2", *linear(y.numel() // 8), x, n * h, w, y, n * (h // 2), w // 2, c)
    return y


def feature_pyramid(x: torch.Tensor, levels: int) -> list[torch.Tensor]:
    """Build only the fp16 channels-last levels read by the correlation lookup."""
    pyramid = [x.to(dtype=torch.float16, memory_format=torch.channels_last)]
    for _ in range(levels - 1):
        pyramid.append(pool2x(pyramid[-1]))
    return pyramid


def corr_lookup(  # noqa: PLR0913, PLR0917 - the kernels' own arguments
    k: CubinModule,
    kernel: str,
    f1: torch.Tensor,
    pyr: Iterable[torch.Tensor],
    h: int,
    w: int,
    coords: torch.Tensor,
    out: torch.Tensor,
    ostride: int,
    scale: float,
) -> None:
    """Launch a window lookup of one item (fp16 HWC features, fp32 `[h, w, 2]` coords) with its grid.

    `corr_tile_c{256,1024}_r4`, `corr_tile_c128_r3`: 8 x 4 pixels per block share each level's window rows as one
    tensor-core GEMM (fp32 accumulation), falling back per level to one warp per pixel when the windows spread over more
    than 256 positions; 3.5-4.5x faster than `corr_lookup_*` on smooth flow (RTX 5060 Ti), equal up to fp32 summation
    order.
    `corr_lookup_*`: one warp per pixel.
    """
    if kernel.startswith("corr_tile"):
        grid, smem = (-(-w // 8), -(-h // 4), 1), CORR_TILE_SMEM
    else:
        grid, smem = (-(-h * w // 8), 1, 1), 0
    k.launch(kernel, grid, (256, 1, 1), f1, *pyr, h, w, coords, out, ostride, scale, smem=smem)


def single_level_lookup(
    k: CubinModule, left: torch.Tensor, right: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Bind the radius-four, 128-channel lookup for NeuFlow v2 and MegaFlow.

    Keep one pixel grid per feature pair. Each refinement adds the current flow
    directly in the kernel's XY layout. Older builds export the warp lookup only.
    Both implementations return the same x-offset-major window layout.
    """
    a, b = (x.half().permute(0, 2, 3, 1).contiguous() for x in (left, right))
    batch, h, w, channels = a.shape
    if channels != 128 or a.shape != b.shape:  # noqa: PLR2004 - fixed kernel operands
        msg = "Single-level lookup requires matching 128-channel features"
        raise ValueError(msg)
    side = 9 * 9
    scale = 1 / math.sqrt(channels)
    kernel = "corr_tile_c128_r4_l1" if "corr_tile_c128_r4_l1" in k.symbols else "corr_lookup_c128_r4_l1"
    ys = torch.arange(h, device=a.device, dtype=torch.float32)
    xs = torch.arange(w, device=a.device, dtype=torch.float32)
    grid = torch.stack((xs.expand(h, w), ys[:, None].expand(h, w)), -1)

    def lookup(flow: torch.Tensor) -> torch.Tensor:
        coords = (grid + flow.permute(0, 2, 3, 1)).contiguous()
        out = a.new_empty((batch, h, w, side))
        for i in range(batch):
            corr_lookup(k, kernel, a[i], (b[i],), h, w, coords[i], out[i], side, scale)
        return out.permute(0, 3, 1, 2)

    return lookup


def bias_res_relu_(
    x: torch.Tensor, bias: torch.Tensor | None = None, res: torch.Tensor | None = None, *, relu: bool = True
) -> torch.Tensor:
    """In place `[relu]((x + bias) + res)` on a channels-last (or contiguous) fp16 map, one pass.

    `bias` is a dense `[C]` fp16 vector, `res` has the layout of `x`; the adds round to fp16 one after the other, as the
    separate ops do. Inputs the kernel does not take run PyTorch's ops.
    """
    c = x.shape[1]
    aligned = x.data_ptr() % 16 == 0 and (res is None or res.data_ptr() % 16 == 0)
    if (
        not x.is_cuda
        or x.dtype != torch.float16
        or c % 8
        or not aligned
        or not x.is_contiguous(memory_format=torch.channels_last)
        or (res is not None and (res.dtype != x.dtype or res.shape != x.shape or res.stride() != x.stride()))
        or (
            bias is not None
            and (bias.dtype != x.dtype or bias.shape != (c,) or not bias.is_contiguous() or bias.data_ptr() % 16)
        )
    ):
        if bias is not None:
            x.add_(bias.view(1, -1, *([1] * (x.dim() - 2))))
        if res is not None:
            x.add_(res)
        return torch.relu_(x) if relu else x
    n8 = x.numel() // 8
    load(x.device).launch("bias_res_relu8", *linear(n8), x, bias, res, n8, c // 8, int(relu))
    return x
