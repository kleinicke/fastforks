"""RAFT optical-flow kernels (`raft_flow_kernels.cu`).

Normalization, the correlation lookup without a volume, GRU gates, the flow head output and the upsampling (RAFT);
the depthwise conv + LayerNorm of SEA-RAFT's ConvNeXt blocks; the one-level lookup of NeuFlow v2; the 1024-channel
lookup of MEMFOF.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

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
    "corr_lookup_flowformer": "ppiipp",
    "corr_lookup_c128_r4_l1": "ppiippif",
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
