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
    "add_relu8": "ppl",
}

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def add_relu_(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """`relu_(x + y)` for same-layout fp16 maps (eight channels per thread); other inputs take PyTorch's ops."""
    if (
        x.dtype != torch.float16
        or y.dtype != torch.float16
        or x.shape != y.shape
        or x.stride() != y.stride()
        or x.numel() % 8
        or x.data_ptr() % 16
        or y.data_ptr() % 16
        or not (x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last))
        or not x.is_cuda
    ):
        return torch.relu_(x.add_(y))
    n8 = x.numel() // 8
    load(x.device).launch("add_relu8", *linear(n8), x, y, n8)
    return x
