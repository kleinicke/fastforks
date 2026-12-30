"""MoGe-3 sparse-refiner kernels (`sparse_conv.cu`): submanifold 3x3x3 conv, neighbour tables, pooling, LN + SiLU."""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in sparse_conv.cu)
SIGNATURES = {
    "subm_conv_n32": "ppppppppiiiiii",
    "subm_conv_n64": "ppppppppiiiiii",
    "subm_conv_n64s3": "ppppppppiiiiii",
    "subm_conv_n128": "ppppppppiiiiii",
    "subm_mma_n128": "ppppppppiiiiii",
    "grid_nbr": "pppiii",
    "sparse_nbr": "ppppiiii",
    "ln_silu": "ppppiif",
    "pool_mean": "ppppli",
    "unpool_add": "pppli",
}

# AMD GPUs (sparse_conv.hip.cu): the convs with weights [C_out, 27, C_in], for C_out % 64 == 0 and % 32 == 0
AMD = {64: "gather_n64", 32: "gather_n32"}
if torch.version.hip:
    SIGNATURES |= dict.fromkeys(AMD.values(), SIGNATURES["subm_conv_n32"])

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
