"""C-FoundationStereo-S disparity-transformer kernels (`cfs_kernels.cu`), launched through the driver API.

A layer's weights travel as a by-value kernel parameter (10 KB of floats), as in `mvsanywhere`.
"""

from __future__ import annotations

from pathlib import Path

from fastforks._core.kernels import cubin_library

_C = 28  # d_model
# by-value kernel parameter structs (checked by tests/test_kernels.py), as in cfs_kernels.cu; Qkv: w [3][28][28],
# b [3][28]; Post: wo [28][28], bo, g1, n1, w1 [28][28], b1, w2 [28][28], b2, g2, n2
STRUCTS = {"Qkv": "f" * (3 * _C * _C + 3 * _C), "Post": "f" * (3 * _C * _C + 7 * _C)}

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in cfs_kernels.cu)
SIGNATURES = {
    "tao_qkv": "plppp" + STRUCTS["Qkv"],
    "tao_post": "ppli" + STRUCTS["Post"],
}

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
