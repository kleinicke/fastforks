"""FoundationStereo kernels (`fs_kernels.cu`): geometry volume and lookups, resizes into slices, EdgeNeXt blocks."""

from __future__ import annotations

from pathlib import Path

from fastforks._core.kernels import cubin_library

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in fs_kernels.cu)
SIGNATURES = {
    "patch_dw": "piiipppiiiiii",
    "geo_lookup_hwd": "piipiipplii",
    "pool2x_into": "piiippiiii",
    "interp_into": "piiippiiii",
    "mlp_gelu_res": "ppppppppl",
    "bilerp2_nhwc": "piiiipiii",
    "build_vol_hwd": "piiiippp",
    "trilerp4_add": "piiiipiiiii",
}

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
