"""IGEV-family kernels: geometry / correlation lookups, pooling / interpolation, instance-norm statistics.

`igev_kernels.cu`; the correlation lookup of DEFOM-Stereo (`defom_lookup`) lives here too.
"""

from __future__ import annotations

from pathlib import Path

from fastforks._core.kernels import cubin_library

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in igev_kernels.cu)
SIGNATURES = {
    "geo_lookup": "piipiippli",
    "pool2x_into": "piiippiiii",
    "interp_into": "piiippiiii",
    "defom_lookup": "pipipipipilii",
    "in_stats8": "plip",
    "in_finish": "ppiliifpp",
}

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
