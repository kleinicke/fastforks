"""MHR rig for SAM 3D Body: the float64 skeleton in one kernel (with its skin matrices) and gather-based skinning."""

from pathlib import Path

from fastforks._core.kernels import cubin_library

SIGNATURES = {"skeleton": "ppppppppii", "skin": "ppppppiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
