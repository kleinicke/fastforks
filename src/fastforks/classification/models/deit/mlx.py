"""The timm network on Apple MLX, NumPy in and out (`libnet.mlx_runner`): imports no torch."""

from __future__ import annotations

from fastforks.shared.libnet import mlx_runner

RUNNERS = {"portable_mlx": mlx_runner.Mlx}
