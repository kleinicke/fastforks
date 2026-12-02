"""Perception Encoder on Apple MLX, NumPy in and out: imports no torch on a warm conversion cache."""

from fastforks.shared.libnet import features_mlx

from .params import Params


class MlxPortable(features_mlx.MlxPortable):
    """Apple MLX: the hand-written Eva (absolute table + 2D RoPE)."""

    Params = Params


RUNNERS = {"portable_mlx": MlxPortable}
