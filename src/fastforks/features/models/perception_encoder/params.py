"""Perception Encoder options, including CUDA weight streaming (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass

from fastforks.shared.libnet.features_params import Params as _Params


@dataclass(frozen=True)
class Params(_Params):
    """Perception Encoder options, including CUDA weight streaming."""

    stream: bool = False
