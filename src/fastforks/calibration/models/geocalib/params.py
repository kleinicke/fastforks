"""GeoCalib parameters (torch-free: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card / variant `params`.

    Attributes:
        resize: Shorter side of the network input.
        edge: The network input is cropped to multiples of this.
        camera_model: The LM fit's camera model (`pinhole`, `simple_radial`).
        cuda_graphs: Option: kernels replays the network and the LM fit from a CUDA graph.
    """

    resize: int
    edge: int
    camera_model: str
    cuda_graphs: bool
