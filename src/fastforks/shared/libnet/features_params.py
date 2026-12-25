"""The options of the timm feature runners (torch-free, so the MLX array runner reads them)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` / variant `params` / `[options]`."""

    library: str  # "timm"
    arch: str  # `timm.create_model` name with the pretrained tag
    fp16_accumulate: bool  # portable: cuBLAS fp16 accumulation in the GEMMs (option)
    stream: bool = False
    input_size: int = 0  # the square a CLIP-type model was trained at, its default network input (0: the photo's size)
