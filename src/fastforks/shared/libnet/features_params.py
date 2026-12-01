"""The options of the timm feature runners (torch-free, so the MLX array runner reads them)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Card `[params]` / variant `params` / `[options]`."""

    library: str  # "timm"
    arch: str  # `timm.create_model` name with the pretrained tag
    fp16_accumulate: bool  # portable: cuBLAS fp16 accumulation in the GEMMs (option)
    fp32_accumulate: bool  # kernels: every GEMM through cuBLAS with fp32 accumulation (option)
    stream: bool = False
