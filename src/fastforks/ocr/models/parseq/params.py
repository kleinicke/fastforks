"""PARSeq variant parameters and charset (torch-free: the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

CHARSET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
IMAGE = (32, 128)


@dataclass(frozen=True)
class Params:
    """Card `[params]`.

    Attributes:
        dim: Embedding width (384 base, 192 tiny).
        enc_heads: Encoder attention heads.
        dec_heads: Decoder attention heads.
        cuda_graphs: Option: replay the full 26-step decoding from a CUDA graph on CUDA (speed only).
    """

    dim: int
    enc_heads: int
    dec_heads: int
    cuda_graphs: bool
