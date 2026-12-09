"""nnFoundation's load parameters and the CNN's plan (no torch: the MLX route reads them)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks.volume._plan import Norm, Plan

__all__ = ["Params", "res_enc_l"]


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`.

    Attributes:
        arch: `"cnn"` (ResEnc-L) or `"vit"` (Primus).
        stream: Stage CNN levels or ViT blocks from host memory on CUDA.
    """

    arch: str = "cnn"
    stream: bool = False


def res_enc_l() -> Plan:
    """The ResEnc-L encoder of nnssl's `ResEncL` (dynamic_network_architectures `ResidualEncoderUNet`)."""
    k3, s2 = (3, 3, 3), (2, 2, 2)
    return Plan(
        patch_size=(192, 192, 192),
        spacing=(1.0, 1.0, 1.0),
        norms=(Norm("ZScoreNormalization", use_mask=False),),
        features=(32, 64, 128, 256, 320, 320),
        kernel_sizes=(k3,) * 6,
        strides=((1, 1, 1), s2, s2, s2, s2, s2),
        n_conv_encoder=(1, 3, 4, 6, 6, 6),
        n_conv_decoder=(1, 1, 1, 1, 1),
        labels={},
        network="resenc",
    )
