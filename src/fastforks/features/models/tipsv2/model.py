"""TIPSv2 image-encoder runners (google-deepmind/tips @ bf10a73, `pytorch/image_encoder.py`) on the vendored ViT.

Upstream's encoder is the DINOv2 ViT with one register token (its "second cls token"): image size 448 (32 x 32
position table), patch 14, LayerScale init 1.0, no block chunks, GELU MLP, position table resampled bilinearly
(antialiased, to the grid size) where DINOv2 resamples bicubically. The checkpoint (`model.safetensors` of the
Hugging Face repos) also holds the text encoder (`text_encoder.*`), which is not loaded.

Outputs follow the other feature families: `hidden_states[0]` = embeddings (patches + position, cls, register),
`hidden_states[i]` = output of block i (no norm), `last_hidden_state` = final LayerNorm of the last block's output
(upstream's first cls token, second cls token, patch tokens), `pooler_output` = its first cls token.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any
from unittest import mock

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import OptionsError
from fastforks.features.models.dinov2 import model as dinov2
from fastforks.shared.depth_anything_v2 import FastViT, vit_base, vit_large
from fastforks.shared.depth_anything_v2.net.dinov2 import DinoVisionTransformer

from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.features._runner import Context

_ARCHS: dict[str, Callable[..., Any]] = {"vitb": vit_base, "vitl": vit_large}


def _vit(p: Params) -> Any:  # noqa: ANN401 - vendored DinoVisionTransformer
    """Upstream's `run_image_encoder_inference.py` network (no weights)."""
    return _ARCHS[p.arch](
        img_size=448,
        patch_size=14,
        init_values=1.0,
        ffn_layer="mlp",
        block_chunks=0,
        num_register_tokens=1,
        interpolate_antialias=True,
        interpolate_offset=0.0,
    )


def _pos_embed(vit: Any, table: torch.Tensor, h0: int, w0: int) -> torch.Tensor:  # noqa: ANN401 - DINOv2 module
    """Upstream `interpolate_pos_encoding` of the fp32 `table` `[1, 1 + M * M, C]` for an `h0 x w0` grid (bilinear)."""
    n = table.shape[1] - 1
    m = int(math.sqrt(n))
    if n == h0 * w0 and h0 == w0:
        return table
    p = F.interpolate(  # upstream's (w0, h0) are (rows, columns)
        table[:, 1:].reshape(1, m, m, -1).permute(0, 3, 1, 2),
        size=(h0, w0),
        mode="bilinear",
        antialias=vit.interpolate_antialias,
    )
    return torch.cat([table[:, :1], p.permute(0, 2, 3, 1).flatten(1, 2)], 1)


def _interpolate_pos_encoding(self: Any, x: torch.Tensor, w: int, h: int) -> torch.Tensor:  # noqa: ANN401 - DINOv2 module
    """Replacement of the vendored method (same arguments: `w` / `h` = input rows / columns)."""
    ps = self.patch_size
    return _pos_embed(self, self.pos_embed.float(), w // ps, h // ps).to(x.dtype)


class _Vit(DinoVisionTransformer):
    """The vendored ViT with upstream's bilinear position interpolation."""

    interpolate_pos_encoding = _interpolate_pos_encoding


def _network(ctx: Context) -> Any:  # noqa: ANN401 - vendored DinoVisionTransformer
    if ctx.params.stream and ctx.device.type != "cuda":
        msg = "TIPSv2 block streaming requires CUDA"
        raise OptionsError(msg)
    # every tensor is assigned: built on the meta device (no allocation), without upstream's initialisation
    with torch.device("meta"), mock.patch.object(DinoVisionTransformer, "init_weights", return_value=None):
        vit = _vit(ctx.params)
    state = ctx.state_dict(strip="vision_encoder.")
    load_strict(vit, state, f"{ctx.variant.ref} checkpoint", unused=("text_encoder.",), assign=True)
    vit.__class__ = _Vit  # not a bound method on the instance: that reference cycle kept the GPU weights after `del`
    return vit.eval()


class _FastTips(FastViT):
    """`FastViT` with upstream's bilinear position interpolation."""

    def interpolate_pos(self, h0: int, w0: int) -> torch.Tensor:
        """The fp32 position table of an `h0 x w0` patch grid."""
        return _pos_embed(self.vit, self.pos_fp32.to(self.vit.pos_embed.device), h0, w0)


class Portable(dinov2.Portable):
    """Plain PyTorch, functional blocks with SDPA attention: float32 or fp16 weights / activations (fp32 positions)."""

    Params = Params
    network = staticmethod(_network)


class Kernels(dinov2.Kernels):
    """fastbb + dpt_fused: fp16 weights / activations, flash attention (the DINOv2 family's), fp16-accumulate GEMMs."""

    Params = Params
    network = staticmethod(_network)
    fast_vit = _FastTips


RUNNERS = {"portable": Portable, "kernels": Kernels}
