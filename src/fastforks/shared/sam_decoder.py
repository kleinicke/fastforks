"""Segment Anything's mask decoder on our kernels: the two-way transformer and the upscaling in float16.

For the decoders of `sam_prompt` and `sam2` behind small image encoders: every shortcut and activation is in the pass of
the GEMM before it, the image tokens stay rows (channels-last) from the transformer to the masks, and the position table
of the image is made once. SAM, SAM-HQ and EfficientViT-SAM XL use it for calls of many prompts only (`fused_copy`): a
few prompts are 3 to 8 % of their time, and float32 has a third of the error. The transformer of SAM and SAM-HQ stays in
float32: its queries reach 700, where float16 has steps of 0.5, and half of the masks moved by more than 2 %.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import GELU, linear
from fastforks.kernels import cudnn_hacc

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor, nn


def _fc(m: nn.Linear, x: Tensor, res: Tensor | None = None, act: int = 0) -> Tensor:
    return linear(x, m.weight, m.bias, res, act=act, every=True, exact=True)


def _attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """SDPA. Float32 rows: the few tokens' queries by matmul, the queries of all image tokens in float16."""
    if q.dtype != torch.float32:
        return F.scaled_dot_product_attention(q, k, v)
    if q.shape[2] > k.shape[2]:
        return F.scaled_dot_product_attention(q.half(), k.half(), v.half()).float()
    return torch.softmax((q * q.shape[-1] ** -0.5) @ k.mT, -1) @ v


def _attend(m: Any, q: Tensor, k: Tensor, v: Tensor, skip: Tensor | None) -> Tensor:  # noqa: ANN401 - an `Attention`
    """`m(q, k, v) (+ skip)`."""
    rows = _fc(m.q_proj, q), _fc(m.k_proj, k), _fc(m.v_proj, v)
    q, k, v = (t.unflatten(-1, (m.num_heads, -1)).transpose(1, 2) for t in rows)
    return _fc(m.out_proj, _attention(q, k, v).transpose(1, 2).flatten(2), skip)


def _transformer(m: Any, image: Tensor, image_pe: Tensor, tokens: Tensor) -> tuple[Tensor, Tensor]:  # noqa: ANN401
    """`TwoWayTransformer.forward` in its weights' dtype; the tokens in their dtype, the image tokens float16 rows."""
    dtype = m.norm_final_attn.weight.dtype
    # one position table for every prompt (SAM 2 passes it expanded)
    keys, at = (t.permute(0, 2, 3, 1).flatten(1, 2).to(dtype) for t in (image, image_pe[:1]))
    x = pos = tokens.to(dtype)
    for layer in m.layers:
        first, last = layer.mlp.layers if hasattr(layer.mlp, "layers") else (layer.mlp.lin1, layer.mlp.lin2)
        first_pe = not layer.skip_first_layer_pe  # upstream: without it no shortcut either
        q = x + pos if first_pe else x
        x = layer.norm1(_attend(layer.self_attn, q, q, x, x if first_pe else None))
        placed = keys + at
        x = layer.norm2(_attend(layer.cross_attn_token_to_image, x + pos, placed, keys, x))
        x = layer.norm3(_fc(last, _fc(first, x, act=cudnn_hacc.act_code(layer.mlp.act)), x))
        keys = layer.norm4(_attend(layer.cross_attn_image_to_token, placed, x + pos, x, keys))
    x = m.norm_final_attn(_attend(m.final_attn_token_to_image, x + pos, keys + at, keys, x))
    return x.to(tokens.dtype), keys.half()


def channel_norm(m: Any, x: Tensor) -> Tensor:  # noqa: ANN401
    """`LayerNorm2d.forward` as one norm of the rows of a channels-last map."""
    return F.layer_norm(x.permute(0, 2, 3, 1), m.weight.shape, m.weight, m.bias, m.eps).permute(0, 3, 1, 2)


def _upscale(m: Any, x: Tensor, features: Sequence[Tensor] | None = None) -> Tensor:  # noqa: ANN401
    """The `output_upscaling` layers of `[P, C, H, W]` (+ SAM 2's high-resolution maps), channels-last float32."""
    first, norm, _, last, _ = m
    s0, s1 = (t.expand(len(x), -1, -1, -1) for t in features) if features else (None, None)
    y = F.gelu(channel_norm(norm, cudnn_hacc.module_deconv(first, x, res=s1)))
    return cudnn_hacc.module_deconv(last, y, res=s0, act=GELU).float()


def _dense_pe(m: Any) -> Tensor:  # noqa: ANN401 - a `PromptEncoder`
    return m.dense_pe


def fuse(prompts: Any, decoder: Any, dtype: torch.dtype = torch.float16) -> None:  # noqa: ANN401 - see below
    """Run the decoder's transformer (in `dtype`) and upscaling on the kernels, keep the position table of the image.

    `prompts`, `decoder`: a `PromptEncoder` and a `MaskDecoder` on their device.
    """
    with torch.inference_mode(False), torch.no_grad():
        prompts.register_buffer("dense_pe", prompts.get_dense_pe(), persistent=False)
    override(prompts, _dense_pe, "get_dense_pe")
    override(decoder.transformer.to(dtype), _transformer)
    up = decoder.output_upscaling
    if all(cudnn_hacc.fuse_deconv(m) for m in (up.half()[0], up[3])):
        override(up, _upscale)


def fused_copy(prompts: Any, decoder: Any, dtype: torch.dtype = torch.float16) -> Any:  # noqa: ANN401 - as `fuse`
    """A copy of `decoder` that runs as `fuse` makes it (10 to 20 MB), next to the original one."""
    with torch.inference_mode(False):  # it may be made by the first call that needs it
        out = copy.deepcopy(decoder)
        fuse(prompts, out, dtype)
    return out
