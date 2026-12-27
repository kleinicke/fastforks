"""Kernels-mode SAM 2 image encoder on the `dpt_fused` kernels (GEMMs moved to fused-epilogue kernels).

Same maths as upstream `Hiera.forward` + the image path of the neck (`fast.neck`), fp16 weights and activations:

- patch embedding: the 7 x 7 stride-4 conv in PyTorch (channels-last fp16), plus the precomputed position embedding
- blocks: windowed blocks write norm1 straight into the padded windows and un-partition + add the residual + norm2 in
  one `torch_ln` pass (bit-equal to the separate ops); qkv + bias,
  proj + bias (+ the residual for global blocks), mlp fc1 + bias + GELU (erf), fc2 + bias + residual as fused
  GEMMs; the stage-change blocks' shortcut projection as a GEMM, its 2 x 2 max pooling and the query
  pooling in PyTorch
- neck: the four 1 x 1 maps as GEMMs (bias in the epilogue), the top-down sum in float32

Anything else (another block layout) raises `BackendUnavailableError` (no PyTorch fallback; `auto` uses portable).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError
from fastforks.kernels import sam3_tracker, torch_ln
from fastforks.shared.sam2.net.backbone_utils import window_partition, window_unpartition
from fastforks.shared.spatial_rope import add_linear, memory_layers

from .fast import Neck, neck, pos_embed

if TYPE_CHECKING:
    from fastforks.kernels.dpt_fused import DptFused
    from fastforks.shared.sam2.net.memory_attention import MemoryAttention

_Ln = tuple[torch.Tensor, torch.Tensor, float]
_Lin = tuple[torch.Tensor, torch.Tensor]


def _half(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.detach().half().contiguous().to(device)


def _lin(m: torch.nn.Linear | torch.nn.LayerNorm, device: torch.device) -> _Lin:
    return _half(m.weight, device), _half(m.bias, device)


def _pool(x: torch.Tensor) -> torch.Tensor:
    """2 x 2 stride-2 max pooling of a channels-last `[B, H, W, C]` map (upstream `do_pool`, floor).

    One reduction over the strided view: no layout copy of a strided input (the pooled query), no pooling indices.
    """
    h, w = x.shape[1] // 2, x.shape[2] // 2
    return x[:, : 2 * h, : 2 * w].unflatten(2, (w, 2)).unflatten(1, (h, 2)).amax((2, 4))


class _Block:
    def __init__(self, blk: Any, device: torch.device) -> None:  # noqa: ANN401 - upstream MultiScaleBlock
        a, mlp = blk.attn, blk.mlp
        pooled = blk.q_stride is not None
        if (
            pooled != (blk.dim != blk.dim_out)
            or (pooled and tuple(blk.q_stride) != (2, 2))
            or len(mlp.layers) != 2  # noqa: PLR2004 - fc1, fc2
            or not isinstance(mlp.act, torch.nn.GELU)
            or mlp.act.approximate != "none"
        ):
            msg = "dpt_fused SAM 2: expected 2 x 2 query pooling exactly at the width changes and a GELU MLP"
            raise BackendUnavailableError(msg)  # mode="auto" falls back to portable
        self.ws, self.heads, self.pooled, self.dim_out = (
            int(blk.window_size),
            int(a.num_heads),
            pooled,
            int(blk.dim_out),
        )
        self.n1 = (*_lin(blk.norm1, device), float(blk.norm1.eps))
        self.n2 = (*_lin(blk.norm2, device), float(blk.norm2.eps))
        self.qkv, self.proj = _lin(a.qkv, device), _lin(a.proj, device)
        self.fc1, self.fc2 = _lin(mlp.layers[0], device), _lin(mlp.layers[1], device)
        self.short = _lin(blk.proj, device) if pooled else None


class FusedEncoder:
    """SAM 2 image encoder on dpt_fused: `[1, 3, S, S]` normalised float32 -> the `fast.neck` maps."""

    def __init__(self, image_encoder: Any, n: Neck, size: int, device: torch.device, k: DptFused) -> None:  # noqa: ANN401 - upstream ImageEncoder
        """Check and convert the encoder for `size x size` inputs (on the CPU), move it to `device`."""
        t = image_encoder.trunk
        conv = t.patch_embed.proj
        self.k, self.size = k, size
        torch_ln.load(device)
        self.pos = _half(pos_embed(t, size // int(conv.stride[0])), device)
        self.patch = conv.to(device, torch.float16).to(memory_format=torch.channels_last)
        self.stage_ends = set(t.stage_ends)
        self.blocks = [_Block(b, device) for b in t.blocks]
        self.neck = n.to(device, torch.float16)

    def _attention(self, b: _Block, y: torch.Tensor) -> torch.Tensor:
        """Normed (partitioned) `[B, h, w, C]` -> attention output before proj, `[B, h', w', C_out]` contiguous."""
        bw, h, w, c = y.shape
        co = b.dim_out
        qkv = self.k.gemm(y.reshape(-1, c), *b.qkv).view(bw, h * w, 3, b.heads, co // b.heads)
        q, kk, v = qkv.unbind(2)
        if b.pooled:
            q = _pool(q.reshape(bw, h, w, co))
            h, w = q.shape[1:3]
            q = q.reshape(bw, h * w, b.heads, co // b.heads)
        q, kk, v = q.transpose(1, 2), kk.transpose(1, 2), v.transpose(1, 2)
        return F.scaled_dot_product_attention(q, kk, v).transpose(1, 2).reshape(bw, h, w, co)

    def _block(self, b: _Block, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        co = b.dim_out
        if b.ws and not b.pooled:  # norm1 written straight into the zero-padded windows
            y, shortcut = torch_ln.layer_norm_windows(x, b.n1, b.ws), x
        else:
            y = F.layer_norm(x, x.shape[-1:], *b.n1)
            shortcut = x if b.short is None else _pool(k.gemm(y, *b.short)).contiguous()
            if b.ws:
                y, _ = window_partition(y, b.ws)
        h, w = shortcut.shape[1:3]
        if b.ws:
            o = k.gemm(self._attention(b, y), *b.proj)
            ws = b.ws // 2 if b.pooled else b.ws
            if o.shape == torch_ln.windows_shape(shortcut, ws):  # un-partition + residual + norm2
                x, normed = torch_ln.add_layer_norm(shortcut, o, b.n2, window=ws)
            else:
                pad_hw = (h + (ws - h % ws) % ws, w + (ws - w % ws) % ws)
                x = shortcut + window_unpartition(o, ws, pad_hw, (h, w))
                normed = F.layer_norm(x, x.shape[-1:], *b.n2)
        else:
            x = k.gemm(self._attention(b, y), *b.proj, res=shortcut)
            normed = F.layer_norm(x, x.shape[-1:], *b.n2)
        rows = x.view(-1, co)
        hid = k.gemm(normed.view(-1, co), *b.fc1, act="gelu")
        return k.gemm(hid, *b.fc2, res=rows, out=rows).view(x.shape)

    def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode one normalised `[1, 3, S, S]` image."""
        if x.shape != (1, 3, self.size, self.size):
            msg = f"dpt_fused SAM 2: expected a [1, 3, {self.size}, {self.size}] input, got {tuple(x.shape)}"
            raise ValueError(msg)
        with torch.autocast("cuda", enabled=False):
            p = self.patch(x.half().contiguous(memory_format=torch.channels_last)).permute(0, 2, 3, 1)
            h = (p + self.pos).contiguous()
            feats = []
            for i, b in enumerate(self.blocks):
                h = self._block(b, h)
                if i in self.stage_ends:
                    feats.append(h)
            return neck(self.neck, feats, self._linear)

    def _linear(self, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.k.gemm(x, w, b)


def rotation(phase: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine and sine `[1, tokens, 2 * pairs]` of a complex phase table `[tokens, pairs]`, for `sam3_tracker`."""
    cos, sin = (t.repeat_interleave(2, -1)[None].contiguous() for t in (phase.real, phase.imag))
    return cos, sin


def rotated_attention(  # noqa: PLR0913, PLR0917 - the upstream arguments and the residual
    layer: Any,  # noqa: ANN401 - a `RoPEAttention` with its `rotation` as `rope`
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_k_exclude_rope: int = 0,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """`video.memory_attention` (one head, plus `residual`) on our kernels, the fresh projections rotated in place."""
    q = sam3_tracker.rotate_(layer.q_proj(q), layer.rope, q.shape[1])
    k = sam3_tracker.rotate_(layer.k_proj(k), layer.rope, k.shape[1] - num_k_exclude_rope)
    return add_linear(layer.out_proj, sam3_tracker.attend(q, k, layer.v_proj(v)), residual)


def memory_attention_layers(  # noqa: PLR0913, PLR0917 - the upstream arguments
    net: MemoryAttention,
    curr: torch.Tensor,
    memory: torch.Tensor,
    curr_pos: torch.Tensor,
    memory_pos: torch.Tensor,
    num_obj_ptr_tokens: int = 0,
) -> torch.Tensor:
    """`MemoryAttention.forward` of the released configurations: `memory_layers`, sequence first in and out."""
    layers: Any = net.layers
    parts = ((m.norm1, m.self_attn, m.norm2, m.cross_attn_image, m.norm3, m.linear1, m.linear2) for m in layers)
    x = (curr + 0.1 * curr_pos).transpose(0, 1).contiguous()
    x = memory_layers(x, memory.transpose(0, 1), memory_pos.transpose(0, 1), parts, pointers=num_obj_ptr_tokens)
    return net.norm(x).transpose(0, 1)
