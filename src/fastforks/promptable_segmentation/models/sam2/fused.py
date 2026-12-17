"""Kernels-mode SAM 2 image encoder on the `dpt_fused` kernels (GEMMs moved to fused-epilogue kernels).

Same maths as upstream `Hiera.forward` + the image path of the neck (`fast.neck`), fp16 weights and activations:

- patch embedding: the 7 x 7 stride-4 conv in PyTorch (channels-last fp16), plus the precomputed position embedding
- blocks: LayerNorm as `sr_norm` rows (fp32 statistics); windowed blocks write norm1 straight into the padded windows
  and un-partition + add the residual + norm2 in one `window_norm` pass (bit-equal to the separate ops); qkv + bias,
  proj + bias (+ the residual for global blocks), mlp fc1 + bias + GELU (erf), fc2 + bias + residual as fused GEMMs
  with fp16 accumulation; the stage-change blocks' shortcut projection as a GEMM, its 2 x 2 max pooling and the query
  pooling in PyTorch; attention through `flash_hacc` at the native head dims (tiny / small 96, base-plus 56, large 72;
  1024: 0.7 - 3.5 ms faster than SDPA), else SDPA (flash)
- neck: the four 1 x 1 maps as GEMMs (bias in the epilogue), the top-down sum in float32

Anything else (another block layout) raises `BackendUnavailableError` (no PyTorch fallback; `auto` uses portable).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError
from fastforks.kernels import flash_hacc, sr_norm, window_norm
from fastforks.kernels.dpt_fused import ACT_GELU
from fastforks.shared.sam2.net.backbone_utils import window_partition, window_unpartition

from .fast import Neck, neck, pos_embed

if TYPE_CHECKING:
    from fastforks.kernels.dpt_fused import DptFused

_Ln = tuple[torch.Tensor, torch.Tensor, float]
FUSE_ADD_LN = True  # windowed blocks on `window_norm` (bit-equal; False: separate ops)
_Lin = tuple[torch.Tensor, torch.Tensor]


def _half(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.detach().half().contiguous().to(device)


def _lin(m: torch.nn.Linear, device: torch.device) -> _Lin:
    return _half(m.weight, device), _half(m.bias, device)


def _f32(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    return t.detach().float().contiguous().to(device)


def _pool(x: torch.Tensor) -> torch.Tensor:
    """2 x 2 stride-2 max pooling of a channels-last `[B, H, W, C]` map (upstream `do_pool`, floor).

    One reduction over the strided view: no layout copy of a strided input (the pooled query), no pooling indices.
    """
    h, w = x.shape[1] // 2, x.shape[2] // 2
    return x[:, : 2 * h, : 2 * w].unflatten(2, (w, 2)).unflatten(1, (h, 2)).amax((2, 4))


def _ln(x: torch.Tensor, n: _Ln) -> torch.Tensor:
    """Channel LayerNorm (fp32 statistics) as `sr_norm` rows: PyTorch's row kernel is slow at Hiera's widths."""
    return sr_norm.layer_norm(x, *n)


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
        if not (sr_norm.supported(int(blk.dim)) and sr_norm.supported(int(blk.dim_out))):
            msg = f"sr_norm SAM 2: unsupported LayerNorm width {blk.dim} / {blk.dim_out}"
            raise BackendUnavailableError(msg)
        self.ws, self.heads, self.pooled, self.dim_out = (
            int(blk.window_size),
            int(a.num_heads),
            pooled,
            int(blk.dim_out),
        )
        self.n1 = (_f32(blk.norm1.weight, device), _f32(blk.norm1.bias, device), float(blk.norm1.eps))
        self.n2 = (_f32(blk.norm2.weight, device), _f32(blk.norm2.bias, device), float(blk.norm2.eps))
        # flash_hacc at the SAM 2.1 head dims (tiny / small 96, base-plus 56, large 72), SDPA otherwise
        self.flash = device.type == "cuda" and self.dim_out // self.heads in flash_hacc.NATIVE_DIMS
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
        # Orin (integrated): SDPA beats flash_hacc from 128 keys (stage-3 window 196 0.34 vs 0.44 ms, global 4096 2.6 vs
        # 3.4); flash_hacc stays faster on the small windows (16 ... 64 keys)
        integrated = device.type == "cuda" and torch.cuda.get_device_properties(device).is_integrated
        self.sdpa_from = 128 if integrated else None
        sr_norm.load(device)
        window_norm.load(device)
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
        # flash_hacc's [B, H, N, d] output is laid out [B, N, H, d]: the reshape below is a view
        flash = b.flash and (self.sdpa_from is None or kk.shape[-2] < self.sdpa_from)
        o = flash_hacc.attention(q, kk, v, tiles=1) if flash else F.scaled_dot_product_attention(q, kk, v)
        return o.transpose(1, 2).reshape(bw, h, w, co)

    def _block(self, b: _Block, x: torch.Tensor) -> torch.Tensor:
        k = self.k
        co = b.dim_out
        fuse = FUSE_ADD_LN and b.ws > 0
        if fuse and not b.pooled:  # norm1 written straight into the zero-padded windows
            y, shortcut = window_norm.layer_norm_windows(x, b.n1, b.ws), x
        else:
            y = _ln(x, b.n1)
            shortcut = x if b.short is None else _pool(k.gemm(y, *b.short)).contiguous()
            if b.ws:
                y, _ = window_partition(y, b.ws)
        h, w = shortcut.shape[1:3]
        if b.ws:
            o = k.gemm(self._attention(b, y), *b.proj)
            ws = b.ws // 2 if b.pooled else b.ws
            if fuse and o.shape == window_norm.windows_shape(shortcut, ws):  # un-partition + residual + norm2
                x, normed = window_norm.add_layer_norm(shortcut, o, b.n2, window=ws)
            else:
                pad_hw = (h + (ws - h % ws) % ws, w + (ws - w % ws) % ws)
                x = shortcut + window_unpartition(o, ws, pad_hw, (h, w))
                normed = _ln(x, b.n2)
        else:
            x = k.gemm(self._attention(b, y), *b.proj, res=shortcut)
            normed = _ln(x, b.n2)
        rows = x.view(-1, co)
        hid = k.gemm(normed.view(-1, co), *b.fc1, act=ACT_GELU)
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
