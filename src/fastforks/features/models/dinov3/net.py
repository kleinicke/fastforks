"""DINOv3 ViT in plain PyTorch, with the parameter names of the Hugging Face checkpoints (`DINOv3ViTModel`).

Same maths as `transformers` `DINOv3ViTModel` in eval: patch 16 conv, then [cls, 4 registers, patches] (no absolute
position embedding); pre-norm blocks with LayerScale; attention with RoPE on the q / k of the patch tokens only (theta
100, patch centres in [-1, 1], `rotate_half`); GELU MLP, or the gated SiLU MLP (ViT-H+); final LayerNorm.

fp16 range: the residual stream of ViT-L / H+ reaches 1e5 (> 65504; HF in fp16 gives NaN), ViT-B 1.5e4. `stream_scale`
divides the whole stream by a power of two through the embedding and LayerScale weights (LayerNorm eps / scale^2):
exact up to the eps rounding, no extra op at run time. `hidden_states` are multiplied back.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.tracing import in_onnx_export

from .config import CONFIGS, PATCH, REGISTERS, Config, rope_table_host  # noqa: F401 - re-exported (callers import them from here)

if TYPE_CHECKING:
    from collections.abc import Callable

_ROPE_SIZES = 8  # fixed: cache policy, RoPE tables kept (one per patch grid)


class _Embeddings(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.empty(1, 1, c))
        self.mask_token = nn.Parameter(torch.empty(1, 1, c))  # pre-training only (kept: strict loading)
        self.register_tokens = nn.Parameter(torch.empty(1, REGISTERS, c))
        self.patch_embeddings = nn.Conv2d(3, c, PATCH, PATCH)


class _Attention(nn.Module):
    def __init__(self, c: int, *, key_bias: bool) -> None:
        super().__init__()
        self.q_proj, self.k_proj = nn.Linear(c, c), nn.Linear(c, c, bias=key_bias)
        self.v_proj, self.o_proj = nn.Linear(c, c), nn.Linear(c, c)


class _Scale(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(torch.empty(c))


class _Mlp(nn.Module):
    def __init__(self, c: int, hidden: int, *, gated: bool) -> None:
        super().__init__()
        self.up_proj, self.down_proj = nn.Linear(c, hidden), nn.Linear(hidden, c)
        self.gate_proj = nn.Linear(c, hidden) if gated else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "gate_up_weight"):  # packed (`pack`): one GEMM, its halves gate / up
            w, b = cast("torch.Tensor", self.gate_up_weight), cast("torch.Tensor", self.gate_up_bias)
            g, u = F.linear(x, w, b).chunk(2, -1)
            return self.down_proj(F.silu(g) * u)
        if self.gate_proj is not None:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(F.gelu(self.up_proj(x)))


class _Layer(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        c = cfg.hidden_size
        self.norm1, self.norm2 = nn.LayerNorm(c, eps=cfg.eps), nn.LayerNorm(c, eps=cfg.eps)
        self.attention = _Attention(c, key_bias=cfg.key_bias)
        self.layer_scale1, self.layer_scale2 = _Scale(c), _Scale(c)
        self.mlp = _Mlp(c, cfg.intermediate_size, gated=cfg.gated)

    def forward(self, x: torch.Tensor, operation: Callable, *args: Any) -> torch.Tensor:  # noqa: ANN401 - portable and fused block signatures
        """Call the selected transformer operation with this block's currently bound weights."""
        return operation(self, x, *args)


def rope_table(  # noqa: PLR0913, PLR0917 - the grid, the head and the checkpoint's periods
    h: int, w: int, head_dim: int, theta: float, device: torch.device, periods: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 `(cos, sin)` `[h * w, head_dim]` of an `h x w` patch grid, as HF `DINOv3ViTRopePositionEmbedding` (eval).

    `periods` `[head_dim / 4]` replaces the ones `theta` gives, for a checkpoint that stores its own.
    """
    ch = torch.arange(0.5, h, dtype=torch.float32, device=device) / h
    cw = torch.arange(0.5, w, dtype=torch.float32, device=device) / w
    coords = 2.0 * torch.stack(torch.meshgrid(ch, cw, indexing="ij"), -1).flatten(0, 1) - 1.0
    ang = 2 * math.pi * coords[:, :, None]
    if periods is None:
        ang = ang * (1 / theta ** torch.arange(0, 1, 4 / head_dim, dtype=torch.float32, device=device))
    else:
        ang = ang / periods.to(device, torch.float32)
    ang = ang.flatten(1, 2).tile(2)
    return ang.cos(), ang.sin()


def rope_padded(  # noqa: PLR0913, PLR0917 - the grid, the head and the checkpoint's periods
    h: int, w: int, head_dim: int, theta: float, device: torch.device, periods: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 `(cos, sin')` `[1 + REGISTERS + h * w, head_dim]` for `x * cos + roll(x, head_dim / 2) * sin'`.

    HF's `x * cos + rotate_half(x) * sin` with `rotate_half(x) = [-x2, x1]` and the tiled table `sin = [s, s]` equals
    `x * cos + [x2, x1] * [-s, s]`: `sin'` is the sign-flipped first half. The prefix tokens (cls, registers) take no
    RoPE: their rows are `cos = 1`, `sin' = 0` (exact in every dtype), so the whole q / k rotates in three ops.
    """
    cos, sin = rope_table(h, w, head_dim, theta, device, periods)
    sin[:, : head_dim // 2].neg_()
    pre = 1 + REGISTERS
    return torch.cat([cos.new_ones(pre, head_dim), cos]), torch.cat([sin.new_zeros(pre, head_dim), sin])


class DINOv3ViT(nn.Module):
    """`forward(x)`: normalised `[B, 3, H, W]` (multiples of 16) -> `last_hidden_state`; `run` also hidden states."""

    def __init__(self, cfg: Config) -> None:
        """Uninitialised network (load a checkpoint with `load`)."""
        super().__init__()
        self.cfg = cfg
        if cfg.images:
            self.embeddings = _Embeddings(cfg.hidden_size)
        self.layer = nn.ModuleList(_Layer(cfg) for _ in range(cfg.num_layers))
        self.norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.eps)
        self.stream_scale = 1.0
        self.periods: torch.Tensor | None = None  # RoPE periods of a checkpoint that stores its own (`rope_table`)
        self._rope: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def load(
        self,
        sd: dict[str, torch.Tensor],
        stream_scale: float = 1.0,
        what: str = "DINOv3 checkpoint",
        dtype: torch.dtype | None = None,
    ) -> DINOv3ViT:
        """Assign the HF state dict strictly in `dtype`, folding `stream_scale` (a power of two) into the stream.

        The fold runs before the cast; `dtype` defaults to the network's.

        Raises:
            WeightsError: The state dict does not fit (names `what` and the first keys).
        """
        s = float(stream_scale)
        if s != 1.0:
            folded = ("embeddings.cls_token", "embeddings.register_tokens", "embeddings.patch_embeddings.")
            sd = {k: v / s if k.startswith(folded) or k.endswith(".lambda1") else v for k, v in sd.items()}
            for m in self.modules():
                if isinstance(m, nn.LayerNorm):
                    m.eps = self.cfg.eps / s**2
        load_strict(self, sd, what, assign=True, dtype=dtype)
        self.stream_scale = s
        return self

    def blocks(self) -> list[_Layer]:
        """The transformer blocks (typed view of `layer`)."""
        return [cast("_Layer", b) for b in self.layer]

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """`[cls, registers, patches]` (HF `hidden_states[0]`, divided by the stream scale)."""
        e = self.embeddings
        p = e.patch_embeddings(x).flatten(2).transpose(1, 2)
        b = p.shape[0]
        return torch.cat([e.cls_token.expand(b, -1, -1), e.register_tokens.expand(b, -1, -1), p], 1)

    def pack(self) -> DINOv3ViT:
        """Merge q / k / v into one `[3C, C]` GEMM (zero k bias) and gate / up (ViT-H+) into one `[2 hidden, C]` GEMM.

        Fewer launches, the input read once; the merged weights are buffers (`qkv_weight`, `gate_up_weight`, ...).
        """
        for blk in self.blocks():
            a = blk.attention
            w = torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).detach()
            k = torch.zeros_like(a.q_proj.bias) if a.k_proj.bias is None else a.k_proj.bias
            b = torch.cat([a.q_proj.bias, k, a.v_proj.bias]).detach()
            a.register_buffer("qkv_weight", w, persistent=False)
            a.register_buffer("qkv_bias", b, persistent=False)
            del a.q_proj, a.k_proj, a.v_proj
            m = blk.mlp
            if m.gate_proj is not None:
                m.register_buffer("gate_up_weight", torch.cat([m.gate_proj.weight, m.up_proj.weight]).detach())
                m.register_buffer("gate_up_bias", torch.cat([m.gate_proj.bias, m.up_proj.bias]).detach())
                del m.gate_proj, m.up_proj
                m.gate_proj = None
        return self

    def attention(self, blk: _Layer, y: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """RoPE SDPA attention + output projection of the normed `y`; its temporaries are freed on return."""
        b, n, c = y.shape
        h = self.cfg.num_heads
        d = c // h
        a = blk.attention
        if hasattr(a, "qkv_weight"):
            w, bias = cast("torch.Tensor", a.qkv_weight), cast("torch.Tensor", a.qkv_bias)
            qkv = F.linear(y, w, bias).view(b, n, 3, h, d).permute(2, 0, 3, 1, 4)
        else:
            qkv = torch.stack([p(y).view(b, n, h, d).transpose(1, 2) for p in (a.q_proj, a.k_proj, a.v_proj)])
        cos, sin = rope  # padded tables (`rope_padded`): RoPE in place on q and k together
        qk = qkv[:2]
        rolled = qk.roll(d // 2, -1)  # before the in-place scale: `[x2, x1]` of the unscaled q / k
        if in_onnx_export():  # out of place: no in-place op on a view in the graph
            qk = torch.addcmul(qk * cos, rolled, sin)
        else:
            qk.mul_(cos).addcmul_(rolled, sin)
        q, k = qk.unbind(0)
        return a.o_proj(F.scaled_dot_product_attention(q, k, qkv[2]).transpose(1, 2).reshape(b, n, c))

    def block(self, blk: _Layer, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """One pre-norm block (SDPA attention); `rope` = padded `(cos, sin')` in the dtype of `x`."""
        if in_onnx_export():  # ONNX addcmul promotes to fp32: plain ops for the export
            x = x + self.attention(blk, blk.norm1(x), rope) * blk.layer_scale1.lambda1
            return x + blk.mlp(blk.norm2(x)) * blk.layer_scale2.lambda1
        x = torch.addcmul(x, self.attention(blk, blk.norm1(x), rope), blk.layer_scale1.lambda1)
        return torch.addcmul(x, blk.mlp(blk.norm2(x)), blk.layer_scale2.lambda1)

    def rope(self, h: int, w: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Padded `(cos, sin')` of an `h x w` grid in `dtype`; in inference mode the last `_ROPE_SIZES` are kept."""
        cache = not torch.compiler.is_compiling() and torch.is_inference_mode_enabled()  # not in traces / autograd
        key = (h, w, dtype, device)
        if cache and key in self._rope:
            return self._rope[key]
        cfg = self.cfg
        cos, sin = rope_padded(h, w, cfg.hidden_size // cfg.num_heads, cfg.rope_theta, device, self.periods)
        cs = cos.to(dtype), sin.to(dtype)
        if cache:
            if len(self._rope) >= _ROPE_SIZES:
                del self._rope[next(iter(self._rope))]
            self._rope[key] = cs
        return cs

    def run(self, x: torch.Tensor, layers: tuple[int, ...] = ()) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return the final state and the requested unnormalised states stacked in FP32."""
        t = self.tokens(x)
        rope = self.rope(x.shape[-2] // PATCH, x.shape[-1] // PATCH, t.dtype, x.device)
        hs = t.new_empty((t.shape[0], len(layers), *t.shape[1:]), dtype=torch.float32) if layers else None
        index = 0
        if hs is not None and 0 in layers:
            hs[:, index].copy_(t).mul_(self.stream_scale)
            index += 1
        for i, blk in enumerate(self.layer, 1):
            t = blk(t, self.block, rope)
            if hs is not None and i in layers:
                # Restore the original scale after the copy to FP32. Unscaled ViT-L and H+ can exceed FP16.
                hs[:, index].copy_(t).mul_(self.stream_scale)
                index += 1
        return self.norm(t), hs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`last_hidden_state` `[B, 5 + h * w, C]`."""
        return self.run(x)[0]
