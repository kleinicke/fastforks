"""PARSeq: a ViT encoder over the `32 x 128` crop and a one-layer two-stream decoder (upstream `strhub.models.parseq`).

Same parameter names as the released checkpoints (`encoder.*` timm `VisionTransformer` without class token,
`decoder.layers.0.*` with `nn.MultiheadAttention`, `head`, `text_embed`, `pos_queries`). Inference only: greedy
autoregressive decoding, then `refine_iters` cloze refinement passes, as `PARSeq.forward` with `decode_ar=True`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.shared.activations import linear_gelu

PATCH = (4, 8)  # fixed: the released models' patch size
IMAGE = (32, 128)  # fixed: their input size
MAX_LENGTH = 25  # fixed: max_label_length


class Attention(nn.Module):
    """timm `Attention`: fused qkv projection, scaled dot-product attention, output projection."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    """timm `Mlp`: fc1, exact GELU, fc2."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(linear_gelu(self.fc1, x))


class Block(nn.Module):
    """timm pre-norm ViT block (LayerNorm eps 1e-6)."""

    def __init__(self, dim: int, heads: int, ratio: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    """timm `PatchEmbed`: a strided convolution, flattened to tokens."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, PATCH, PATCH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class Encoder(nn.Module):
    """ViT without class token; the output is every token after the final LayerNorm."""

    def __init__(self, dim: int, depth: int, heads: int, ratio: int) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, (IMAGE[0] // PATCH[0]) * (IMAGE[1] // PATCH[1]), dim))
        self.blocks = nn.ModuleList(Block(dim, heads, ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class DecoderLayer(nn.Module):
    """Upstream `DecoderLayer`: pre-LN two-stream (query / content) attention; only the query stream is needed here.

    The content stream is updated only by layers before the last; the released models have one layer.
    """

    def __init__(self, dim: int, heads: int, hidden: int) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.linear1 = nn.Linear(dim, hidden)
        self.linear2 = nn.Linear(hidden, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_c = nn.LayerNorm(dim)

    def memory_kv(self, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-attention keys and values of the image tokens: they do not change between decoding steps."""
        d = memory.shape[-1]
        k, v = F.linear(memory, self.cross_attn.in_proj_weight[d:], self.cross_attn.in_proj_bias[d:]).chunk(2, -1)
        return k, v

    def _cross(self, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """`cross_attn(x, memory, memory)` with the keys and values of `memory_kv` (same math, projected once)."""
        attn = self.cross_attn
        d, h = x.shape[-1], attn.num_heads
        q = F.linear(x, attn.in_proj_weight[:d], attn.in_proj_bias[:d])
        b, n = q.shape[:2]
        q, k, v = (t.view(b, -1, h, d // h).transpose(1, 2) for t in (q, *kv))
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        return attn.out_proj(o)

    def forward(
        self, query: torch.Tensor, content: torch.Tensor, memory: torch.Tensor, query_mask: torch.Tensor,
        padding: torch.Tensor | None, memory_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:  # fmt: skip
        kv = self.norm_c(content)
        x = (
            query
            + self.self_attn(
                self.norm_q(query), kv, kv, attn_mask=query_mask, key_padding_mask=padding, need_weights=False
            )[0]
        )
        if memory_kv is None:
            x = x + self.cross_attn(self.norm1(x), memory, memory, need_weights=False)[0]
        else:
            x = x + self._cross(self.norm1(x), memory_kv)
        return x + self.linear2(linear_gelu(self.linear1, self.norm2(x)))


class Decoder(nn.Module):
    """One `DecoderLayer` and the final LayerNorm."""

    def __init__(self, dim: int, heads: int, hidden: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(dim, heads, hidden)])
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, query: torch.Tensor, content: torch.Tensor, memory: torch.Tensor, query_mask: torch.Tensor,
        padding: torch.Tensor | None = None, memory_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:  # fmt: skip
        return self.norm(self.layers[0](query, content, memory, query_mask, padding, memory_kv))


class TokenEmbedding(nn.Module):
    """Token embedding scaled by `sqrt(dim)`."""

    def __init__(self, tokens: int, dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(tokens, dim)
        self.scale = math.sqrt(dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.scale * self.embedding(ids)


class PARSeq(nn.Module):
    """PARSeq for inference: `[B, 3, 32, 128]` in `[-1, 1]` -> logits `[B, 26, classes]`.

    Token ids: 0 = end of sequence, 1..94 the charset, 95 = begin, 96 = padding (`strhub.data.utils.Tokenizer`).
    """

    def __init__(self, dim: int, enc_heads: int, dec_heads: int, *, depth: int = 12, ratio: int = 4) -> None:
        super().__init__()
        classes = 95  # end of sequence + 94 characters (begin and padding are never predicted)
        self.encoder = Encoder(dim, depth, enc_heads, ratio)
        self.decoder = Decoder(dim, dec_heads, dim * ratio)
        self.head = nn.Linear(dim, classes)
        self.text_embed = TokenEmbedding(classes + 2, dim)
        self.pos_queries = nn.Parameter(torch.zeros(1, MAX_LENGTH + 1, dim))
        self.eos, self.bos, self.pad = 0, classes, classes + 1

    def _decode(
        self, tgt: torch.Tensor, memory: torch.Tensor, query: torch.Tensor, query_mask: torch.Tensor,
        padding: torch.Tensor | None = None, memory_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:  # fmt: skip
        null = self.text_embed(tgt[:, :1])
        content = torch.cat((null, self.pos_queries[:, : tgt.shape[1] - 1] + self.text_embed(tgt[:, 1:])), 1)
        return self.decoder(query, content, memory, query_mask, padding, memory_kv)

    def _autoregressive(
        self, images: torch.Tensor, *, stop: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Encode images and generate the AR context, optionally stopping when every sequence has an EOS."""
        b, steps = images.shape[0], MAX_LENGTH + 1
        memory = self.encoder(images)
        queries = self.pos_queries[:, :steps].expand(b, -1, -1)
        mask = torch.triu(torch.ones(steps, steps, dtype=torch.bool, device=images.device), 1)
        tgt = torch.full((b, steps), self.pad, dtype=torch.long, device=images.device)
        tgt[:, 0] = self.bos
        logits = []
        kv = self.decoder.layers[0].memory_kv(memory)
        for i in range(steps):
            j = i + 1  # one query at position i over the context up to it (the forward mask makes past outputs fixed)
            p = self.head(self._decode(tgt[:, :j], memory, queries[:, i:j], mask[i:j, :j], None, kv))
            logits.append(p)
            if j < steps:
                tgt[:, j] = p[:, 0].argmax(-1)
                if stop and bool((tgt == self.eos).any(-1).all()):
                    break
        return memory, queries, mask, tgt, logits

    @staticmethod
    def _cloze_mask(mask: torch.Tensor) -> torch.Tensor:
        """Keep the forward mask's next token masked, with the rest of the right context unmasked."""
        return mask & ~torch.triu(torch.ones_like(mask), 2)

    def _refine(
        self, context: torch.Tensor, memory: torch.Tensor, queries: torch.Tensor, cloze: torch.Tensor
    ) -> torch.Tensor:
        padding = (context == self.eos).int().cumsum(-1) > 0
        kv = self.decoder.layers[0].memory_kv(memory)
        return self.head(self._decode(context, memory, queries, cloze[:, : context.shape[1]], padding, kv))

    def forward(self, images: torch.Tensor, refine_iters: int = 1, *, stop: bool = True) -> torch.Tensor:
        """Greedy autoregressive decoding, then cloze refinement over the decoded context.

        Refinement queries all 26 positions. Export runs all 26 AR steps with `stop=False`; the longer masked
        context is mathematically equivalent but can round differently from the eager early-stop context.
        """
        memory, queries, mask, tgt, logits = self._autoregressive(images, stop=stop)
        out = torch.cat(logits, 1)
        cloze = self._cloze_mask(mask)
        bos = tgt[:, :1]
        for _ in range(refine_iters):
            tgt_in = torch.cat((bos, out[:, :-1].argmax(-1)), 1)
            out = self._refine(tgt_in, memory, queries, cloze)
        return out
