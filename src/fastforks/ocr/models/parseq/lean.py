"""PARSeq's encoder and greedy decoding with fewer launches (CUDA, both runners: eager early stop and the graph).

Same math as `PARSeq._autoregressive` (and `forward` with one refinement), reordered:

- The query stream of step `i` starts from the fixed position query `pos_queries[i]`, so its LayerNorm, the
  self-attention query projection and the residual base (`query + out_proj.bias`) are tables computed once.
- Content row `r` (the key / value of the self-attention) depends only on its position and its token, so
  `in_proj(norm_c(content))` is a `[26, 96, 2C]` table (row 0: begin token only) and a step gathers its context rows
  instead of embedding, normalising and projecting the whole context again.
- The AR row of the causal mask is all visible, so no mask is built or applied.
- Residual add + LayerNorm pairs (encoder blocks, decoder layer) go through `add_ln`: plain PyTorch in `portable`,
  one `window_norm` pass in `kernels` (fp16; same fp16 sum, fp32 statistics).

Output: `memory`, the token ids `tgt` `[B, 26]` (begin token first) and the refinement's context length.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from .net import MAX_LENGTH, Block, DecoderLayer, PARSeq

AddLN = Callable[[torch.Tensor, torch.Tensor, nn.LayerNorm], tuple[torch.Tensor, torch.Tensor]]


def torch_add_ln(x: torch.Tensor, r: torch.Tensor, norm: nn.LayerNorm) -> tuple[torch.Tensor, torch.Tensor]:
    """`s = x + r` and `norm(s)`."""
    s = x + r
    return s, norm(s)


def window_norm_add_ln() -> AddLN:
    """`torch_add_ln` on the published `window_norm` kernel for fp16 CUDA tokens (fp32 affine copies cached)."""
    from fastforks.kernels import window_norm  # noqa: PLC0415 - CUDA library, kernels mode only

    affine: dict[int, tuple[torch.Tensor, torch.Tensor, float]] = {}

    def add_ln(x: torch.Tensor, r: torch.Tensor, norm: nn.LayerNorm) -> tuple[torch.Tensor, torch.Tensor]:
        c = x.shape[-1]
        if (
            x.dtype != torch.float16
            or not x.is_cuda
            or not window_norm.supported(c)
            or not (x.is_contiguous() and r.is_contiguous())
        ):
            return torch_add_ln(x, r, norm)
        p = affine.get(id(norm))
        if p is None:
            p = affine[id(norm)] = (norm.weight.float().contiguous(), norm.bias.float().contiguous(), norm.eps)
        shape = x.shape
        s, y = window_norm.add_layer_norm(x.reshape(1, 1, -1, c), r.reshape(1, 1, -1, c), p)
        return s.view(shape), y.view(shape)

    return add_ln


class LeanDecoding:
    """Encoder + AR decoding of a loaded `PARSeq` (eval, fixed weights); the tables follow the weights' dtype."""

    def __init__(self, net: PARSeq, add_ln: AddLN = torch_add_ln) -> None:
        """Precompute the position and token tables (`[26, 96, 2C]` keys / values, ~3.8 MB fp16 at dim 384)."""
        self.net, self.add_ln = net, add_ln
        self.layer = dl = cast("DecoderLayer", net.decoder.layers[0])
        sa = dl.self_attn
        c = net.pos_queries.shape[-1]
        self.heads = sa.num_heads
        steps = MAX_LENGTH + 1
        with torch.no_grad():
            pos = net.pos_queries[0, :steps]
            self.q_self = F.linear(dl.norm_q(pos), sa.in_proj_weight[:c], sa.in_proj_bias[:c])  # [26, C]
            self.base = pos + sa.out_proj.bias  # [26, C]: query + self-attention output bias
            classes = net.bos  # 95: end + 94 characters (the ids argmax can produce)
            emb = net.text_embed(torch.arange(classes + 1, device=pos.device))  # [96, C], row 95 = begin
            content = pos[: steps - 1, None] + emb[None, :classes]  # rows 1..25: position r-1 + token
            content = torch.cat((torch.zeros_like(content[:1]), content), 0)  # [26, 95, C]
            content = torch.cat((content, torch.zeros_like(content[:, :1])), 1)  # [26, 96, C]
            content[0, classes] = emb[classes]  # row 0: the begin token, no position
            kv = F.linear(dl.norm_c(content), sa.in_proj_weight[c:], sa.in_proj_bias[c:])
            self.kv = kv.contiguous()  # [26, 96, 2C]
            self.rows = torch.arange(steps, device=pos.device)
            mask = torch.triu(torch.ones(steps, steps, dtype=torch.bool, device=pos.device), 1)
            self.cloze = net._cloze_mask(mask)  # noqa: SLF001 - the refinement's mask

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """`net.encoder(images)` with each residual add fused into the following LayerNorm."""
        enc = self.net.encoder
        tokens = enc.patch_embed(images)  # a transposed view of the conv output
        x = torch.add(tokens, enc.pos_embed, out=tokens.new_empty(tokens.shape))  # contiguous for the fused pairs
        blocks = cast("list[Block]", list(enc.blocks))
        h = blocks[0].norm1(x)
        for k, blk in enumerate(blocks):
            x, h = self.add_ln(x, blk.attn(h), blk.norm2)
            x, h = self.add_ln(x, blk.mlp(h), blocks[k + 1].norm1 if k + 1 < len(blocks) else enc.norm)
        return h

    def __call__(self, images: torch.Tensor, *, stop: bool) -> tuple[torch.Tensor, torch.Tensor, int]:
        """`memory`, the greedy token ids `[B, 26]` and the context length the refinement reads.

        As `_autoregressive`: `stop` ends the loop once every sequence has an end token (a host sync per step); the
        context is the begin token and the tokens of all steps but the last one run.
        """
        net = self.net
        dl, dec = self.layer, net.decoder
        memory = self.encode(images)
        b, c, h = images.shape[0], memory.shape[-1], self.heads
        d = c // h
        steps = MAX_LENGTH + 1
        k_mem, v_mem = (t.view(b, -1, h, d).transpose(1, 2) for t in dl.memory_kv(memory))
        w_out = dl.self_attn.out_proj.weight.t()
        ca = dl.cross_attn
        tgt = torch.full((b, steps), net.pad, dtype=torch.long, device=images.device)
        tgt[:, 0] = net.bos
        for i in range(steps - 1):  # the last step's prediction is never used (no token after it)
            j = i + 1
            kv = self.kv[self.rows[:j], tgt[:, :j]]  # [B, j, 2C]: the context rows' keys and values
            k = kv[..., :c].view(b, j, h, d).transpose(1, 2)
            v = kv[..., c:].view(b, j, h, d).transpose(1, 2)
            q = self.q_self[i].view(1, h, 1, d).expand(b, h, 1, d)
            o = F.scaled_dot_product_attention(q, k, v).reshape(b, c)
            x = torch.addmm(self.base[i], o, w_out)  # query + out_proj(o)
            q2 = F.linear(dl.norm1(x), ca.in_proj_weight[:c], ca.in_proj_bias[:c]).view(b, h, 1, d)
            o2 = F.scaled_dot_product_attention(q2, k_mem, v_mem).reshape(b, c)
            x, n2 = self.add_ln(x, ca.out_proj(o2), dl.norm2)
            _, y = self.add_ln(x, dl.linear2(F.gelu(dl.linear1(n2))), dec.norm)
            tgt[:, j] = net.head(y).argmax(-1)
            if stop and bool((tgt == net.eos).any(-1).all()):
                return memory, tgt, j
        return memory, tgt, steps

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """`net(images)` (greedy decoding with early stop, one refinement pass): logits `[B, 26, classes]`."""
        net = self.net
        memory, tgt, n = self(images, stop=True)
        steps = MAX_LENGTH + 1
        queries = net.pos_queries[:, :steps].expand(images.shape[0], -1, -1)
        return net._refine(tgt[:, :n], memory, queries, self.cloze)  # noqa: SLF001 - PARSeq split path
