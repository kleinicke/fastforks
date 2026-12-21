"""LightGlue on many pairs per forward pass: the tokens of all pairs packed along one dimension.

Upstream matches one pair per forward (about 660 launches and two host syncs per layer for the adaptive depth and
width; launch bound at 2048 keypoints). Here both sides of all `B` pairs are one packed token sequence
`[m_0, n_0, m_1, n_1, ...]` (segment `2k + s` is side `s` of pair `k`), so every linear layer, LayerNorm, GELU and
the rotary encoding runs once per layer for all tokens. The residual stream is one buffer `[x | message]`, so the
feed-forward input needs no concatenation, and cross attention projects `to_qk` and `to_v` in one GEMM. The attention
is variable-length flash attention: self attention over each segment, cross attention of each segment over its
partner's (`cu_seqlens_k` = the partner's start, `seqused_k` = its length; no copy). The adaptive depth and width
keep upstream's per-pair semantics with one host sync per layer: a pair that stops at layer `i` leaves the packed
set and gets its assignment head `log_assignment[i]` there; pruning drops its tokens from the packed sequence.

`prepare(net, half=True)` (CUDA): the transformer's GEMMs take float16 inputs and weights with float32 accumulation,
on a float32 residual stream (with a float16 copy as the GEMM input); the attention runs on float16 as upstream's.
Without it the GEMMs are float32 as upstream's. Results agree with the per-pair forward up to float rounding.
`prepare(net, half=True, fused=True, hacc=True)` (kernels mode in float16): the GEMMs accumulate in float16 with their
biases in the epilogue (`vit_gemm`; the self attention's rotary encoding too) and the attention multiplies P V with
float16 accumulation (`flash_hacc.varlen`, float32 scores), on the same float32 residual stream.
"""

from __future__ import annotations

import functools
import itertools
import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.upload import device_tensor

from . import assignment
from .assignment import column_argmax, similarity
from .net.lightglue import TokenConfidence, rotate_half

if TYPE_CHECKING:
    from .net.lightglue import LightGlue

_HEAD_PAIRS = 4  # pairs per padded assignment head call (two dense float32 buffers per pair)
_FLASH_FLAGS = (0.0, False, False)  # varlen flash: dropout, causal, debug mask
_HEAD_DIM, _FFN_WIDTH = 64, 512  # `lightglue_ops`' shapes
_TOKEN_BYTES = 4096  # CUDA: pairs per packed forward while their tokens' layer working set fits in L2 at this size
_CHUNK = 256  # tokens per block of `lightglue_ops.adapt` and `compact`
_FLASH_TILES = 1  # `flash_hacc.varlen`: 64-row query tiles per block

Features = tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]  # upstream's `image0`, `image1` dicts
Match = tuple[torch.Tensor, torch.Tensor]  # `[S, 2]` keypoint index pairs, `[S]` scores


@functools.cache
def _half_gemm() -> bool:
    """Whether `torch.addmm` and `torch.mm` take `out_dtype` (float16 operands, float32 accumulation and output)."""
    return all("dtype" in op.overloads() for op in (torch.ops.aten.addmm, torch.ops.aten.mm))


@functools.cache
def _varlen_flash(device: torch.device) -> bool:
    """Whether varlen flash attention with `seqused_k` runs on `device` (CUDA build with flash, sm_80+)."""
    if device.type != "cuda" or not torch.backends.cuda.is_flash_attention_available():
        return False
    if torch.cuda.get_device_capability(device)[0] < 8:  # noqa: PLR2004 - flash attention needs Ampere or newer
        return False
    schema: Any = torch.ops.aten._flash_attention_forward.default._schema  # noqa: SLF001 - the varlen SDPA
    return any(a.name == "seqused_k" for a in schema.arguments)


@functools.cache
def _token_budget(device: torch.device) -> int | None:
    """Tokens per packed forward on CUDA; `None`: all pairs at once.

    Past the L2 cache, the memory-bound elementwise steps cost more than the saved launches (RTX 5060 Ti, 32 MB L2: 2
    pairs of 2048 + 2048 keypoints at a time, 6.7 ms per pair vs 7.7 ms for 20 at once).
    """
    if device.type != "cuda":
        return None
    return torch.cuda.get_device_properties(device).L2_cache_size // _TOKEN_BYTES


def _chunks(features: list[Features], active: list[int], budget: int | None) -> list[list[int]]:
    """`active` in order, split into runs of at most `budget` tokens (at least one pair each)."""
    if budget is None:
        return [active]
    out: list[list[int]] = [[]]
    used = 0
    for p in active:
        n = features[p][0]["keypoints"].shape[1] + features[p][1]["keypoints"].shape[1]
        if out[-1] and used + n > budget:
            out.append([])
            used = 0
        out[-1].append(p)
        used += n
    return out


@functools.cache
def _log_no_flash() -> None:
    logging.getLogger("fastforks").info(
        "LightGlue batched matching: this PyTorch build or GPU has no variable-length flash attention, so the packed "
        "pairs run one SDPA call per pair side"
    )


class _Layer:
    """One transformer layer's weights as GEMM operands (`[in, out]`; `hacc`: `vit_gemm`'s `[out, in]`, float16)."""

    def __init__(self, net: LightGlue, i: int, lay: Any, *, half: bool, hacc: bool) -> None:  # noqa: ANN401
        """Layer `i`'s operands; `lay` turns a weight into its GEMM operand."""
        layer: Any = net.transformers[i]
        s, c = layer.self_attn, layer.cross_attn
        dt = torch.half if half else torch.float32
        if hacc:  # float16 `[out, in]` weights, float16 biases (added in the GEMM's epilogue)
            lay, dt = (lambda w: w.detach().half().contiguous()), torch.half
            heads = net.conf.num_heads
            self.qkv_w, self.qkv_b = (lay(_rope_rows(t, heads)) for t in (s.Wqkv.weight, s.Wqkv.bias))
        else:
            self.qkv_w, self.qkv_b = lay(s.Wqkv.weight), s.Wqkv.bias.detach()  # float32 bias: float32 output
        self.out_w, self.out_b = lay(s.out_proj.weight), s.out_proj.bias.detach().to(dt)
        self.cx_w = lay(torch.cat([c.to_qk.weight, c.to_v.weight]))
        self.cx_b = torch.cat([c.to_qk.bias, c.to_v.bias]).detach().to(dt)
        self.to_w, self.to_b = lay(c.to_out.weight), c.to_out.bias.detach().to(dt)
        fb = torch.half if hacc else torch.float32  # FFN biases: of the float32 products, or the epilogue's float16
        self.ffn = [
            (lay(f[0].weight), f[0].bias.detach().to(fb), f[1], lay(f[3].weight), f[3].bias.detach().to(fb))
            for f in (s.ffn, c.ffn)
        ]
        # token confidence and matchability as one 2-column float32 GEMM (upstream's modules: `None`)
        self.tm: tuple[torch.Tensor, torch.Tensor] | None = None
        confidence: Any = net.token_confidence[i] if i < net.conf.n_layers - 1 else None  # none after the last layer
        if type(confidence) is TokenConfidence:
            token, match = confidence.token[0], cast("Any", net.log_assignment[i]).matchability
            w = torch.cat([token.weight, match.weight]).detach().t().contiguous()
            self.tm = (w, torch.cat([token.bias, match.bias]).detach())


class Weights:
    """LightGlue's weights laid out for the packed forward (`prepare`)."""

    def __init__(self, net: LightGlue, *, half: bool, fused: bool, hacc: bool = False) -> None:
        """`net`'s weights; `half`: float16 GEMM operands if CUDA and `addmm(out_dtype=)`; else see `prepare`."""
        cuda = net.posenc.Wr.weight.device.type == "cuda"
        self.half = half = half and cuda and _half_gemm()

        def lay(w: torch.Tensor) -> torch.Tensor:
            w = w.detach().t()
            if cuda:  # cuBLAS: a contiguous `[K, N]` operand is faster than the transposed view
                w = w.contiguous()
            return w.half() if half else w

        self.dim = net.conf.descriptor_dim
        self.heads = net.conf.num_heads
        proj: Any = net.input_proj  # Linear, or Identity when the descriptors have the transformer's width
        self.ip: tuple[torch.Tensor, torch.Tensor] | None = None
        if isinstance(proj, torch.nn.Linear):
            self.ip = (proj.bias.detach(), proj.weight.detach().t())
        self.wr = net.posenc.Wr.weight.detach()
        self.thresholds: list[float] = cast("torch.Tensor", net.confidence_thresholds).tolist()
        self.ops: Any = None  # `fastforks.kernels.lightglue_ops`
        self.gemm: Any = None  # `hacc`: the loaded `vit_gemm` library
        self.flash: Any = None  # `hacc`: `fastforks.kernels.flash_hacc`
        if fused and half and self.dim // self.heads == _HEAD_DIM and 2 * self.dim == _FFN_WIDTH:
            from fastforks.kernels import lightglue_ops  # noqa: PLC0415 - kernels mode only

            self.ops = lightglue_ops
            if hacc:
                from fastforks.kernels import flash_hacc, vit_gemm  # noqa: PLC0415 - kernels mode only

                self.gemm, self.flash = vit_gemm.load(net.posenc.Wr.weight.device), flash_hacc
        self.layers = [_Layer(net, i, lay, half=half, hacc=self.gemm is not None) for i in range(net.conf.n_layers)]


def prepare(net: LightGlue, *, half: bool = False, fused: bool = False, hacc: bool = False) -> Weights:
    """`net`'s weights for `match_many` (prepare once per network, after loading and moving it).

    `half`: float16 GEMM operands with float32 accumulation on CUDA when PyTorch has `addmm(out_dtype=)`; otherwise
    float32 as upstream. `fused` (with `half`, 64-wide heads, 256-wide descriptors): the rotary split, the FFN's
    LayerNorm + GELU and the residual add in `lightglue_ops` kernels, with the GEMM biases (`mm` instead of `addmm`;
    cuBLAS can pick another kernel for it, so results may differ in the last bits), and the early stop / pruning step
    in two (same bits). `hacc` (with `fused`): the transformer's GEMMs and attention with float16 accumulation
    (`vit_gemm`, `flash_hacc`; not the same bits, the float16 run dtype's path).
    """
    with torch.no_grad():
        return Weights(net, half=half, fused=fused, hacc=hacc)


def match_many(
    net: LightGlue, features: list[Features], weights: Weights | None = None
) -> list[dict[str, torch.Tensor]]:
    """Upstream's forward on many pairs at once: a dict with `matches` `[S, 2]` and `scores` `[S]` per pair.

    `features`: `(image0, image1)` feature dicts (`keypoints` `[1, M, 2]`, `descriptors` `[1, M, C]`, `image_size`
    `[1, 2]`) per pair, as upstream's `data`. Adaptive depth (`depth_confidence`) and width (`width_confidence`)
    decided per pair as upstream. On CUDA, the pairs go in runs that fit the L2 cache. `weights`: `prepare(net)`,
    else prepared on each call.
    """
    device = features[0][0]["keypoints"].device
    empty = (torch.empty((0, 2), dtype=torch.long, device=device), torch.empty(0, device=device))
    results: list[Match] = [empty] * len(features)
    active = [p for p, (f0, f1) in enumerate(features) if f0["keypoints"].shape[1] and f1["keypoints"].shape[1]]
    if active:
        with torch.no_grad():
            weights = weights or prepare(net)
            for chunk in _chunks(features, active, _token_budget(device)):
                _Packed(net, weights, features, chunk).run(results)
    return [{"matches": m, "scores": s} for m, s in results]


class _Packed:
    """The active pairs' tokens `[m_0, n_0, m_1, n_1, ...]`: residual stream, rotary encoding, keypoint index."""

    def __init__(self, net: LightGlue, w: Weights, features: list[Features], active: list[int]) -> None:
        """Pack the pairs `active` (positions in `features`) and project their descriptors."""
        self.net, self.w = net, w
        self.pairs = active  # positions in `features`
        feats = [features[p][s] for p in active for s in (0, 1)]
        lens = [f["keypoints"].shape[1] for f in feats]
        self.num_points = [m + n for m, n in zip(lens[::2], lens[1::2], strict=True)]  # stop rule: original sizes
        kpts = torch.cat([f["keypoints"][0] for f in feats])
        self.device = device = kpts.device
        self.cuda = device.type == "cuda"
        self.flash = _varlen_flash(device)
        if self.cuda and not self.flash:
            _log_no_flash()
        size = torch.cat([_image_size(f).to(kpts).reshape(1, 2).expand(n, 2) for f, n in zip(feats, lens, strict=True)])
        kpts = (kpts - size / 2) / (size.max(-1).values / 2)[:, None]  # upstream `normalize_keypoints`
        if net.conf.add_scale_ori:
            kpts = torch.cat([kpts, *(torch.cat([f[k][0] for f in feats])[:, None] for k in ("scales", "oris"))], 1)
        c = w.dim
        # half: float32 residual `x` [T, C] and its float16 copy | message `xh` [T, 2C]; else `x` = [x | message]
        self.x = kpts.new_empty(kpts.shape[0], c if w.half else 2 * c)
        desc = torch.cat([f["descriptors"][0] for f in feats]).float()
        if w.ip is None:
            self.x[:, :c] = desc
        else:
            torch.addmm(w.ip[0], desc, w.ip[1], out=self.x[:, :c])
        self.xh = None
        if w.half:
            self.xh = self.x.new_empty(kpts.shape[0], 2 * c, dtype=torch.half)
            self.xh[:, :c] = self.x
        projected = F.linear(kpts, w.wr)  # upstream `LearnableFourierPositionalEncoding`
        self.sin: torch.Tensor | None
        if w.gemm is not None:  # `vit_gemm`'s rotary table `[T, 2, 32]` (cos | sin), kept as `[T, 1, 64]`
            self.cos, self.sin = (
                torch.stack([projected.cos(), projected.sin()], 1).view(-1, 1, _HEAD_DIM),
                None,
            )
        else:
            self.cos = projected.cos().repeat_interleave(2, -1)[:, None]
            self.sin = projected.sin().repeat_interleave(2, -1)[:, None]
        self.pruning_th = net.pruning_min_kpts(device) if net.conf.width_confidence > 0 else None
        self._layout(lens)
        self.ind = torch.arange(kpts.shape[0], device=device) - self.cu[self.seg]  # keypoint index

    def _layout(self, lens: list[int], tail: list[int] | None = None) -> torch.Tensor:
        """Segment lengths `lens`: one upload of the attention layout, the pruned segments and `tail` (returned)."""
        s = len(lens)
        self.lens = lens
        self.offsets = offsets = list(itertools.accumulate(lens, initial=0))
        partner = [offsets[j ^ 1] for j in range(s)]
        used = [lens[j ^ 1] for j in range(s)]
        th = self.pruning_th
        self.big = [th is not None and n > th for n in lens]  # pruned after this layer (upstream `do_point_pruning`)
        self.chunks = -(-max(lens) // _CHUNK)
        own = lens if self.w.flash is not None else []  # `flash_hacc.varlen`'s self-attention key counts
        layout = device_tensor(
            offsets + partner + offsets[-1:] + used + self.big + own + (tail or []),
            device=self.device,
            dtype=torch.int32,
        )
        self.cu, self.cuk = layout[: s + 1], layout[s + 1 : 2 * s + 2]
        self.used, self.prune = layout[2 * s + 2 : 3 * s + 2], layout[3 * s + 2 : 4 * s + 2]
        self.own = layout[4 * s + 2 : 4 * s + 2 + len(own)]
        self._seg: torch.Tensor | None = None
        return layout[4 * s + 2 + len(own) :]

    @property
    def seg(self) -> torch.Tensor:
        """Each token's segment (made on first use: the `lightglue_ops` path needs none)."""
        if self._seg is None:
            s, t = len(self.lens), self.offsets[-1]
            self._seg = torch.arange(s, device=self.device).repeat_interleave(self.cu.diff(), output_size=t)
        return self._seg

    def run(self, results: list[Match]) -> None:
        """The transformer layers with per-pair early stop and pruning; every pair's head result into `results`."""
        n_layers = self.net.conf.n_layers
        for i, layer in enumerate(self.w.layers):
            self._self_block(layer)
            self._cross_block(layer)
            if i == n_layers - 1:  # no early stopping or adaptive width at the last layer
                self._head(i, list(range(len(self.pairs))), results)
            elif not self._adapt(i, layer, results):
                return

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, cross: bool) -> torch.Tensor:
        """Every segment's queries `[T, H, d]` over its own (self) or its partner's (cross) keys / values."""
        if self.flash:
            mx = max(self.lens)
            extra = {"seqused_k": self.used} if cross else {}
            cu_k = self.cuk if cross else self.cu
            flash = torch.ops.aten._flash_attention_forward  # noqa: SLF001 - the varlen SDPA (no public API)
            return flash(q, k, v, self.cu, cu_k, mx, mx, *_FLASH_FLAGS, **extra)[0]
        spans = list(itertools.pairwise(self.offsets))
        outs = []
        for j, (a, b) in enumerate(spans):
            c, d = spans[j ^ 1] if cross else (a, b)
            qi, ki, vi = (t.transpose(0, 1).contiguous() for t in (q[a:b], k[c:d], v[c:d]))
            outs.append(F.scaled_dot_product_attention(qi, ki, vi).transpose(0, 1))
        return torch.cat(outs)

    def _gemm_in(self) -> torch.Tensor:
        """The residual stream as a GEMM operand `[T, C]`."""
        c = self.w.dim
        return self.xh[:, :c] if self.xh is not None else self.x[:, :c]

    def _message(self, m: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> None:
        """The output projection of the attention `[T, C]` into the message half of the buffer."""
        c = self.w.dim
        if self.xh is not None:
            torch.addmm(bias, m, weight, out=self.xh[:, c:])
        else:
            torch.addmm(bias, m.float(), weight, out=self.x[:, c:])

    def _ffn(self, f: tuple[Any, ...]) -> None:
        """Upstream `x + ffn(cat([x, message]))` in place."""
        w1, b1, ln, w2, b2 = f
        c = self.w.dim
        ops, gemm = self.w.ops, self.w.gemm
        if gemm is not None:
            h = ops.ln_gelu(gemm.gemm(self.xh, w1, b1), None, ln.weight, ln.bias, ln.eps)
            ops.residual(self.x, gemm.gemm(h, w2, b2), None, self.xh)
        elif ops is not None and self.xh is not None:
            h = ops.ln_gelu(torch.mm(self.xh, w1, out_dtype=torch.float32), b1, ln.weight, ln.bias, ln.eps)
            ops.residual(self.x, torch.mm(h, w2, out_dtype=torch.float32), b2, self.xh)
        elif self.xh is not None:
            h = torch.addmm(b1, self.xh, w1, out_dtype=torch.float32)
            h = F.gelu(F.layer_norm(h, ln.normalized_shape, ln.weight, ln.bias, ln.eps)).half()
            self.x += torch.addmm(b2, h, w2, out_dtype=torch.float32)
            self.xh[:, :c] = self.x
        else:
            h = torch.addmm(b1, self.x, w1)
            h = F.gelu(F.layer_norm(h, ln.normalized_shape, ln.weight, ln.bias, ln.eps))
            self.x[:, :c] += torch.addmm(b2, h, w2)

    def _self_block(self, layer: _Layer) -> None:
        if self.w.gemm is not None:
            self._self_block_hacc(layer)
            return
        t, h = self.x.shape[0], self.w.heads
        ops = self.w.ops
        if ops is not None:  # the bias in the kernel: `mm` costs half the host time of `addmm(out_dtype=)`
            qkv = torch.mm(self._gemm_in(), layer.qkv_w, out_dtype=torch.float32)
            q, k, v = ops.qkv_rope(qkv, layer.qkv_b, self.cos, self.sin, h)
        else:
            if self.xh is not None:
                qkv = torch.addmm(layer.qkv_b, self._gemm_in(), layer.qkv_w, out_dtype=torch.float32)
            else:
                qkv = torch.addmm(layer.qkv_b, self._gemm_in(), layer.qkv_w)
            qkv = qkv.view(t, h, -1, 3)
            dt = torch.half if self.cuda else torch.float32  # attention on half on CUDA, as upstream's SDPA
            qk = qkv[..., :2].movedim(-1, 0).contiguous()
            sin = cast("torch.Tensor", self.sin)  # None only on the `hacc` path
            q, k = (qk * self.cos + rotate_half(qk) * sin).to(dt)  # upstream `apply_cached_rotary_emb`
            v = qkv[..., 2].to(dt, memory_format=torch.contiguous_format)
        del qkv
        context = self._attend(q, k, v, cross=False)
        self._message(context.reshape(t, -1), layer.out_w, layer.out_b)
        self._ffn(layer.ffn[0])

    def _self_block_hacc(self, layer: _Layer) -> None:
        """`_self_block` on `vit_gemm` (the rotary encoding in the Wqkv GEMM's epilogue) and `flash_hacc.varlen`."""
        t, c = self.x.shape[0], self.w.dim
        gemm, s = self.w.gemm, len(self.lens)
        rope = (self.cos.view(t, 2, -1), t, 0, 1.0)
        q, k, v = (
            gemm.gemm(self._gemm_in(), layer.qkv_w, layer.qkv_b, rope=rope)
            .unflatten(-1, (3, self.w.heads, -1))
            .unbind(1)
        )
        context = self.w.flash.varlen(q, k, v, self.cu, self.cu[:s], self.own, max(self.lens), tiles=_FLASH_TILES)
        gemm.gemm(context.view(t, c), layer.out_w, layer.out_b, out=cast("torch.Tensor", self.xh)[:, c:])
        self._ffn(layer.ffn[0])

    def _cross_block_hacc(self, layer: _Layer) -> None:
        """`_cross_block` on `vit_gemm` and `flash_hacc.varlen` (keys and values: the partner segment's rows)."""
        t, c = self.x.shape[0], self.w.dim
        gemm, s = self.w.gemm, len(self.lens)
        y = gemm.gemm(self._gemm_in(), layer.cx_w, layer.cx_b)  # [T, 2C]: to_qk | to_v
        qk, v = y.unflatten(-1, (2, self.w.heads, -1)).unbind(1)
        message = self.w.flash.varlen(qk, qk, v, self.cu, self.cuk[:s], self.used, max(self.lens), tiles=_FLASH_TILES)
        gemm.gemm(message.view(t, c), layer.to_w, layer.to_b, out=cast("torch.Tensor", self.xh)[:, c:])
        self._ffn(layer.ffn[1])

    def _cross_block(self, layer: _Layer) -> None:
        if self.w.gemm is not None:
            self._cross_block_hacc(layer)
            return
        t, h, c = self.x.shape[0], self.w.heads, self.w.dim
        y = torch.addmm(layer.cx_b, self._gemm_in(), layer.cx_w)  # [T, 2C]: to_qk | to_v
        if self.cuda:
            y = y.half()
        qk, v = y[:, :c].unflatten(-1, (h, -1)), y[:, c:].unflatten(-1, (h, -1))
        message = self._attend(qk, qk, v, cross=True)
        del y, qk, v
        self._message(message.reshape(t, -1), layer.to_w, layer.to_b)
        self._ffn(layer.ffn[1])

    def _adapt(self, i: int, layer: _Layer, results: list[Match]) -> bool:
        """Upstream's early stop and pruning after layer `i` per pair; `False` once no pair is left."""
        conf = self.net.conf
        early = conf.depth_confidence > 0
        if not early and not any(self.big):
            return True
        threshold = self.w.thresholds[i]
        chunked = None
        if self.w.ops is not None and layer.tm is not None:
            weight, bias = layer.tm
            logits = torch.addmm(bias, self.x, weight)  # [T, 2] token confidence | matchability
            min_match = 1 - conf.width_confidence
            keep, chunk_counts = self.w.ops.adapt(
                logits, self.cu, self.prune, self.chunks, threshold, min_match, early=early
            )
            chunked = chunk_counts.tolist()  # the layer's one host sync
            counts = [[sum(c[0] for c in seg), sum(c[1] for c in seg)] for seg in chunked]
        else:
            keep, counts = self._counts(i, layer, threshold, early=early)
        stopped = set()
        if early:
            depth = np.float32(conf.depth_confidence)
            for k, num in enumerate(self.num_points):
                if _confident(counts[2 * k][0] + counts[2 * k + 1][0], num, cuda=self.cuda) > depth:
                    stopped.add(k)
            self._head(i, sorted(stopped), results)
        lens = [kept for _, kept in counts]
        # a pair with an emptied side keeps the empty result (upstream: no keypoints)
        going = [k for k in range(len(self.pairs)) if k not in stopped and lens[2 * k] and lens[2 * k + 1]]
        if going and chunked is not None:
            self._compact(cast("torch.Tensor", keep), going, lens, chunked)
        elif going:
            self._select(keep, going, lens)
        return bool(going)

    def _counts(
        self, i: int, layer: _Layer, threshold: float, *, early: bool
    ) -> tuple[torch.Tensor | None, list[list[int]]]:
        """Per segment `[tokens below the confidence threshold, kept tokens]` and the keep mask (`None`: no pruning)."""
        conf = self.net.conf
        token, matchability = self._confidences(i, layer, early=early, prune=any(self.big))
        columns = []
        if token is not None:  # early
            columns.append(token < threshold)
        keep = None
        if matchability is not None:  # any(big); upstream `get_pruning_mask`
            keep = matchability > (1 - conf.width_confidence)
            if token is not None:  # low-confidence points are never pruned
                keep |= token <= threshold
            if not all(self.big):
                keep |= (self.prune == 0)[self.seg]
            columns.append(keep)
        counts = torch.zeros(len(self.lens), len(columns), dtype=torch.int32, device=self.device)
        counts = counts.index_add_(0, self.seg, torch.stack(columns, 1).int()).tolist()  # the layer's one host sync
        rows = zip(counts, self.big, self.lens, strict=True)
        return keep, [[row[0] if early else 0, row[-1] if b else n] for row, b, n in rows]

    def _confidences(
        self, i: int, layer: _Layer, *, early: bool, prune: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Layer `i`'s token confidence (if `early`) and matchability (if `prune`) per token."""
        x = self.x[:, : self.w.dim]
        if layer.tm is not None:
            weight, bias = layer.tm
            token, matchability = torch.addmm(bias, x, weight).sigmoid_().unbind(1)
            return (token if early else None), (matchability if prune else None)  # no early stop: no confidence
        head: Any = self.net.log_assignment[i]  # MatchAssignment
        return (self._token_confidence(i, x) if early else None), (head.get_matchability(x) if prune else None)

    def _token_confidence(self, i: int, x: torch.Tensor) -> torch.Tensor:
        """A replaced `token_confidence[i]` module, called on the packed sides as upstream's `(desc0, desc1)`."""
        second = (self.seg & 1).bool()
        i0, i1 = (~second).nonzero()[:, 0], second.nonzero()[:, 0]
        token0, token1 = self.net.token_confidence[i](x[i0][None], x[i1][None])
        token = x.new_empty(x.shape[0])
        token[i0], token[i1] = token0[0], token1[0]
        return token

    def _compact(self, keep: torch.Tensor, going: list[int], lens: list[int], chunked: list[list[list[int]]]) -> None:
        """`_select` in one `lightglue_ops.compact`: each chunk's kept count (`chunked`) gives its first new row."""
        lens = [lens[j] for k in going for j in (2 * k, 2 * k + 1)]
        size = sum(lens)
        if size == self.x.shape[0]:
            return
        dst = [-1] * (len(self.lens) * self.chunks)
        row = 0
        for j in (j for k in going for j in (2 * k, 2 * k + 1)):
            for c, (_, kept) in enumerate(chunked[j]):
                dst[j * self.chunks + c] = row
                row += kept
        cu, chunks = self.cu, self.chunks  # the current layout, for the gather
        new = self._layout(lens, dst).view(-1, chunks)
        ops = self.w.ops
        self.x, self.xh, self.cos, self.sin, self.ind = ops.compact(
            keep, cu, new, self.x, self.cos, self.sin, self.ind, size
        )
        self.pairs = [self.pairs[k] for k in going]
        self.num_points = [self.num_points[k] for k in going]

    def _select(self, keep: torch.Tensor | None, going: list[int], lens: list[int]) -> None:
        """Keep the tokens in `keep` of the pairs in `going` (positions)."""
        lens = [lens[j] for k in going for j in (2 * k, 2 * k + 1)]
        size = sum(lens)
        if size == self.x.shape[0]:
            return
        if len(going) != len(self.pairs):
            stays = set(going)
            mask = device_tensor([k in stays for k in range(len(self.pairs)) for _ in (0, 1)], device=self.device)
            mask = mask[self.seg]
            keep = mask if keep is None else keep & mask
        assert keep is not None  # noqa: S101 - fewer tokens: pruned or pairs left
        index = (torch.nonzero_static(keep, size=size) if self.cuda else keep.nonzero())[:, 0]
        self.x = self.x.index_select(0, index)
        if self.xh is not None:
            self.xh = self.xh.index_select(0, index)
        self.cos = self.cos.index_select(0, index)
        if self.sin is not None:
            self.sin = self.sin.index_select(0, index)
        self.ind = self.ind.index_select(0, index)
        self.pairs = [self.pairs[k] for k in going]
        self.num_points = [self.num_points[k] for k in going]
        self._layout(lens)

    def _head(self, i: int, which: list[int], results: list[Match]) -> None:
        """`log_assignment[i]` + `filter_matches` (or the network's `assignment`) of the pairs `which` (positions)."""
        if not which:
            return
        net, c, offsets = self.net, self.w.dim, self.offsets
        desc = self.x[:, :c]
        if net.assignment is None:
            for k, r in zip(which, self._grouped_head(i, which), strict=True):
                results[self.pairs[k]] = r
            return
        for k in which:
            a, b, e = offsets[2 * k], offsets[2 * k + 1], offsets[2 * k + 2]
            if self.w.ops is not None and net.assignment is assignment.buffered:
                results[self.pairs[k]] = self._buffered_head(i, a, b, e)
                continue
            d0, d1 = desc[a:b].contiguous()[None], desc[b:e].contiguous()[None]
            m0, _, scores0, _ = net.assignment(net.log_assignment[i], d0, d1, net.conf.filter_threshold)
            valid = m0[0] > -1
            matches = torch.stack([self.ind[a:b][torch.where(valid)[0]], self.ind[b:e][m0[0][valid]]], -1)
            results[self.pairs[k]] = (matches, scores0[0][valid])

    def _buffered_head(self, i: int, a: int, b: int, e: int) -> Match:
        """`assignment.buffered` + upstream's filter of the pair with sides `[a, b)`, `[b, e)`, in the same bits.

        The GEMMs and both log-softmaxes as `buffered`; the score adds, both maxima and the filter in
        `lightglue_ops.assign` (three kernels instead of about 20 ops), the matches with one host sync instead of three.
        """
        head: Any = self.net.log_assignment[i]  # MatchAssignment
        desc = self.x[:, : self.w.dim]
        d0, d1 = desc[a:b][None], desc[b:e][None]
        rows = similarity(head.final_proj, d0, d1)[0]  # [M, N]
        z0, z1 = (F.logsigmoid(head.matchability(d)).view(-1) for d in (d0, d1))
        cols = rows.t().contiguous()
        torch.log_softmax(cols, 1, out=cols)
        torch.log_softmax(rows, 1, out=rows)
        m0, score, valid = self.w.ops.assign(rows, cols, z0, z1, self.net.conf.filter_threshold)
        index = valid.nonzero()[:, 0]  # the head's one host sync
        return torch.stack([self.ind[a:b][index], self.ind[b:e][m0[index]]], -1), score[index]

    def _grouped_head(self, layer: int, which: list[int]) -> list[Match]:
        """`log_assignment[layer]` + `filter_matches` of the pairs `which` (positions), padded in groups.

        The `(M + 1) x (N + 1)` log-assignment matrix is not formed: the row / column maxima of `sim - lse` are the same
        matches.
        """
        net, offsets, ind = self.net, self.offsets, self.ind
        desc = self.x[:, : self.w.dim]
        out: list[Match] = []
        head: Any = net.log_assignment[layer]  # MatchAssignment
        d = net.conf.descriptor_dim
        for start in range(0, len(which), _HEAD_PAIRS):
            group = which[start : start + _HEAD_PAIRS]
            starts0, starts1 = [offsets[2 * k] for k in group], [offsets[2 * k + 1] for k in group]
            lens0 = [b - a for a, b in zip(starts0, starts1, strict=True)]
            lens1 = [offsets[2 * k + 2] - offsets[2 * k + 1] for k in group]
            i0, mask0 = _pad_index(starts0, lens0, desc.device)
            i1, mask1 = _pad_index(starts1, lens1, desc.device)
            desc0, desc1 = desc[i0], desc[i1]  # [G, M, D], [G, N, D]
            mdesc0, mdesc1 = head.final_proj(desc0) / d**0.25, head.final_proj(desc1) / d**0.25
            sim = torch.bmm(mdesc0, mdesc1.transpose(1, 2))
            del mdesc0, mdesc1
            sim.masked_fill_(~mask0[:, :, None] | ~mask1[:, None, :], -float("inf"))
            lz0 = F.logsigmoid(head.matchability(desc0).squeeze(-1))  # [G, M]
            lz1 = F.logsigmoid(head.matchability(desc1).squeeze(-1))  # [G, N]
            del desc0, desc1
            lse0 = torch.logsumexp(sim, 2).masked_fill_(~mask0, 0)  # rows
            lse1 = torch.logsumexp(sim, 1).masked_fill_(~mask1, 0)  # columns
            # upstream `sigmoid_log_double_softmax`: scores[i, j] = 2 sim - lse0[i] - lse1[j] + lz0[i] + lz1[j] (both
            # log-softmaxes contain sim); the row argmax ignores the terms in i and vice versa
            sim.mul_(2)
            max0 = (sim - lse1[:, None, :]).add_(lz1[:, None, :]).max(2)
            m0 = max0.indices
            m1 = column_argmax(sim.sub_(lse0[:, :, None]).add_(lz0[:, :, None]))
            del sim
            mscores0 = (max0.values - lse0 + lz0).exp()
            mutual0 = torch.arange(m0.shape[1], device=m0.device)[None] == m1.gather(1, m0)
            valid0 = mutual0 & (mscores0 > net.conf.filter_threshold) & mask0
            counts = valid0.sum(1).tolist()
            nz = torch.nonzero_static(valid0, size=sum(counts)) if valid0.is_cuda else valid0.nonzero()
            g, i = nz[:, 0], nz[:, 1]
            j = m0[g, i]
            matches = torch.stack([ind[i0[g, i]], ind[i1[g, j]]], -1)
            scores = mscores0[g, i]
            for a, c in zip(itertools.accumulate(counts, initial=0), counts, strict=False):
                out.append((matches[a : a + c], scores[a : a + c]))
        return out


def _rope_rows(t: torch.Tensor, heads: int) -> torch.Tensor:
    """Wqkv's rows (per head `(64, 3)` interleaved) in `vit_gemm`'s RoPE order (`vit_gemm.rope_rows` of `[q; k; v]`).

    LightGlue rotates the dim pairs `(2 i, 2 i + 1)`, the epilogue `(i, 32 + i)`: q and k take the same order of
    their dims (even, then odd), so `q . k` and the attention are unchanged; v keeps its order.
    """
    from fastforks.kernels.vit_gemm import rope_rows  # noqa: PLC0415 - kernels mode only

    q, k, v = t.detach().unflatten(0, (heads, _HEAD_DIM, 3)).unbind(2)  # [H, 64, ...] each
    order = torch.cat([torch.arange(0, _HEAD_DIM, 2), torch.arange(1, _HEAD_DIM, 2)]).to(t.device)
    return rope_rows(
        torch.cat([q[:, order].flatten(0, 1), k[:, order].flatten(0, 1), v.flatten(0, 1)]), heads * _HEAD_DIM
    )


def _image_size(f: dict[str, torch.Tensor]) -> torch.Tensor:
    """`image_size` (`[W, H]`), else upstream's default: the keypoints' extent + 1."""
    size = f.get("image_size")
    if size is not None:
        return torch.as_tensor(size)
    k = f["keypoints"][0]
    return 1 + k.max(0).values - k.min(0).values


def _confident(low: int, num: int, *, cuda: bool) -> np.float32:
    """Upstream `1.0 - (confidences < threshold).float().sum() / num_points` in its float32 arithmetic.

    CUDA divides by a CPU scalar as a multiplication by its float32 reciprocal, the CPU divides.
    """
    one = np.float32(1)
    if cuda:
        return one - np.float32(low) * (one / np.float32(num))
    return one - np.float32(low) / np.float32(num)


def _pad_index(offsets: list[int], lens: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """`[G, L]` packed-token index of the padded rows and the valid mask."""
    n = max(lens)
    ar = torch.arange(n, device=device)
    idx = device_tensor(offsets, device=device)[:, None] + ar[None]
    mask = ar[None] < device_tensor(lens, device=device)[:, None]
    return idx * mask, mask
