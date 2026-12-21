"""Kernel ViT blocks of the Track-On2 adapter (as `features.models.dinov3` `Kernels._block`).

fp16 weights, the q / k / v and gate / up GEMMs packed, dpt_fused GEMMs with fused bias / LayerScale / residual
epilogues, RoPE in place on the packed q / k (fastbb `rope_qk_h`, q also takes the softmax scale) and fastbb flash
attention with fp32 `q k^T` ("fh": ViT-S q / k outliers exceed the fp16 range). The adapter's and decoder's
deformable attention samples and weights in one pass (`msda.sample`). The full-resolution convs run as cuDNN
fp16-accumulate convs (`cudnn_hacc`, as the runner's GEMMs accumulate in fp16), the GroupNorms in fp16
(`install_convs`).
"""

from __future__ import annotations

import functools
import itertools
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core import kernels
from fastforks._core.errors import BackendUnavailableError, InputError
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks.kernels import cudnn_hacc, msda
from fastforks.kernels.dpt_fused import DEEP_K, DptFused
from fastforks.kernels.fastbb import Flash64
from fastforks.kernels.fastbb import load as load_kernels
from fastforks.shared.depth_anything_v2.fast_vit import HEAD_DIM, _flash

from .net.dinov3 import rope_table
from .net.track_on import MSDA, D, DMSMHABlock, Frame, MHABlock, SimpleFPN

if TYPE_CHECKING:
    from .net.track_on import Shapes, TrackOn2

_INT32 = 2**31 - 1  # fixed: `rope_qk_h` indexes in int32


def install(net: TrackOn2) -> None:
    """Replace the adapter's `vit_block` / `vit_rope` with the kernel versions (the ViT in fp16, packed)."""
    enc = net.backbone.vit_encoder
    device = enc.level_embed.device
    vit = enc.dinov3.pack()
    scales = [(b.layer_scale1.lambda1.detach().float(), b.layer_scale2.lambda1.detach().float()) for b in vit.blocks()]
    vit.half()
    blocks, cfg = vit.blocks(), vit.cfg
    if cfg.hidden_size // cfg.num_heads != HEAD_DIM:
        msg = f"fastbb flash attention needs head_dim {HEAD_DIM}"
        raise BackendUnavailableError(msg)
    k, kern, attn = DptFused(device), load_kernels(device), Flash64("fh")
    msda.load(device)  # the decoder's and adapter's deformable attention (`_msda_forward`)
    tables: dict[tuple[int, int], torch.Tensor] = {}

    def vit_rope(h: int, w: int, x: torch.Tensor) -> tuple:
        if (h, w) not in tables:
            cos, sin = rope_table(h, w, HEAD_DIM, cfg.rope_theta, x.device)
            tables[h, w] = torch.stack((cos[:, : HEAD_DIM // 2], sin[:, : HEAD_DIM // 2]), 1).contiguous()
        cs = tables[h, w]
        b, n = x.shape[0], x.shape[1]
        total = b * n * 2 * cfg.num_heads * (HEAD_DIM // 4)  # q / k half2 pairs per half head
        grid = kernels.linear(total)
        if total + grid[0][0] * grid[1][0] > _INT32:
            msg = f"batch too large for the fastbb RoPE kernel ({b} x {n} tokens): use fewer frames per chunk"
            raise InputError(msg)
        return cs, grid, total

    @torch.autocast("cuda", enabled=False)  # fp16 LayerNorm outputs for the GEMMs (float32 statistics)
    def vit_block(i: int, x: torch.Tensor, rope: tuple) -> torch.Tensor:
        cs, grid, total = rope
        x = x.half().contiguous()
        blk = blocks[i]
        b, n, _ = x.shape
        a, m = blk.attention, blk.mlp
        s1, s2 = scales[i]
        w, bias = cast("torch.Tensor", a.qkv_weight), cast("torch.Tensor", a.qkv_bias)
        qkv = k.gemm(blk.norm1(x), w, bias).view(b, n, 3, cfg.num_heads, HEAD_DIM)
        kern.launch("rope_qk_h", *grid, qkv, cs, n, n - cs.shape[0], cfg.num_heads, total, HEAD_DIM**-0.5)
        x = k.gemm(_flash(qkv, 1.0, attn), a.o_proj.weight, a.o_proj.bias, scale=s1, res=x)
        y = blk.norm2(x)
        if hasattr(m, "gate_up_weight"):  # SwiGLU (ViT-S+): the gate in place, the down GEMM reads the strided half
            w, bias = cast("torch.Tensor", m.gate_up_weight), cast("torch.Tensor", m.gate_up_bias)
            g, u = k.gemm(y, w, bias).chunk(2, -1)
            hid = F.silu(g, inplace=True).mul_(u)
        else:
            hid = k.gemm(y, m.up_proj.weight, m.up_proj.bias, act=k.gelu)
        if m.down_proj.in_features >= DEEP_K:
            return x.addcmul_(m.down_proj(hid), blk.layer_scale2.lambda1)
        return k.gemm(hid, m.down_proj.weight, m.down_proj.bias, scale=s2, res=x, out=x)

    enc.vit_block = vit_block  # per-instance override
    enc.vit_rope = vit_rope  # ty: ignore[invalid-assignment]  # per-instance override
    _install_mlps(net)


def install_convs(net: TrackOn2) -> None:
    """After `half_weights`: the full-resolution convs on `cudnn_hacc`, the GroupNorms in fp16, their ReLUs in place.

    `cudnn_hacc`: the adapter CNN (1/2 - 1/32), its 2 x 2 up-conv and the FPN's two 3 x 3 output convs (1/4). The FPN's
    1 x 1 laterals (1/8 - 1/32, ~1 ms per clip) keep fp32 accumulation: routed too, they moved one borderline point of
    the track-on2 golden clip by 0.85 px. PyTorch's fp16 GroupNorm keeps float32 statistics and affine and rounds its
    output once, where autocast ran it in float32 and the next conv rounded its input; gamma / beta are stored in fp16
    like the conv weights. The FPN's `[8, 256, 96, 128]` conv - GroupNorm - ReLU - conv: 9.7 -> 4.9 ms per 8 frames,
    336 -> 193 MB transient; its float32 input sum goes straight to fp16 (`_fpn_forward`).
    """
    cudnn_hacc.load(next(net.parameters()).device)
    if cudnn_hacc.route_convs(net.backbone.vit_encoder.spm) + cudnn_hacc.route_convs(net.fpn.output) == 0:
        msg = "Track-On kernels: no conv routed through cudnn_hacc"
        raise RuntimeError(msg)
    for mod in net.modules():
        if isinstance(mod, nn.ConvTranspose2d):  # the adapter's 2 x 2 up-conv
            override(mod, cudnn_hacc.module_deconv)
        elif isinstance(mod, nn.GroupNorm):
            mod.half()
            override(mod, _group_norm)
        elif isinstance(mod, nn.Sequential):
            for a, b in itertools.pairwise(mod):
                if isinstance(a, nn.GroupNorm) and isinstance(b, nn.ReLU):
                    b.inplace = True  # on the GroupNorm's own output
    override(net.fpn, _fpn_forward)


def _fpn_forward(
    self: SimpleFPN, f4: torch.Tensor, f8: torch.Tensor, f16: torch.Tensor, f32: torch.Tensor
) -> torch.Tensor:
    """`SimpleFPN.forward` with the float32 `f4 + up(lat)` written straight into the fp16 map its conv reads.

    Same bits as the conv's cast of the float32 sum, without the `[8, 256, 96, 128]` float32 intermediate (96 MB).
    """
    lat = self.lateral32(f32)
    lat = self.lateral16(f16) + F.interpolate(lat, size=f16.shape[-2:], mode="nearest")
    lat = self.lateral8(f8) + F.interpolate(lat, size=f8.shape[-2:], mode="nearest")
    x = torch.empty(f4.shape, dtype=torch.float16, device=f4.device, memory_format=torch.channels_last)
    torch.add(f4, F.interpolate(lat, size=f4.shape[-2:], mode="nearest"), out=x)
    return self.output(x)


@torch.autocast("cuda", enabled=False)
def _group_norm(self: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    return F.group_norm(x.half(), self.num_groups, self.weight, self.bias, self.eps)


def _install_mlps(net: TrackOn2) -> None:
    """Every decoder / fusion block's MLP on `_mlp`."""
    for mod in net.modules():
        if isinstance(mod, MHABlock):
            override(mod, _mha_forward)
        elif isinstance(mod, DMSMHABlock):
            override(mod, _dmsmha_forward)
        elif isinstance(mod, MSDA):
            override(mod, _msda_forward)
    override(net, _correlation, "correlation")
    last = net.memory_attention[-1]
    override(last, _newest_row_forward)


@torch.autocast("cuda", enabled=False)
def _correlation(self: TrackOn2, q: torch.Tensor, frame: Frame) -> torch.Tensor:
    """`TrackOn2.correlation` as one float32 GEMM against the mixed, upsampled features.

    Bilinear upsampling and the 1 x 1 `ms_corr_proj` conv are linear, so upsampling each level's `qn @ u.T` maps and
    mixing them equals `qn @ U + bias` with `U = sum_l w_l up(u_l)`: the four `[D, h_l, w_l]` feature levels are
    upsampled once per frame instead of `N` correlation maps per level (and nothing is rounded to fp16 on the way).
    """
    conv = self.ms_corr_proj
    mixed = frame.correlation_map
    if mixed is None:
        weight = conv.weight.float().view(-1)
        for i, (u, (h, w)) in enumerate(zip(frame.unit, self.shapes, strict=True)):
            m = u.float().T.reshape(1, D, h, w)
            if (h, w) != (self.hf, self.wf):
                m = F.interpolate(m, size=(self.hf, self.wf), mode="bilinear", align_corners=False)
            mixed = m * weight[i] if mixed is None else mixed.add_(m * weight[i])
        # Both query projections in the current step use these same frame features.
        frame.correlation_map = mixed
    qn = F.normalize(q.float(), dim=-1)
    return torch.addmm(cast("torch.Tensor", conv.bias).float(), qn, cast("torch.Tensor", mixed).view(D, -1))


def _mlp(blk: MHABlock | DMSMHABlock, q: torch.Tensor) -> torch.Tensor:
    """`norm2(q + linear2(relu(linear1(q))))` with the bias and ReLU of `linear1` in the GEMM epilogue.

    `torch._addmm_activation` rounds `acc + bias` once and clamps, as autocast's fp16 `linear1` followed by `relu`
    (`round(max(0, y)) == max(0, round(y))`), so the output is bit-identical while the ReLU pass over the
    `[tokens, 4C]` activation goes (track-on-r 480 x 854: 144 such passes per clip).
    """
    w, b = blk.linear1.weight, blk.linear1.bias
    rows = q.reshape(-1, q.shape[-1]).to(w.dtype)  # autocast's cast of the LayerNorm's float32 output
    hid = torch._addmm_activation(b, rows, w.t())  # noqa: SLF001 - the cuBLASLt bias + ReLU epilogue
    hid = hid.view(*q.shape[:-1], w.shape[0])
    return blk.norm2(q + blk.linear2(hid))


def _mha_forward(
    self: MHABlock, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    return _mlp(self, self.norm1(q + self.mha(q, k, v, mask)))


def _msda_forward(
    self: MSDA, query: torch.Tensor, value: torch.Tensor, ref: torch.Tensor, shapes: Shapes
) -> torch.Tensor:
    """`MSDA.forward` on the fused `msda.sample` kernel: bilinear samples and their weighted sum in one pass.

    Same operations as `net.track_on.msda_sample` in fp16 autocast (each sample rounded to fp16, times the fp16
    weight, summed over the points in float32, the levels added in fp16); the locations go in as fp16 `[0, 1]`
    coordinates where upstream rounds `2 loc - 1`. No `[B h, dh, Q, P]` sample tensors.
    """
    b, q, _ = query.shape
    h, nl, p = self.heads, self.levels, self.points
    v = self.value_proj(value).view(b, value.shape[1], h, -1)
    off = self.sampling_offsets(query).view(b, q, h, nl, p, 2).float()
    w = self.attention_weights(query).view(b, q, h, nl * p).float().softmax(-1).view(b, q, h, nl, p)
    levels, starts, norm = _levels(tuple(shapes), off.device)
    loc = ref.float()[:, :, None, :, None, :] + off / norm[:, None, :]
    return self.output_proj(msda.sample(v, levels, shapes, starts, loc.half(), w.half(), None))


@functools.lru_cache(maxsize=16)
def _levels(shapes: tuple[tuple[int, int], ...], device: torch.device) -> tuple[torch.Tensor, ...]:
    """`msda.sample`'s int64 `[L, 2]` shapes and `[L]` level starts, and the float32 `(w, h)` location scale."""
    starts = [sum(hl * wl for hl, wl in shapes[:i]) for i in range(len(shapes))]
    return (
        device_tensor(shapes, dtype=torch.int64, device=device),
        device_tensor(starts, dtype=torch.int64, device=device),
        device_tensor([(wl, hl) for hl, wl in shapes], dtype=torch.float32, device=device),
    )


def _memory_block(
    block: MHABlock, x: torch.Tensor, values: torch.Tensor, valid: torch.Tensor, *, newest: bool
) -> torch.Tensor:
    """Project only live slots. Keep key positions fixed in SDPA to preserve its reduction order."""
    mha = block.mha
    w, b = mha.in_proj_weight, mha.in_proj_bias
    if newest:
        residual = x[:, -1:]
        query = F.linear(residual, w[:D], b[:D])
        key = F.linear(x, w[D : 2 * D], b[D : 2 * D])
    else:
        residual = x
        query, key = F.linear(x, w[: 2 * D], b[: 2 * D]).chunk(2, -1)
    value = F.linear(values, w[2 * D :], b[2 * D :])
    padding = (0, 0, valid.shape[-1] - x.shape[1], 0)
    q, k, v = (
        t.unflatten(-1, (mha.heads, -1)).transpose(1, 2) for t in (query, F.pad(key, padding), F.pad(value, padding))
    )
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid)
    update = mha.out_proj(out.transpose(1, 2).flatten(2))
    return _mlp(block, block.norm1(residual + update))


def compact_step(
    net: TrackOn2, q_init: torch.Tensor, mask: torch.Tensor, memory: torch.Tensor, frame: Frame
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """TrackOn2.step while the history fills. Late queries keep their individual missing-slot masks."""
    live = memory.shape[1]
    pad = net.t_embedding.shape[1] - live - 1
    valid = F.pad(~mask, (pad, 1), value=False)
    valid[:, -1] = True
    q = q_init[None]
    history = memory
    for fa, qa, ma in zip(net.feature_attention, net.query_attention, net.memory_attention, strict=True):
        q = fa(q, frame.fused, frame.fused)
        q = qa(q, q, q)
        values = torch.cat((history[:, :live], q.transpose(0, 1).to(history.dtype)), 1)
        history = _memory_block(
            cast("MHABlock", ma),
            values + net.t_embedding[:, pad:],
            values,
            valid[:, None, None],
            newest=ma is net.memory_attention[-1],
        )
        q = history[:, -1][None]
    q = net.projection1(q[0])
    q = net.projection2(net.rerank(q, frame, net.correlation(q, frame)))
    patch = net.coords(net.correlation(q, frame).argmax(-1))
    offset, vis = net.head(q, frame, patch)
    return patch + offset, vis, q


def _newest_row_forward(
    self: MHABlock, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """The last memory-attention layer for the newest row only, `[N, 1, D]`.

    `TrackOn2.step` reads just `qkv[:, -1]` of it, and attention, MLP and norms are per row: 72 of the 73 rows of one of
    the three layers are skipped.
    """
    q = q[:, -1:]
    return _mlp(self, self.norm1(q + self.mha(q, k, v, mask)))


def _dmsmha_forward(
    self: DMSMHABlock, q: torch.Tensor, value: torch.Tensor, ref: torch.Tensor, shapes: Shapes
) -> torch.Tensor:
    return _mlp(self, self.norm1(q + q + self.mha(q, value, ref, shapes)))
