"""Kernels inference path for BridgeDepth (general: any input size, no per-size compilation / tuning).

The portable path (`net/inference.py`: float16 autocast, float16 LayerNorms) on our kernels:
  - every window attention (candidates of a pixel, 6 x 6 cells x 2 candidates, refinement 4 x 4 x 1, and between the
    stereo and the mono map) as one fused kernel (`fastbb` `win_rpe_attn`, `win_rpe_cross`): logits with the
    relative-position embeddings on q / k / v, mask, online softmax and the output in one pass, fp32 math, straight from
    the projections' maps (no shift, window or padding copies)
  - q, k and v of a layer as one GEMM; a LayerNorm writes in front of the embedding or context its projection reads too
  - the stripe attention of the proposal network on `flash_hacc`, the rows in place
  - the group correlation volume and the features of the disparity hypotheses on `stereo_ops`
  - the Depth Anything V2 ViT of the mono branch as the fp16 DINOv2 of `fastforks.shared.depth_anything_v2`
    (`use_fast_vit`: fused GEMMs, flash attention)
  - every conv on the fused conv (`cudnn_hacc.route_convs`), the DPT heads' ReLUs and residual adds in its epilogue, as
    those of the MLPs and of the ConvNeXt encoder's blocks in the GEMMs'
  - the stereo encoder's instance norms on the `fastbb` norm kernels, fp16 channels-last with the ReLUs and residual
    adds fused (`fastforks.shared.instance_norm.fuse_nmrf_encoder`; Scene Flow 994 x 1482 352 -> 335 ms)
  - the 31 channels of the disparity's embedding zero-padded to 32
"""

from collections.abc import Callable
from functools import partial, reduce
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.half import half_forward
from fastforks._core.patch import override
from fastforks._optimize.conv_ops import GELU, RELU, conv_fused, linear, rsc
from fastforks.kernels import cudnn_hacc, dpt_fused, fastbb, flash_hacc, stereo_ops
from fastforks.kernels.dw_conv import dwconv
from fastforks.kernels.torch_ln import padded_layer_norm
from fastforks.shared.depth_anything_v2 import use_fast_vit
from fastforks.shared.instance_norm import backbone_layers, fuse_nmrf_encoder

from ..net.backbone import ConvNextDPT
from ..net.blocks import CrossAttention, CrossBlock
from ..net.bridgedepth import BridgeDepth
from ..net.convnext import CNBlock
from ..net.dpn import DPN, topk_indices
from ..net.inference import LN16, forward, prepare
from ..net.mono import DepthAnything
from ..net.nmp import (
    Attention,
    CSWinNMP,
    Head,
    Mlp,
    Propagation,
    SwinNMP,
    WindowAttention,
    cached_mask,
    fourier_coord_embed,
)
from ..net.nmrf import NMRF

if TYPE_CHECKING:
    from fastforks._core.metal import MetalLibrary


class KernelsWindowAttention(nn.Module):
    """WindowAttention.forward(x, attn_mask) with the attention on `fastbb.win_rpe_attn` (head_dim 32)."""

    table: torch.Tensor

    def __init__(self, a: WindowAttention, attn: Callable[..., torch.Tensor] = fastbb.win_rpe_attn) -> None:
        """`attn`: `fastbb.win_rpe_attn` or a kernel with its signature (the Metal one)."""
        super().__init__()
        self.attn = attn
        if a.window_size[0] != a.window_size[1] or a.dim != 32 * a.num_heads:
            msg = f"BridgeDepth kernels: square windows with head_dim 32 only, got {a.window_size}, {a.dim} / {a.num_heads}"
            raise BackendUnavailableError(msg)
        self.ws, self.heads, self.scale = a.window_size[0], a.num_heads, a.scale
        self.qkv, self.proj = a.qkv, a.proj
        self.register_buffer("table", a.relative_position_enc_table.detach().half().contiguous(), persistent=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        """x [windows, T, C'] -> [windows, T, C]; attn_mask [nW, T, T] (window w: mask[w % nW]) or None."""
        _, t, _ = x.shape
        n = t // (self.ws * self.ws)
        mask = None if attn_mask is None else attn_mask.reshape(-1, t, t).float().contiguous()
        o = self.attn(
            self.qkv(x).contiguous(), self.table, mask, heads=self.heads, ws=self.ws, n=n, grid=(self.ws, self.ws),
            shift=0, scale=self.scale,
        )  # fmt: skip
        return self.proj(o)


def _swap(mod: nn.Module, make: Callable[[WindowAttention], nn.Module]) -> int:
    """Replace every WindowAttention `a` by `make(a)`; the count."""
    count = 0
    for name, c in mod.named_children():
        if isinstance(c, WindowAttention):
            setattr(mod, name, make(c))
            count += 1
        else:
            count += _swap(c, make)
    return count


def _joined(norm: Any, x: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - an `LN16`
    """`cat((norm(x), tail), -1)` of fp16 rows of 8 n and 4 m channels."""
    c = x.shape[-1]
    y = padded_layer_norm(x, (norm.weight, norm.bias, norm.eps), c + tail.shape[-1])
    y[..., c:].view(torch.int64).copy_(tail.view(torch.int64))
    return y


def _fused(layer: nn.Linear, x: torch.Tensor, res: torch.Tensor | None = None, act: int = 0) -> torch.Tensor:
    return linear(x, layer.weight, layer.bias, res, act=act)


def _mlp(self: Mlp, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
    return _fused(self.fc2, _fused(self.fc1, x, act=GELU), res)


def _head(self: Head, x: torch.Tensor) -> torch.Tensor:
    *hidden, last = self.layers
    for layer in hidden:
        x = _fused(cast("nn.Linear", layer), x, act=RELU)
    return _fused(cast("nn.Linear", last), x)


def _merge_qkv(m: Any) -> None:  # noqa: ANN401 - an `Attention` or a `CSWinNMP`
    """`q`, `k` (of the tokens and what is joined to them) and `v` (of the tokens) as one layer `m.qkv`."""
    q, k, v = m.q, m.k, m.v
    qkv = nn.Linear(q.in_features, 3 * q.out_features, device="meta", dtype=q.weight.dtype)
    v_weight = F.pad(v.weight, (0, q.in_features - v.in_features))
    qkv.weight = nn.Parameter(torch.cat((q.weight, k.weight, v_weight)), requires_grad=False)
    qkv.bias = nn.Parameter(torch.cat((q.bias, k.bias, v.bias)), requires_grad=False)
    m.qkv = qkv
    del m.q, m.k, m.v


def _self_edges(self: Attention, x: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
    """`Attention.forward`: among the candidates of a pixel, a window of one cell."""
    m: Any = self
    qkv = _fused(m.qkv, _joined(m.norm1, x, pos_embed))
    at = {"heads": m.num_heads, "ws": 1, "n": x.shape[1], "grid": (1, 1), "shift": 0, "scale": m.scale}
    return _fused(m.proj, fastbb.win_rpe_attn(qkv, m.table, None, **at), x)


def _swin(self: SwinNMP, x: torch.Tensor, pos_embed: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
    """`SwinNMP.forward`; the cells beyond the map have zero tokens, whose projection is the bias."""
    m: Any = self
    a, (_, h, w, n, _) = m.attn, x.shape
    qkv = _fused(a.qkv, _joined(m.norm1, x, pos_embed))
    at = {"heads": a.num_heads, "ws": m.window_size, "n": n, "grid": (h, w), "shift": m.shift_size, "scale": a.scale}
    y = fastbb.win_rpe_attn(qkv, a.table, attn_mask, **at, pad=a.qkv.bias)
    x = _fused(a.proj, y, x)
    return _mlp(m.mlp, m.norm2(x), x)


def _cross(
    self: CrossBlock,
    x: torch.Tensor,
    context: torch.Tensor,
    x_pos: torch.Tensor | None = None,
    context_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """`CrossBlock.forward`."""
    m: Any = self
    a = m.attn
    q = _fused(a.projq, m.norm1(x) if x_pos is None else _joined(m.norm1, x, x_pos))
    kv = _fused(a.projkv, m.norm_y(context) if context_pos is None else _joined(m.norm_y, context, context_pos))
    ws = a.window_size[0], int(a.window_size[0] * a.stride)
    x = _fused(a.proj, fastbb.win_rpe_cross(q, kv, a.table, ws=ws, scale=a.scale), x)
    return _mlp(m.mlp, m.norm2(x), x)


def _stripes(self: CSWinNMP, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    """`CSWinNMP.forward` with stripes one cell wide: half of the heads along the columns, half along the rows.

    `CSWinAttention.get_rpe` is `sum_n get_v(v_n) + w (v_n - sum_n v_n)` with `w` the weights of `get_v`'s centre: the
    convolution without its centre of the candidates' sum, plus `w v_n`.
    """
    m: Any = self
    b, h, w, n, c = x.shape
    heads, half = m.num_heads // 2, c // 2
    qkv = _fused(m.qkv, _joined(m.norm1, x, context)).view(b, h, w, n, 3, c)

    def along(t: torch.Tensor) -> torch.Tensor:  # [B, stripes, length, N, 3, C / 2] -> [B, stripes, length, N, C / 2]
        stripes, length = t.shape[1:3]
        q, k, v = t.view(b * stripes, length * n, 3, heads, half // heads).permute(2, 0, 3, 1, 4)
        bias = cached_mask(m._masks, (length, x.device), lambda: _other_candidates(length, n, x.device))
        y = flash_hacc.attention(q, k, v, bias=bias)
        return y.transpose(1, 2).reshape(b, stripes, length, n, half)

    v = qkv[..., 2, :]
    total = reduce(torch.add, v.unbind(3)).permute(0, 3, 1, 2)
    around = dwconv(total, m.around, None, padding=(1, 1)).permute(0, 2, 3, 1)
    y = torch.addcmul(around[:, :, :, None], v, m.centre)
    del v, total, around
    y[..., half:] += along(qkv[..., half:])
    columns = qkv[..., :half].view(torch.int64).transpose(1, 2).contiguous().view(torch.float16)
    del qkv
    y[..., :half] += along(columns).transpose(1, 2)
    x = _fused(m.proj, y, x)
    return _mlp(m.mlp, m.norm2(x), x)


def _other_candidates(length: int, n: int, device: torch.device) -> torch.Tensor:
    """`flash_hacc.attention`'s bias for a stripe: -inf between the candidates of a pixel."""
    mask = WindowAttention.gen_window_attn_mask((length, 1, n), device)
    return F.pad(mask, (0, -mask.shape[1] % 8)).half()[None, None]


def _propagate(
    self: Propagation, volume: torch.Tensor, label_seed: torch.Tensor, context: torch.Tensor, geo_prior: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`Propagation.forward` of a `_volume`."""
    n, (p, d, _) = label_seed.shape[-1], volume.shape
    b, h, w, _ = context.shape
    offset = torch.arange(-4, 5, device=volume.device)
    at = (label_seed[..., None] + offset).clamp(0, d - 1).view(p, -1)
    corr = volume.view(torch.int64)[..., 0].gather(1, at).view(torch.float16)  # the 4 groups of a disparity at once
    corr = self.corr_encoder(corr.view(b, h, w, n, -1))
    label_seed = label_seed.float()
    pos = _embedding(label_seed.view(b, h, w, n), 64)
    x = corr.new_empty((b, h, w, n, corr.shape[-1] + geo_prior.shape[-1] + pos.shape[-1]))
    parts = (corr, geo_prior[:, :, :, None], pos)
    for to, part in zip(x.split([t.shape[-1] for t in parts], -1), parts, strict=True):
        to.view(torch.int64).copy_(part.view(torch.int64))
    x = _fused(self.proj, x)
    context = context[:, :, :, None].expand(-1, -1, -1, n, -1)
    for layer in self.layers:
        x = layer(x, context)
    return self.norm(x), label_seed


def _volume(left: torch.Tensor, right: torch.Tensor, disparities: int, groups: int) -> torch.Tensor:
    """`build_correlation_volume` of up to 8 groups as fp16 `[B * H * W, D, 8]`, zeros behind the groups."""
    b, c, h, w = left.shape
    out = left.new_zeros((b, h, w, disparities, 8), dtype=torch.float16)
    k = stereo_ops.load(left.device)
    for g, pair in enumerate(zip(left.chunk(groups, 1), right.chunk(groups, 1), strict=True)):
        stereo_ops.corr_volume(k, *pair, out[..., g].permute(0, 3, 1, 2), groups / c)
    return out.view(-1, disparities, 8)


def _proposals(
    self: DPN, volume: torch.Tensor, context: torch.Tensor, depth_prior: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`DPN.forward` of a `_volume`: its convolutions along the disparities are those of one map of 1 x 5 filters."""
    m: Any = self
    x = volume[None].permute(0, 3, 1, 2)
    for weight, bias, act in m.lines:
        x = conv_fused(x, weight, bias, None, (0, 2), (1, 1), act)
    prob = F.softmax(x[0, 0].float(), dim=-1)
    out = F.max_pool1d(prob.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    seeds = topk_indices(torch.where((prob != out) & (prob > self.eps), self.eps, prob), self.num_proposals)
    context = self.proj(context).permute(0, 2, 3, 1).contiguous()
    tgt, seeds = m.propagation(volume, seeds, context, self.prior_proj(depth_prior))
    return prob, F.relu(self.prop_head(tgt).view(*seeds.shape) + seeds)


def _embedding(disparity: torch.Tensor, normalizer: float) -> torch.Tensor:
    """The 31 channels of `fourier_coord_embed` and a zero, fp16."""
    return F.pad(fourier_coord_embed(disparity.unsqueeze(-1), N_freqs=15, normalizer=3.14 / normalizer).half(), (0, 1))


def _hypotheses(
    self: NMRF,
    proposal: torch.Tensor,
    fmap1: torch.Tensor,
    fmap2: torch.Tensor,
    fmap1_gw: torch.Tensor,
    fmap2_gw: torch.Tensor,
    normalizer: float = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`NMRF.construct_hypothesis_embedding`."""
    b, _, h, w = fmap1.shape
    k = stereo_ops.load(fmap1.device)
    x = self.ffn(stereo_ops.hypotheses(k, (fmap1, fmap2), (fmap1_gw, fmap2_gw), proposal))
    return x, _embedding(proposal.view(b, h, w, -1), normalizer)


def _extract(self: NMRF, left: torch.Tensor, right: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """`NMRF.extract_feature`: both images scaled in one pass."""
    m: Any = self
    pair = stereo_ops.norm_pad_pair(stereo_ops.load(left.device), left, right, m.statistics, pads=(0, 0, 0, 0))
    features = [f.chunk(2) for f in reversed(m.layers(m.backbone, pair))]  # low to high resolution
    return [f[0] for f in features], [f[1] for f in features]


def _convnext_layers(self: Any, x: torch.Tensor) -> list[torch.Tensor]:  # noqa: ANN401 - a `ConvNextDPT`
    """`ConvNextDPT.forward` behind its scaling of the images, channels-last throughout."""
    s, maps = self.scratch, []
    for i, stage in enumerate(self.features):
        x = stage(x)
        if i % 2:
            maps.append(self.norms[i // 2](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
    high, middle, low = (rn(x) for rn, x in zip((s.layer1_rn, s.layer2_rn, s.layer3_rn), maps, strict=True))
    del maps
    x = s.refinenet2(s.refinenet3(low, size=middle.shape[2:]), middle, size=high.shape[2:])
    x = s.refinenet1(x, high)
    return [x, F.avg_pool2d(x, kernel_size=2, stride=2)]


def _convnext_block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `CNBlock`, its LayerScale in the last layer
    conv, _, norm, up, _, down, _ = self.block
    y = _fused(down, _fused(up, norm(conv(x).permute(0, 2, 3, 1)), act=GELU), x.permute(0, 2, 3, 1))
    return y.permute(0, 3, 1, 2)


def _infer(self: DepthAnything, image: torch.Tensor) -> torch.Tensor:
    return self(image)  # fp16: the next conv's input


def _nmrf(self: NMRF, inputs: dict[str, torch.Tensor]) -> dict[str, Any]:
    """`NMRF.forward`."""
    left, right = self.extract_feature(inputs["img1"], inputs["img2"])
    volume = _volume(left[0], right[0], self.max_disp // 8, self.dpn.cost_group)
    prob, labels = self.dpn(volume, left[0], inputs["depth_prior"])
    del volume
    return {
        "prob": prob,
        "proposal": labels.reshape(inputs["img1"].shape[0], -1, self.num_proposals),
        "fmap1_concat_list": [self.concatconv(x) for x in left],
        "fmap2_concat_list": [self.concatconv(x) for x in right],
        "fmap1_gw_list": [self.gw(x) for x in left],
        "fmap2_gw_list": [self.gw(x) for x in right],
    }


def _table(a: Any) -> torch.Tensor:  # noqa: ANN401 - a `WindowAttention` or a `CrossAttention`
    """The relative-position table as `fastbb` reads it.

    Raises:
        BackendUnavailableError: The kernel does not take the windows or heads.
    """
    if a.window_size[0] != a.window_size[1] or a.dim != 32 * a.num_heads:
        msg = f"BridgeDepth kernels: square windows with head_dim 32 only, got {a.window_size}, {a.dim} / {a.num_heads}"
        raise BackendUnavailableError(msg)
    return a.relative_position_enc_table.detach().half().contiguous()


def _fuse_dpn(dpn: Any) -> None:  # noqa: ANN401 - a `DPN` on the device
    lines = []
    for conv, act in ((dpn.mlp[0], RELU), (dpn.mlp[2], RELU), (dpn.mlp[4], 0)):
        k, c, _ = conv.weight.shape
        weight = F.pad(conv.weight[:, :, None], (0, 0, 0, 0, 0, -c % 8, 0, -k % 8))
        lines.append((weight.contiguous(memory_format=torch.channels_last), F.pad(conv.bias, (0, -k % 8)), act))
    dpn.lines = lines
    p = dpn.propagation
    first = p.corr_encoder[0]  # its correlations: 9 disparities of 4 groups instead of 4 groups of 9
    if dpn.cost_group != 4:
        msg = f"BridgeDepth kernels: 4 correlation groups, got {dpn.cost_group}"
        raise BackendUnavailableError(msg)
    first.weight.data = first.weight.unflatten(1, (4, 9)).transpose(1, 2).flatten(1).contiguous()
    corr, pos, prior = p.proj.weight.split([p.embed_dim // 2, 31, p.embed_dim // 2], 1)
    p.proj.weight.data = F.pad(torch.cat((corr, prior, pos), 1), (0, 1))
    override(dpn, _proposals)
    override(p, _propagate)


def _fuse_layers(model: BridgeDepth) -> None:
    """The network on `model`'s device: fused GEMMs and the attentions, see the module's docstring."""
    nmrf: Any = model.stereo_encoder
    device = nmrf.dpn.prop_head.layers[0].weight.device
    for m in cast("list[Any]", list(model.modules())):
        if isinstance(m, WindowAttention | CrossAttention):
            m.table = _table(m)
        if isinstance(m, Mlp):
            override(m, _mlp)
        elif isinstance(m, Head):
            override(m, _head)
        elif isinstance(m, SwinNMP):
            m.attn.qkv.weight.data = F.pad(m.attn.qkv.weight.data, (0, 1))
            override(m, _swin)
        elif isinstance(m, CrossBlock):
            for layer in (m.attn.projq, m.attn.projkv):
                layer.weight.data = F.pad(layer.weight.data, (0, -layer.weight.shape[1] % 8))
            override(m, _cross)
        elif isinstance(m, Attention):
            for layer in (m.q, m.k):
                layer.weight.data, layer.in_features = F.pad(layer.weight.data, (0, 1)), layer.in_features + 1
            _merge_qkv(m)
            m.table = m.qkv.weight.new_zeros((1, m.qkv.out_features))
            override(m, _self_edges)
        elif isinstance(m, CSWinNMP):
            if m.split_size != 1:
                msg = f"BridgeDepth kernels: stripes one cell wide, got {m.split_size}"
                raise BackendUnavailableError(msg)
            _merge_qkv(m)
            taps = rsc(torch.cat([a.get_v.weight for a in m.attns]))
            m.centre = taps[1, 1].half().clone()
            taps[1, 1] = 0
            m.around, m._masks = taps.half(), {}
            del m.attns
            override(m, _stripes)
        elif isinstance(m, CNBlock):
            scale, down = m.layer_scale.flatten(), m.block[5]
            down.weight.data = (down.weight.float() * scale[:, None]).half()
            down.bias.data = (down.bias.float() * scale).half()
            override(m, _convnext_block)
    _fuse_dpn(nmrf.dpn)
    override(nmrf, _nmrf)
    override(nmrf, _extract, "extract_feature")
    override(nmrf, _hypotheses, "construct_hypothesis_embedding")
    override(model.mono, _infer, "infer")
    if isinstance(nmrf.backbone, ConvNextDPT):
        nmrf.layers, scale = _convnext_layers, (nmrf.backbone.mean, nmrf.backbone.std)
    else:
        nmrf.layers, scale = backbone_layers, (torch.full((3,), 127.5),) * 2
    nmrf.statistics = torch.stack([t.flatten() for t in scale]).to(device)


@torch.no_grad()
def prepare_kernels(model: BridgeDepth, device: torch.device) -> BridgeDepth:
    """On the host: the portable float16 preparation plus the fused layers and the fp16 DINOv2.

    Raises:
        KernelUnavailableError: The `fastbb` or `stereo_ops` kernels cannot be loaded for `device`.
        BackendUnavailableError: A window geometry does not fit the kernel on `device` (the reason says which).
    """
    fastbb.load(device)
    stereo_ops.load(device)
    prepare(model, half=True)
    candidates = max(getattr(m, "num_proposals", 1) for m in model.modules())
    for m in model.modules():
        if isinstance(m, WindowAttention) and (
            reason := fastbb.win_rpe_attn_reason(device, ws=m.window_size[0], n=candidates)
        ):
            msg = f"BridgeDepth kernels: {reason}"
            raise BackendUnavailableError(msg)
    fast = use_fast_vit(model.mono.pretrained, fused=dpt_fused.load(device))
    # fp16 weights: autocast cast every conv / linear weight and `LN16` every LayerNorm weight to fp16 on each call
    # (about 1100 copies); the casts are the same values, so the disparity is bit-identical
    for m in model.modules():
        if isinstance(m, LN16):
            m.weight.data, m.bias.data = m.weight.data.half(), m.bias.data.half()
        elif isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            m.half()
    fuse_nmrf_encoder(model.stereo_encoder)
    model.to(device)
    fast.pos_fp32 = fast.pos_fp32.to(device)  # not a registered submodule
    _fuse_layers(model)
    cudnn_hacc.load(device)
    cudnn_hacc.route_convs(model.modules())
    override(model.mono.depth_head, half_forward)  # autocast would upsample the 256 channels in fp32
    return model


@torch.no_grad()
def use_metal_attention(model: nn.Module, lib: "MetalLibrary") -> None:
    """Swap every WindowAttention of the (float16-prepared) portable network for the Metal kernel; in place.

    Raises:
        RuntimeError: No WindowAttention was replaced (the module tree changed).
    """
    from fastforks.kernels.stereo_metal.modules import win_rpe_attn  # noqa: PLC0415 - Apple MPS only

    attn = partial(win_rpe_attn, lib)
    if not _swap(model, lambda c: KernelsWindowAttention(c, attn)):
        msg = "BridgeDepth kernels: no WindowAttention found"
        raise RuntimeError(msg)


def forward_kernels(model: BridgeDepth, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The portable test-mode forward under float16 autocast; returns the disparity."""
    return forward(model, left, right, half=True)
