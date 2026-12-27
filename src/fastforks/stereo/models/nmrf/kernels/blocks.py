"""The layers of an NMRF network on our kernels, for NMRF and BridgeDepth (fp16 tokens, under float16 autocast).

The functions with a module as the first argument are its forward (`fastforks._core.patch.override`), or most of it.
"""

from functools import reduce
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.patch import override
from fastforks._optimize.conv_ops import GELU, RELU, conv_fused, linear, rsc
from fastforks.kernels import fastbb, flash_hacc, stereo_ops
from fastforks.kernels.dw_conv import dwconv
from fastforks.kernels.torch_ln import padded_layer_norm

from ..net.dpn import topk_indices
from ..net.nmp import WindowAttention, cached_mask, fourier_coord_embed


def joined(norm: Any, x: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - an `LN16`
    """`cat((norm(x), tail), -1)` of fp16 rows of 8 n and 4 m channels."""
    c = x.shape[-1]
    y = padded_layer_norm(x, (norm.weight, norm.bias, norm.eps), c + tail.shape[-1])
    y[..., c:].view(torch.int64).copy_(tail.view(torch.int64))
    return y


def fused(layer: nn.Linear, x: torch.Tensor, res: torch.Tensor | None = None, act: int = 0) -> torch.Tensor:
    """`act(layer(x) + res)`."""
    return linear(x, layer.weight, layer.bias, res, act=act)


def mlp(self: Any, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:  # noqa: ANN401 - an `Mlp`
    """`Mlp.forward`, plus `res`."""
    return fused(self.fc2, fused(self.fc1, x, act=GELU), res)


def head(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - NMRF's `MLP`, BridgeDepth's `Head`
    """Linear layers with ReLUs between them."""
    *hidden, last = self.layers
    for layer in hidden:
        x = fused(cast("nn.Linear", layer), x, act=RELU)
    return fused(cast("nn.Linear", last), x)


def _merge_qkv(m: Any) -> None:  # noqa: ANN401 - see `fuse_self_edges`, `fuse_stripes`
    """`q`, `k` (of the tokens and what is joined to them) and `v` (of the tokens) as one layer `m.qkv`."""
    q, k, v = m.q, m.k, m.v
    qkv = nn.Linear(q.in_features, 3 * q.out_features, device="meta", dtype=q.weight.dtype)
    v_weight = F.pad(v.weight, (0, q.in_features - v.in_features))
    qkv.weight = nn.Parameter(torch.cat((q.weight, k.weight, v_weight)), requires_grad=False)
    qkv.bias = nn.Parameter(torch.cat((q.bias, k.bias, v.bias)), requires_grad=False)
    m.qkv = qkv
    del m.q, m.k, m.v


def table(a: Any) -> torch.Tensor:  # noqa: ANN401 - a `WindowAttention` or BridgeDepth's `CrossAttention`
    """The relative-position table as `fastbb` reads it.

    Raises:
        BackendUnavailableError: The kernel does not take the windows or heads.
    """
    if a.window_size[0] != a.window_size[1] or a.dim != 32 * a.num_heads:
        msg = f"NMRF kernels: square windows with head_dim 32 only, got {a.window_size}, dim {a.dim} / {a.num_heads}"
        raise BackendUnavailableError(msg)
    return a.relative_position_enc_table.detach().half().contiguous()


def fuse_self_edges(m: Any) -> None:  # noqa: ANN401 - NMRF's `BasicAttention`, BridgeDepth's `Attention`
    """The attention among the candidates of a pixel on `fastbb`: a window of one cell."""
    for layer in (m.q, m.k):
        layer.weight.data, layer.in_features = F.pad(layer.weight.data, (0, 1)), layer.in_features + 1
    _merge_qkv(m)
    m.table = m.qkv.weight.new_zeros((1, m.qkv.out_features))
    override(m, _self_edges)


def _self_edges(self: nn.Module, x: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
    m: Any = self
    qkv = fused(m.qkv, joined(m.norm1, x, pos_embed))
    at = {"heads": m.num_heads, "ws": 1, "n": x.shape[-2], "grid": (1, 1), "shift": 0, "scale": m.scale}
    return fused(m.proj, fastbb.win_rpe_attn(qkv, m.table, None, **at), x)


def swin(
    self: Any,  # noqa: ANN401
    qkv: nn.Linear,
    proj: nn.Linear,
    x: torch.Tensor,
    pos_embed: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor:
    """`SwinNMP.forward` of `[B, H, W, N, C]`; the cells beyond the map have zero tokens, whose projection is the bias."""
    a, (_, h, w, n, _) = self.attn, x.shape
    at = {"heads": a.num_heads, "ws": self.window_size, "n": n, "grid": (h, w), "shift": self.shift_size}
    tokens = fused(qkv, joined(self.norm1, x, pos_embed))
    y = fastbb.win_rpe_attn(tokens, a.table, attn_mask, **at, scale=a.scale, pad=qkv.bias)
    del tokens
    x = fused(proj, y, x)
    return mlp(self.mlp, self.norm2(x), x)


def fuse_stripes(m: Any) -> None:  # noqa: ANN401 - a `CSWinNMP`
    """The stripe attention on `flash_hacc`, the rows in place.

    Raises:
        BackendUnavailableError: The stripes are wider than a cell.
    """
    if m.split_size != 1:
        msg = f"NMRF kernels: stripes one cell wide, got {m.split_size}"
        raise BackendUnavailableError(msg)
    _merge_qkv(m)
    taps = rsc(torch.cat([a.get_v.weight for a in m.attns]))
    m.centre = taps[1, 1].half().clone()
    taps[1, 1] = 0
    m.around, m._masks = taps.half(), {}
    del m.attns
    override(m, _stripes)


def _stripes(self: nn.Module, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
    """`CSWinNMP.forward` with stripes one cell wide: half of the heads along the columns, half along the rows.

    `CSWinAttention.get_rpe` is `sum_n get_v(v_n) + w (v_n - sum_n v_n)` with `w` the weights of `get_v`'s centre: the
    convolution without its centre of the candidates' sum, plus `w v_n`.
    """
    m: Any = self
    b, h, w, n, c = x.shape
    heads, half = m.num_heads // 2, c // 2
    qkv = fused(m.qkv, joined(m.norm1, x, context)).view(b, h, w, n, 3, c)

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
    x = fused(m.proj, y, x)
    return mlp(m.mlp, m.norm2(x), x)


def _other_candidates(length: int, n: int, device: torch.device) -> torch.Tensor:
    """`flash_hacc.attention`'s bias for a stripe: -inf between the candidates of a pixel."""
    mask = WindowAttention.gen_window_attn_mask((length, 1, n), device)
    return F.pad(mask, (0, -mask.shape[1] % 8)).half()[None, None]


def embedding(disparity: torch.Tensor, normalizer: float) -> torch.Tensor:
    """The 31 channels of `fourier_coord_embed` and a zero, fp16."""
    return F.pad(fourier_coord_embed(disparity.unsqueeze(-1), N_freqs=15, normalizer=3.14 / normalizer).half(), (0, 1))


def features(self: nn.Module, left: torch.Tensor, right: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """`NMRF.extract_feature`: both images scaled in one pass."""
    m: Any = self
    pair = stereo_ops.norm_pad_pair(stereo_ops.load(left.device), left, right, m.statistics, pads=(0, 0, 0, 0))
    maps = [f.chunk(2) for f in reversed(m.layers(m.backbone, pair))]  # low to high resolution
    return [f[0] for f in maps], [f[1] for f in maps]


def volume(left: torch.Tensor, right: torch.Tensor, disparities: int, groups: int) -> torch.Tensor:
    """`build_correlation_volume` of up to 8 groups as fp16 `[B * H * W, D, 8]`, zeros behind the groups."""
    b, c, h, w = left.shape
    out = left.new_zeros((b, h, w, disparities, 8), dtype=torch.float16)
    k = stereo_ops.load(left.device)
    for g, pair in enumerate(zip(left.chunk(groups, 1), right.chunk(groups, 1), strict=True)):
        stereo_ops.corr_volume(k, *pair, out[..., g].permute(0, 3, 1, 2), groups / c)
    return out.view(-1, disparities, 8)


def fuse_lines(dpn: Any, encoder: nn.Sequential) -> None:  # noqa: ANN401 - a `DPN` on the device
    """What `proposals` and `propagate` read; `encoder`: the layers of the seeds' correlations.

    Raises:
        BackendUnavailableError: Not 4 correlation groups.
    """
    if dpn.cost_group != 4:
        msg = f"NMRF kernels: 4 correlation groups, got {dpn.cost_group}"
        raise BackendUnavailableError(msg)
    lines = []
    for conv, act in ((dpn.mlp[0], RELU), (dpn.mlp[2], RELU), (dpn.mlp[4], 0)):
        k, c, _ = conv.weight.shape
        weight = F.pad(conv.weight[:, :, None], (0, 0, 0, 0, 0, -c % 8, 0, -k % 8))
        lines.append((weight.contiguous(memory_format=torch.channels_last), F.pad(conv.bias, (0, -k % 8)), act))
    dpn.lines = lines
    first = cast("nn.Linear", encoder[0])  # its correlations: 9 disparities of 4 groups instead of 4 groups of 9
    first.weight.data = first.weight.unflatten(1, (4, 9)).transpose(1, 2).flatten(1).contiguous()


def proposals(self: Any, corr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - a `DPN`
    """The probabilities and the label seeds of a `volume`: `DPN.mlp` along its disparities is one map's, 1 x 5."""
    x = corr[None].permute(0, 3, 1, 2)
    for weight, bias, act in self.lines:
        x = conv_fused(x, weight, bias, None, (0, 2), (1, 1), act)
    prob = F.softmax(x[0, 0].float(), dim=-1)
    out = F.max_pool1d(prob.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    return prob, topk_indices(torch.where((prob != out) & (prob > self.eps), self.eps, prob), self.num_proposals)


def propagate(
    self: Any,  # noqa: ANN401 - a `Propagation`
    encoder: nn.Sequential,
    corr: torch.Tensor,
    label_seed: torch.Tensor,
    context: torch.Tensor,
    *prior: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`Propagation.forward` of a `volume`; `prior`: maps `[B, H, W, C]` that `proj` reads before the embedding."""
    n, (p, d, _) = label_seed.shape[-1], corr.shape
    b, h, w, _ = context.shape
    offset = torch.arange(-4, 5, device=corr.device)
    at = (label_seed[..., None] + offset).clamp(0, d - 1).view(p, -1)
    near = corr.view(torch.int64)[..., 0].gather(1, at).view(torch.float16)  # the 4 groups of a disparity at once
    near = encoder(near.view(b, h, w, n, -1))
    label_seed = label_seed.float()
    parts = (near, *(t[:, :, :, None] for t in prior), embedding(label_seed.view(b, h, w, n), 64))
    x = near.new_empty((b, h, w, n, sum(t.shape[-1] for t in parts)))
    for to, part in zip(x.split([t.shape[-1] for t in parts], -1), parts, strict=True):
        to.view(torch.int64).copy_(part.view(torch.int64))
    x = fused(self.proj, x)
    context = context[:, :, :, None].expand(-1, -1, -1, n, -1)
    for layer in self.layers:
        x = layer(x, context)
    return self.norm(x), label_seed
