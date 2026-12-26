"""EMA-VFI runners: `MultiScaleFlow` on the `MotionFormer` backbone and its `Model.inference` call.

As upstream `Trainer.Model.inference` (called as `benchmark/MiddleBury.py`): the two frames in `[0, 1]` (BGR, as
`cv2.imread`; replicate-padded to a multiple of 32, centred) go through the backbone together; its window-attention
stages (1/8 and 1/16) let each frame attend to the other and return appearance and motion features; two heads refine
the flow to both frames and the fusion mask from 1/16 to full size, the U-Net adds a residual to the blend of both
warped frames. `tta` = upstream's `fast_TTA`: the pair and its 180-degree rotation in one batch, averaged.

`_interpolate` is `MultiScaleFlow.forward` without its unused outputs (the per-stage flows, masks and blends): the
window masks and position windows are built once per shape (upstream builds the shift mask on the CPU every call and
caches it in buffers registered during forward), the flow and mask are accumulated and warped in float32, and the
features and convolutions run in the runner's dtype.
"""

from __future__ import annotations

import itertools
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.patch import base_type, override
from fastforks._core.upload import retain_for_cuda_graph
from fastforks._optimize import ops as fvm
from fastforks.interpolation._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, ema_warp, sr_ops
from fastforks.shared.cuda_graphs import plan_graphs
from fastforks.shared.swin_sr import roll

from .net import MotionFormer, MultiScaleFlow
from .net.feature_extractor import Mlp, window_partition, window_reverse
from .net.flow_estimation import Head
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.interpolation._runner import Context

    from .net.feature_extractor import InterFrameAttention, MotionFormerBlock

Cache = dict[tuple[Any, ...], Any]
_TABLES = 32  # fixed: not an architecture number; tables kept, oldest out first (about four sizes)


def _cached(cache: Cache | None, key: tuple[Any, ...], build: Callable[[], tuple]) -> tuple:
    """The tables of `key`; a CUDA graph that reads them keeps them after they left the cache."""
    out = None if cache is None else cache.get(key)
    if out is None:
        out = build()
        if cache is not None and type(out[0]) is torch.Tensor:  # not a traced one (an MLX export's fake tensor)
            while len(cache) >= _TABLES:
                del cache[next(iter(cache))]
            cache[key] = out
    retain_for_cuda_graph(*(t for t in out if t is not None))
    return out


def _config(p: Params) -> tuple[dict[str, Any], dict[str, Any]]:
    """config.py `init_model_config(F=width, W=window, depth=depths)`: the backbone's and the flow model's kwargs."""
    f, d, w = p.width, list(p.depths), p.window
    common = {
        "embed_dims": [f, 2 * f, 4 * f, 8 * f, 16 * f],
        "motion_dims": [0, 0, 0, 8 * f // d[-2], 16 * f // d[-1]],
        "num_heads": [8 * f // 32, 16 * f // 32],
        "depths": d,
        "window_sizes": [w, w],
    }
    backbone = {**common, "mlp_ratios": [4, 4], "qkv_bias": True, "norm_layer": partial(torch.nn.LayerNorm, eps=1e-6)}
    return backbone, {**common, "scales": [4, 8, 16], "hidden_dims": [4 * f, 4 * f], "c": f}


def _regions(h: int, w: int, hs: tuple[slice, ...], ws: tuple[slice, ...]) -> torch.Tensor:
    """`[1, h, w, 1]` region ids: `cnt` over the `hs` x `ws` slices (upstream's `img_mask` / `shift_mask`)."""
    m = torch.zeros((1, h, w, 1))
    for i, a in enumerate(hs):
        for j, b in enumerate(ws):
            m[:, a, b, :] = i * len(ws) + j
    return m


def _pairs(regions: torch.Tensor, window: tuple[int, int]) -> torch.Tensor:
    """`[nW, N, N]` 0 where two tokens of a window share a region, else 1."""
    mw = window_partition(regions, window).squeeze(-1)
    return (mw.unsqueeze(1) - mw.unsqueeze(2) != 0).float()


def _mask(h: int, w: int, window: tuple[int, int], shift: tuple[int, int]) -> torch.Tensor | None:
    """The additive `[nW, N, N]` attention mask of a block (-100 across padding / shift regions) or None.

    Upstream `pad_if_needed` (centred padding) and `MotionFormerBlock.forward`'s shift mask, merged as there.
    """
    ph, pw = -h % window[0], -w % window[1]
    hp, wp = h + ph, w + pw
    pad = None
    if ph or pw:
        hs = (slice(0, ph // 2), slice(ph // 2, h + ph // 2), slice(h + ph // 2, None))
        ws = (slice(0, pw // 2), slice(pw // 2, w + pw // 2), slice(w + pw // 2, None))
        pad = _pairs(_regions(hp, wp, hs, ws), window)
    if not (shift[0] or shift[1]):
        return None if pad is None else pad * -100.0
    hs = (slice(0, -window[0]), slice(-window[0], -shift[0]), slice(-shift[0], None))
    ws = (slice(0, -window[1]), slice(-window[1], -shift[1]), slice(-shift[1], None))
    m = _pairs(_regions(hp, wp, hs, ws), window)
    if pad is not None:
        m = torch.maximum(m, pad)
    return m * -100.0


def _padded(x: torch.Tensor, window: tuple[int, int]) -> torch.Tensor:
    """`[B, H, W, C]` zero-padded (centred) to multiples of the window (upstream `pad_if_needed`)."""
    h, w = x.shape[1:3]
    ph, pw = -h % window[0], -w % window[1]
    if not (ph or pw):
        return x
    return F.pad(x, (0, 0, pw // 2, pw - pw // 2, ph // 2, ph - ph // 2))


def _depadded(x: torch.Tensor, h: int, w: int, window: tuple[int, int]) -> torch.Tensor:
    ph, pw = -h % window[0], -w % window[1]
    return x[:, ph // 2 : ph // 2 + h, pw // 2 : pw // 2 + w, :]


def _rolled(x: torch.Tensor, shift: tuple[int, int], sign: int) -> torch.Tensor:
    return roll(x, (sign * shift[0], sign * shift[1]), (1, 2)) if shift[0] or shift[1] else x


def _eager_cuda(x: torch.Tensor) -> bool:
    """Whether inference can reuse owned CUDA activations."""
    return x.is_cuda and not (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled())


def _attention(
    m: InterFrameAttention, x1: torch.Tensor, x2: torch.Tensor, cor: torch.Tensor, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """`InterFrameAttention.forward`: one softmax for the appearance (`attn @ v`) and the motion (`attn @ cor`)."""
    b, n, c = x1.shape
    heads, md = m.num_heads, m.motion_dim
    q = m.q(x1).reshape(b, n, heads, c // heads).transpose(1, 2)
    k, v = m.kv(x2).reshape(b, n, 2, heads, c // heads).permute(2, 0, 3, 1, 4)
    cor_ = m.cor_embed(cor)
    ce = cor_.reshape(b, n, heads, md // heads).transpose(1, 2)
    attn = q @ k.transpose(-2, -1)
    del q, k
    reuse = _eager_cuda(attn)
    attn = attn.mul_(m.scale) if reuse else attn * m.scale
    if mask is not None:
        nw = mask.shape[0]
        grouped = attn.view(b // nw, nw, heads, n, n)
        bias = mask[None, :, None].to(attn.dtype)
        attn = (grouped.add_(bias) if reuse else grouped + bias).view(b, heads, n, n)
        del grouped, bias
    attn = attn.softmax(dim=-1)
    out = attn @ torch.cat((v, ce), -1)  # one product for both (upstream: two)
    x = m.proj(out[..., : c // heads].transpose(1, 2).reshape(b, n, c))
    motion = m.motion_proj(out[..., c // heads :].transpose(1, 2).reshape(b, n, md) - cor_)
    return x, motion


def _sizes(blk: MotionFormerBlock) -> tuple[tuple[int, int], tuple[int, int]]:
    """The block's window and shift (upstream `to_2tuple`s)."""
    return cast("tuple[int, int]", blk.window_size), cast("tuple[int, int]", blk.shift_size)


def _window_index(
    h: int, w: int, window: tuple[int, int], shift: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Token gathers of a block's windows: `(src, pad, inv)` over the flattened `H*W` pixels.

    The windows (`window_partition` of the padded image rolled by `-shift`, every batch alike) are `x[:, src]` with
    the `pad` tokens zeroed; the image back (`window_reverse`, rolled by `shift`, cropped) is `windows[:, inv]`.
    """
    (wh, ww), (ph, pw) = window, (-h % window[0], -w % window[1])
    hp, wp = h + ph, w + pw
    rows = ((torch.arange(hp) + shift[0]) % hp - ph // 2).view(hp // wh, 1, wh, 1)
    cols = ((torch.arange(wp) + shift[1]) % wp - pw // 2).view(1, wp // ww, 1, ww)
    valid = ((rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)).flatten()
    src = (rows.clamp(0, h - 1) * w + cols.clamp(0, w - 1)).flatten()
    inv = torch.empty(h * w, dtype=torch.long)
    inv[src[valid]] = torch.arange(src.numel())[valid]
    pad = (~valid).nonzero().flatten()
    return src, pad if pad.numel() else None, inv


def _gathers(blk: MotionFormerBlock, h: int, w: int, x: torch.Tensor, cache: Cache | None) -> tuple:
    """`_window_index` on `x`'s device, per `(H, W)` and block geometry."""
    win, shift = _sizes(blk)
    key = ("gather", h, w, win, shift, x.device)
    return _cached(
        cache, key, lambda: tuple(None if t is None else t.to(x.device) for t in _window_index(h, w, win, shift))
    )


def _former_block(  # noqa: PLR0913, PLR0917 - upstream's arguments + the per-shape constants
    blk: MotionFormerBlock,
    x: torch.Tensor,
    cor_win: torch.Tensor,
    mask: torch.Tensor | None,
    h: int,
    w: int,
    cache: Cache | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`MotionFormerBlock.forward` with the shape's mask and position windows given (`[2B, H*W, C]` in and out).

    CUDA inference moves the tokens into and out of the windows with one gather each (`_window_index`, the same
    values); padding, rolling and (un)partitioning cost three copies each way (ema-vfi 1080p: 131.4 -> 127.9 ms).
    """
    win, shift = _sizes(blk)
    b2, _, c = x.shape
    gather = _gathers(blk, h, w, x, cache) if _eager_cuda(x) else None
    if gather is not None:
        src, pad, _ = gather
        xw = x.index_select(1, src)
        if pad is not None:
            xw.index_fill_(1, pad, 0)
        xn = blk.norm1(xw.view(-1, win[0] * win[1], c))
        del xw
        hp = wp = 0
    else:
        xp = _rolled(_padded(x.view(b2, h, w, c), win), shift, -1)
        hp, wp = xp.shape[1:3]
        xn = blk.norm1(window_partition(xp, win))
        del xp
    half = xn.shape[0] // 2
    app, motion = _attention(blk.attn, xn, torch.cat((xn[half:], xn[:half])), cor_win, mask)
    xn = xn.add_(app) if _eager_cuda(xn) else xn + app  # upstream: the residual on the normed tokens
    del app
    if gather is not None:
        back = xn.view(b2, -1, c).index_select(1, gather[2])
        motion = motion.view(b2, -1, motion.shape[-1]).index_select(1, gather[2])
    else:
        back = _depadded(_rolled(window_reverse(xn, win, hp, wp), shift, 1), h, w, win).reshape(b2, h * w, c)
        motion = _depadded(_rolled(window_reverse(motion, win, hp, wp), shift, 1), h, w, win).reshape(b2, h * w, -1)
    return back + blk.mlp(blk.norm2(back), h, w), motion


def _constants(blk: MotionFormerBlock, shape: tuple[int, int, int], x: torch.Tensor, cache: Cache | None) -> tuple:
    """The block's attention mask and position windows (upstream `get_cor`, padded and rolled), per `(B, H, W)`."""
    b2, h, w = shape
    win, shift = _sizes(blk)
    key = (b2, h, w, win, shift, x.device, x.dtype)

    def build() -> tuple:
        gx = torch.linspace(-1.0, 1.0, w, device=x.device).view(1, 1, w).expand(b2, h, w)
        gy = torch.linspace(-1.0, 1.0, h, device=x.device).view(1, h, 1).expand(b2, h, w)
        cor = _rolled(_padded(torch.stack((gx, gy), -1), win), shift, -1)
        mask = _mask(h, w, win, shift)
        return window_partition(cor, win).to(x.dtype), None if mask is None else mask.to(x.device)

    return _cached(cache, key, build)


def _backbone(
    m: MotionFormer, x1: torch.Tensor, x2: torch.Tensor, cache: Cache | None, *, channels_last: bool = False
) -> tuple[list[torch.Tensor], list[torch.Tensor | None]]:
    """`MotionFormer.forward`: appearance features of all 5 stages and motion features of the attention stages."""
    x = torch.cat((x1, x2), 0)
    b2 = x.shape[0]
    af: list[torch.Tensor] = []
    mf: list[torch.Tensor | None] = []
    xs: list[torch.Tensor] = []
    for i in range(m.num_stages):
        embed: Any = getattr(m, f"patch_embed{i + 1}", None)
        block = getattr(m, f"block{i + 1}")
        if i < m.conv_stages:
            x = block(x if embed is None else embed(x))
            xs.append(x)
            mf.append(None)
        else:
            x, h, w = embed(xs) if i == m.conv_stages else embed(x)
            motions = []
            for blk in block:
                cor_win, mask = _constants(blk, (b2, h, w), x, cache)
                x, xm = _former_block(blk, x, cor_win, mask, h, w, cache)
                motions.append(xm.reshape(b2, h, w, -1).permute(0, 3, 1, 2))
            x = getattr(m, f"norm{i + 1}")(x).reshape(b2, h, w, -1).permute(0, 3, 1, 2)
            x = x if channels_last and _eager_cuda(x) else x.contiguous()  # kept NHWC for the convs and warps
            mf.append(torch.cat(motions, 1))
        af.append(x)
    return af, mf


def _warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Upstream `warp` (bilinear, border, align_corners) in float32: `x` `[B, C, H, W]` by `flow` `[B, 2, H, W]`."""
    h, w = flow.shape[-2:]
    gx = torch.linspace(-1.0, 1.0, w, device=flow.device).view(1, 1, w)
    gy = torch.linspace(-1.0, 1.0, h, device=flow.device).view(1, h, 1)
    f = flow.float()
    g = torch.stack((gx + f[:, 0] / ((w - 1.0) / 2.0), gy + f[:, 1] / ((h - 1.0) / 2.0)), -1)
    return F.grid_sample(x.float(), g, mode="bilinear", padding_mode="border", align_corners=True)


def _warp_pair(x0: torch.Tensor, x1: torch.Tensor, flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _warp(x0, flow[:, :2]), _warp(x1, flow[:, 2:4])


def _head(
    hd: Head, motion: torch.Tensor, xs: tuple[torch.Tensor, ...], flow: torch.Tensor | None, fmt: torch.memory_format
) -> tuple[torch.Tensor, torch.Tensor]:
    """`Head.forward(motion, cat(xs), flow)`: the flow and mask update at full size in float32.

    Its convs run in the features' dtype. Bilinear resizing works per channel, so the pieces are resized one by one
    and concatenated at the head's size instead of concatenating them at full size first (the same values).
    """
    s = hd.scale
    motion = hd.upsample(motion)
    if s != 4:  # noqa: PLR2004 - upstream's 1/4 head
        xs = tuple(F.interpolate(x, scale_factor=4.0 / s, mode="bilinear", align_corners=False) for x in xs)
    if flow is not None:
        if s != 4:  # noqa: PLR2004
            flow = F.interpolate(flow, scale_factor=4.0 / s, mode="bilinear", align_corners=False) * 4.0 / s
        xs = (*xs, flow)
    pieces = [motion, *(x.to(motion.dtype, memory_format=fmt) for x in xs)]
    if pad := getattr(hd, "pad_in", 0):  # Kernels: zero channels up to the padded first conv's multiple of 8
        pieces.append(motion.new_zeros((motion.shape[0], pad, *motion.shape[2:])).to(memory_format=fmt))
    y = hd.conv(torch.cat(pieces, 1)).float()
    if s != 4:  # noqa: PLR2004
        y = F.interpolate(y, scale_factor=s // 4, mode="bilinear", align_corners=False)
        return y[:, :4] * (s // 4), y[:, 4:5]
    return y[:, :4], y[:, 4:5]


def _refine_warped(
    net: MultiScaleFlow,
    parts: tuple[torch.Tensor, ...],
    features: list[torch.Tensor],
    stack: Callable[[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Run each U-Net block as soon as its pair of warped features is available, releasing that scale's inputs."""
    unet = net.unet
    flow = parts[-1]
    inputs = parts
    if pad := getattr(unet, "pad_in", 0):  # Kernels: down0's zero input channels, before the flow
        inputs = (*parts[:-1], features[0].new_zeros((1, 1, 1, 1)).expand(flow.shape[0], pad, *flow.shape[2:]), flow)
    skips = []
    decoder = (unet.up1, unet.up2, unet.up3)
    features.reverse()  # pop in fine-to-coarse order so already consumed backbone activations can be freed
    for index, block in enumerate((unet.down0, unet.down1, unet.down2, unet.down3, unet.up0)):
        if index:
            flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        stacked = stack(inputs, features.pop(), flow)
        y = block(stacked)
        del stacked
        if index < len(decoder):  # down0, down1 and down2 feed the matching decoder skip
            skips.append(y)
        inputs = (y,)
    y = inputs[0]
    for block in decoder:
        y = block(torch.cat((y, skips.pop()), 1))
    return torch.sigmoid(unet.conv(y))


def _staged_inputs(
    unet: torch.nn.Module, parts: tuple[torch.Tensor, ...], dtype: torch.dtype, fmt: torch.memory_format
) -> list:
    """The U-Net's leading inputs; Kernels' padded down0 gets zero channels appended to the mask (before the flow)."""
    ins = [p.to(dtype, memory_format=fmt) for p in parts]
    if pad := getattr(unet, "pad_in", 0):
        ins[4] = torch.cat((ins[4], ins[4].new_zeros((ins[4].shape[0], pad, *ins[4].shape[2:]))), 1)
    return ins


# `_encode`'s result: both frames, their appearance and motion features, the layout of the convolutions' inputs
_Encoded = tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor | None], torch.memory_format]


def _interpolate(  # noqa: PLR0913
    net: MultiScaleFlow,
    img0: torch.Tensor,
    img1: torch.Tensor,
    t: torch.Tensor,
    cache: Cache | None,
    *,
    fused: bool = False,
    stream_warps: bool = False,
    flow_scale: float = 1.0,
) -> torch.Tensor:
    """`MultiScaleFlow.forward(cat(img0, img1), t)[3]` for float32 `[B, 3, H, W]` frames, `t` `[B, 1, 1, 1]`."""
    small = _small(net, img0, img1, cache, flow_scale)
    return _decode(net, *_encode(net, img0, img1, cache), t, fused=fused, stream_warps=stream_warps, small=small)


def _small(
    net: MultiScaleFlow, img0: torch.Tensor, img1: torch.Tensor, cache: Cache | None, flow_scale: float
) -> _Encoded | None:
    """The frames and features the flow is estimated from when that is not at full size (upstream `hr_inference`)."""
    if flow_scale == 1:
        return None
    small = (F.interpolate(x, scale_factor=flow_scale, mode="bilinear", align_corners=False) for x in (img0, img1))
    return _encode(net, *small, cache)


def _encode(net: MultiScaleFlow, img0: torch.Tensor, img1: torch.Tensor, cache: Cache | None) -> _Encoded:
    """Prepare both input images and their shared motion and appearance features."""
    dtype = next(net.parameters()).dtype
    cl = net.unet.conv.weight.is_contiguous(memory_format=torch.channels_last) and img0.is_cuda
    fmt = torch.channels_last if cl else torch.contiguous_format  # the convolutions' inputs in NHWC on CUDA
    img0, img1 = (x.contiguous(memory_format=fmt) for x in (img0, img1))
    af, mf = _backbone(net.feature_bone, img0.to(dtype), img1.to(dtype), cache, channels_last=cl)
    return img0, img1, af, mf, fmt


def _decode(  # noqa: PLR0913, PLR0917
    net: MultiScaleFlow,
    img0: torch.Tensor,
    img1: torch.Tensor,
    af: list[torch.Tensor],
    mf: list[torch.Tensor | None],
    fmt: torch.memory_format,
    t: torch.Tensor,
    *,
    fused: bool,
    stream_warps: bool,
    small: _Encoded | None = None,
) -> torch.Tensor:
    b = img0.shape[0]
    dtype = next(net.parameters()).dtype
    flow, mask, warped0, warped1 = _flow(net, *(small or (img0, img1, af, mf, fmt)), t, fused=fused)
    if small is not None:
        up = img0.shape[-1] / small[0].shape[-1]
        flow = F.interpolate(flow, scale_factor=up, mode="bilinear", align_corners=False).mul_(up)
        mask = F.interpolate(mask, scale_factor=up, mode="bilinear", align_corners=False)
        warped0, warped1 = (ema_warp.pair if fused else _warp_pair)(img0, img1, flow)
    parts = (img0, img1, warped0, warped1, mask, flow)
    if fused:
        del mf
        tmp = _refine_warped(net, parts, af, ema_warp.stack)
    elif stream_warps:
        del mf

        def stack(inputs: tuple[torch.Tensor, ...], features: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
            left = _warp(features[:b], coords[:, :2]).to(dtype, memory_format=fmt)
            right = _warp(features[b:], coords[:, 2:4]).to(dtype, memory_format=fmt)
            normalized = tuple(p.to(dtype, memory_format=fmt) for p in inputs)
            return torch.cat((*normalized, left, right), 1)

        tmp = _refine_warped(net, parts, af, stack)
    else:
        c0, c1, fl = [], [], flow
        for i, x in enumerate(af):  # MultiScaleFlow.warp_features
            if i:
                fl = F.interpolate(fl, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
            c0.append(_warp(x[:b], fl[:, :2]).to(dtype, memory_format=fmt))
            c1.append(_warp(x[b:], fl[:, 2:4]).to(dtype, memory_format=fmt))
        tmp = net.unet(*_staged_inputs(net.unet, parts, dtype, fmt), c0, c1)
    res = tmp[:, :3].float() * 2 - 1
    merged = torch.lerp(warped1, warped0, torch.sigmoid(mask))  # warped0 * mask + warped1 * (1 - mask)
    return torch.clamp(merged + res, 0, 1)


def _flow(  # noqa: PLR0913, PLR0917
    net: MultiScaleFlow,
    img0: torch.Tensor,
    img1: torch.Tensor,
    af: list[torch.Tensor],
    mf: list[torch.Tensor | None],
    fmt: torch.memory_format,
    t: torch.Tensor,
    *,
    fused: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The flow to both frames, the fusion mask and both warped frames."""
    b = img0.shape[0]
    flow = mask = warped0 = warped1 = None
    for i in range(net.flow_num_stage):
        m = mf[-1 - i]
        if m is None:
            msg = "EMA-VFI's heads read attention stages"
            raise ValueError(msg)
        tt = t.to(m.dtype)
        feat = torch.cat((tt * m[:b], (1 - tt) * m[b:], af[-1 - i][:b], af[-1 - i][b:]), 1)
        hd = cast("Head", net.block[i])
        if flow is None or mask is None or warped0 is None or warped1 is None:
            flow, mask = _head(hd, feat, (img0, img1), None, fmt)
        else:
            flow_, mask_ = _head(hd, feat, (img0, img1, warped0, warped1, mask), flow, fmt)
            flow, mask = flow + flow_, mask + mask_
            del flow_, mask_
        del m, feat
        warped0, warped1 = (ema_warp.pair if fused else _warp_pair)(img0, img1, flow)
    if flow is None or mask is None or warped0 is None or warped1 is None:
        msg = "EMA-VFI needs at least one head"
        raise ValueError(msg)
    return flow, mask, warped0, warped1


def _frame(  # noqa: PLR0913
    net: MultiScaleFlow,
    pair: tuple[torch.Tensor, torch.Tensor],
    t: torch.Tensor,
    cache: Cache | None,
    *,
    tta: bool,
    fused: bool = False,
    stream_warps: bool = False,
    flow_scale: float = 1.0,
) -> torch.Tensor:
    """`Model.inference` on RGB frames: BGR in and out; `tta` = `fast_TTA` (the pair turned by 180 degrees, mean)."""
    i0, i1 = _input_pair(pair, tta=tta)
    time = t.repeat(2, 1, 1, 1) if tta else t
    pred = _interpolate(net, i0, i1, time, cache, fused=fused, stream_warps=stream_warps, flow_scale=flow_scale)
    return _rgb(pred, tta=tta)


def _input_pair(pair: tuple[torch.Tensor, torch.Tensor], *, tta: bool) -> tuple[torch.Tensor, torch.Tensor]:
    i0, i1 = pair[0].flip(1), pair[1].flip(1)
    if tta:
        return torch.cat((i0, i0.flip(2, 3))), torch.cat((i1, i1.flip(2, 3)))
    return i0, i1


def _rgb(pred: torch.Tensor, *, tta: bool) -> torch.Tensor:
    if tta:
        b = pred.shape[0] // 2
        pred = (pred[:b] + pred[b:].flip(2, 3)) / 2
    return pred.flip(1)


def _loaded(ctx: Context) -> MultiScaleFlow:
    """Upstream's network with the variant's checkpoint (float32, CPU)."""
    backbone, flow = _config(ctx.params)
    net = MultiScaleFlow(MotionFormer(**backbone), **flow)
    sd = {  # Trainer.Model.load_model's convert: DDP prefixes, no cached shift masks
        k.removeprefix("module."): v for k, v in ctx.state_dict().items() if "attn_mask" not in k and "HW" not in k
    }
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net.eval()


def _net(ctx: Context) -> MultiScaleFlow:
    net = _loaded(ctx).to(ctx.device, getattr(torch, ctx.dtype))
    return net.to(memory_format=torch.channels_last) if net.unet.conv.weight.is_cuda else net


class Portable(Runner):
    """Plain PyTorch in the card's dtype (the flow, the mask and the warps in float32)."""

    dtypes = ("float32", "float16")
    Params = Params
    compiled_methods = ("__call__", "frames")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        self.cache: Cache = {}

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor, timestep: float) -> dict[str, torch.Tensor]:
        """The frame at `timestep` of a padded batch."""
        t = torch.full((image1.shape[0], 1, 1, 1), timestep, device=image1.device)
        return {"frame": self._run(image1, image2, t)}

    def _run(self, image1: torch.Tensor, image2: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        p, stream = self.ctx.params, _eager_cuda(image1)
        pair = image1, image2
        return _frame(self.net, pair, t, self.cache, tta=p.tta, stream_warps=stream, flow_scale=p.flow_scale)

    def frames(self, image1: torch.Tensor, image2: torch.Tensor, timesteps: tuple[float, ...]) -> list[torch.Tensor]:
        """Reuse the MotionFormer output for the whole sequence."""
        return self._frames(image1, image2, timesteps, fused=False)

    def _frames(
        self, image1: torch.Tensor, image2: torch.Tensor, timesteps: tuple[float, ...], *, fused: bool
    ) -> list[torch.Tensor]:
        tta = self.ctx.params.tta
        pair = _input_pair((image1, image2), tta=tta)
        small = _small(self.net, *pair, self.cache, self.ctx.params.flow_scale)
        i0, i1, af, mf, fmt = _encode(self.net, *pair, self.cache)
        out = []
        for i, time in enumerate(timesteps):
            t = torch.full((i0.shape[0], 1, 1, 1), time, device=i0.device)
            # Refinement consumes the appearance list. Let it free each level on the final pass.
            features = af if i == len(timesteps) - 1 else af.copy()
            pred = _decode(
                self.net, i0, i1, features, mf, fmt, t, fused=fused, stream_warps=_eager_cuda(i0), small=small
            )
            out.append(_rgb(pred, tta=tta))
            del pred
        return out

    def module(self) -> torch.nn.Module:
        """The network; returns the middle frame (time 0.5)."""
        p = self.ctx.params

        def run(net: MultiScaleFlow, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
            t = torch.full((image1.shape[0], 1, 1, 1), 0.5, device=image1.device)
            return _frame(net, (image1, image2), t, None, tta=p.tta, flow_scale=p.flow_scale)

        return Forward(self.net, run)


def _conv_prelu(conv: Any, act: torch.nn.PReLU, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - see `_fusable`
    """`prelu(conv(x) + bias)`: the conv, then bias + PReLU in one in-place pass (`sr_ops`)."""
    if isinstance(conv, torch.nn.ConvTranspose2d):
        y = conv._deconv(x)  # noqa: SLF001 - `cudnn_hacc.fuse_deconv`
    else:
        y = cudnn_hacc.conv_half_acc(x, conv.weight, None, conv.padding, conv.stride, conv.dilation)
    return sr_ops.bias_activation(y, conv.bias, act.weight)


def _fusable(m: torch.nn.Module, act: torch.nn.Module) -> bool:
    """`m` then `act` is a dense conv or transposed conv with a bias, then a per-channel PReLU."""
    if not (isinstance(act, torch.nn.PReLU) and act.weight.numel() == getattr(m, "out_channels", 0) > 1):
        return False
    conv = base_type(m) in (torch.nn.Conv2d, torch.nn.ConvTranspose2d)
    return conv and getattr(m, "groups", 0) == 1 and getattr(m, "bias", None) is not None


_UNET_ZEROS_AT = 13  # fixed: after img0, img1, warped0, warped1 (3 channels each) and mask, before the flow (4)


def _pad_input(conv: torch.nn.Conv2d, at: int) -> int:
    """Insert zero input channels at `at` so the conv has a multiple of 8 inputs; returns how many.

    `cudnn_hacc` otherwise pads the 49/70-channel input on every call (a full extra copy).
    The caller feeds zero channels at the same place.
    """
    pad = -conv.in_channels % 8
    if pad:
        w = conv.weight.detach()
        fmt = torch.channels_last if w.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
        w = torch.cat((w[:, :at], w.new_zeros((w.shape[0], pad, *w.shape[2:])), w[:, at:]), 1)
        conv.weight = torch.nn.Parameter(w.contiguous(memory_format=fmt), requires_grad=False)
        conv.in_channels += pad
    return pad


def _sequential(seq: torch.nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """The Sequential with each (conv, PReLU) pair as one conv + epilogue."""
    mods = list(seq)
    i = 0
    while i < len(mods):
        m = mods[i]
        if i + 1 < len(mods) and _fusable(m, mods[i + 1]):
            x = _conv_prelu(m, cast("torch.nn.PReLU", mods[i + 1]), x)
            i += 2
        else:
            x = m(x)
            i += 1
    return x


def _mlp(mlp: Mlp, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """fc1, then the depthwise 3x3 with its bias and GELU as one kernel on the token map (no transposes)."""
    y = mlp.fc1(x)
    b, n, c = y.shape
    z = cudnn_hacc.module_depthwise(mlp.dwconv.dwconv, y.view(b, h, w, c).permute(0, 3, 1, 2), act=fvm.GELU)
    return mlp.fc2(z.permute(0, 2, 3, 1).reshape(b, n, c))


class Kernels(Portable):
    """float16, channels-last, fused convs and transposed convs (`cudnn_hacc`), one CUDA graph per shape."""

    module = Runner.module  # our kernels are not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network, route the dense convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        ema_warp.load(ctx.device)
        sr_ops.load(ctx.device)
        fvm.libraries(ctx.device)
        cudnn_hacc.route_convs(self.net.modules())
        for m in self.net.modules():
            if (
                isinstance(m, torch.nn.Sequential)
                and base_type(m) is torch.nn.Sequential
                and any(_fusable(a, b) for a, b in itertools.pairwise(m))
            ):
                override(m, _sequential)
            elif isinstance(m, Mlp) and base_type(m) is Mlp and cudnn_hacc.fuse_depthwise(m.dwconv.dwconv):
                override(m, _mlp)
        for hd in self.net.modules():
            if isinstance(hd, Head) and base_type(hd) is Head:
                stem = cast("torch.nn.Sequential", hd.conv[0])
                conv = cast("torch.nn.Conv2d", stem[0])
                hd.pad_in = _pad_input(conv, conv.in_channels)  # ty: ignore[invalid-assignment] - extra channel count
        self.net.unet.pad_in = _pad_input(self.net.unet.down0.conv1[0], _UNET_ZEROS_AT)  # ty: ignore[invalid-assignment] - extra channel count
        self.graphs = plan_graphs(self._eager, cudnn_hacc.capture_after(), enabled=ctx.params.cuda_graphs)

    def _eager(self, image1: torch.Tensor, image2: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        p = self.ctx.params
        return _frame(self.net, (image1, image2), t, self.cache, tta=p.tta, fused=True, flow_scale=p.flow_scale)

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor, timestep: float) -> dict[str, torch.Tensor]:
        """The frame at `timestep` of a padded batch (the time is a graph input: one graph for every time)."""
        t = torch.full((image1.shape[0], 1, 1, 1), timestep, device=image1.device)
        key = (image1.device, tuple(image1.shape))
        out = None if self.graphs is None else self.graphs.run(key, image1, image2, t)
        return {"frame": self._eager(image1, image2, t) if out is None else out}

    def frames(self, image1: torch.Tensor, image2: torch.Tensor, timesteps: tuple[float, ...]) -> list[torch.Tensor]:
        """Use the fused warps throughout the sequence."""
        return self._frames(image1, image2, timesteps, fused=True)

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        if self.graphs is not None:
            self.graphs.release()


RUNNERS = {"portable": Portable, "kernels": Kernels}
