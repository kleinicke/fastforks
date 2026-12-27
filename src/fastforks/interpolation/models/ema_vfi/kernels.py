"""The network on our kernels: `_interpolate` of `model.py` in float16 channels-last, its glue in `kernels.ema_vfi`.

`prepare` fits the weights: convs take whole lanes of 8 channels and frames in RGB order (upstream's are BGR), and each
attention block keeps what a padding token has for its projections. The only passes left that just move data are
the joins of the patch embeddings: the windows are taken inside of the attention, the heads' and the U-Net's inputs are
written in one pass, and every U-Net block writes its map into the next block's input and into the decoder's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import base_type, override
from fastforks._core.upload import retain_for_cuda_graph
from fastforks._optimize import conv_ops, ops
from fastforks.kernels import cudnn_hacc, ema_vfi, ema_warp, sr_conv, sr_ops

from .net.feature_extractor import MotionFormerBlock

if TYPE_CHECKING:
    from .net import MultiScaleFlow

Patched: TypeAlias = Any  # a module that carries our attributes and a replaced forward
Pair = tuple[torch.Tensor, torch.Tensor]
_CL = torch.channels_last
_LANE = 8

# `encode`'s result: both frames, the appearance maps of all stages, the motion token maps of the attention stages
Encoded = tuple[Pair, list[torch.Tensor], list[list[torch.Tensor]]]


def load(device: torch.device) -> None:
    """Load the kernel libraries on `device`."""
    for library in (cudnn_hacc, ema_vfi, ema_warp, sr_conv, sr_ops):
        library.load(device)
    ops.libraries(device)


# ------------------------------------------------------------------------------------------------ weights
def pad_input(conv: nn.Conv2d, at: int, pad: int | None = None) -> None:
    """Insert `pad` zero input channels at `at`, by default as many as the next multiple of 8 needs."""
    w, fmt = conv.weight.detach(), torch.channels_last if conv.weight.is_cuda else torch.contiguous_format
    pad = -conv.in_channels % _LANE if pad is None else pad
    w = torch.cat((w[:, :at], w.new_zeros((w.shape[0], pad, *w.shape[2:])), w[:, at:]), 1)
    conv.weight = nn.Parameter(w.contiguous(memory_format=fmt), requires_grad=False)
    conv.in_channels += pad


def _pad_output(conv: Patched, act: Patched) -> None:
    """Zero output channels up to a multiple of 8 for a conv and its PReLU."""
    pad = -conv.out_channels % _LANE
    w = F.pad(conv.weight.detach(), (0, 0) * 3 + (0, pad)).contiguous(memory_format=_CL)
    conv.weight = nn.Parameter(w, requires_grad=False)
    conv.bias, act.weight = (
        nn.Parameter(F.pad(p.detach(), (0, pad)), requires_grad=False) for p in (conv.bias, act.weight)
    )
    conv.out_channels += pad


def _swap_colours(conv: nn.Conv2d, at: int, images: int) -> None:
    """Let `conv` read the `images` BGR images from input channel `at` on as RGB ones."""
    for i in range(at, at + 3 * images, 3):
        conv.weight.data[:, i : i + 3] = conv.weight.data[:, i : i + 3].flip(1)


def _padding_token(blk: MotionFormerBlock) -> torch.Tensor:
    """q, k, v and position of a zero token (`ema_vfi.attention`)."""
    attn, norm = blk.attn, blk.norm1(blk.norm1.weight.new_zeros(1, blk.norm1.weight.shape[0]))
    return torch.cat((attn.q(norm), attn.kv(norm), attn.cor_embed(norm.new_zeros(1, 2))), 1)[0]


@torch.no_grad()
def prepare(net: MultiScaleFlow) -> None:
    """Fit the weights of the float16 `net` on its CUDA device to `encode` and `decode`."""
    bone, unet = cast("Patched", net.feature_bone), cast("Patched", net.unet)
    stem = bone.block1.conv[0]
    _swap_colours(stem, 0, 1)
    pad_input(stem, 3)
    for i, hd in enumerate(cast("Patched", net.block)):
        first, (last, act) = hd.conv[0][0], hd.conv[-1]
        images = 4 if i else 2
        _swap_colours(first, first.in_channels - (17 if i else 6), images)
        pad_input(first, first.in_channels)
        _pad_output(last, act)
    down = unet.down0.conv1[0]
    _swap_colours(down, 0, 4)
    pad_input(down, 13, ema_vfi.REFINE_PAD)  # after the frames, the warped frames and the mask
    for p in (unet.conv.weight, unet.conv.bias):  # residual channels in RGB order
        p.data = p.data.flip(0).contiguous(memory_format=_CL if p.ndim == 4 else torch.contiguous_format)  # noqa: PLR2004
    cudnn_hacc.route_convs(net.modules())
    for m in list(net.modules()):
        if base_type(m) is nn.Sequential and any(isinstance(act, nn.PReLU) for act in m.children()):
            override(m, _conv_acts)
        elif isinstance(m, MotionFormerBlock):
            cudnn_hacc.fuse_depthwise(m.mlp.dwconv.dwconv)
            cast("Patched", m)._pad_token = _padding_token(m)  # noqa: SLF001


# ------------------------------------------------------------------------------------------------ convolutions
def _map(like: torch.Tensor, channels: int) -> torch.Tensor:
    n, _, h, w = like.shape
    return torch.empty((n, channels, h, w), dtype=like.dtype, device=like.device, memory_format=_CL)


def _conv_act(
    conv: Patched, act: Patched, x: torch.Tensor, out: torch.Tensor | None = None, copy: torch.Tensor | None = None
) -> torch.Tensor:
    """`prelu(conv(x) + bias)` into `out` (and `copy`), channel slices of wider maps."""
    if isinstance(conv, nn.ConvTranspose2d):
        y = conv._deconv(x, out=out)  # noqa: SLF001 - `cudnn_hacc.fuse_deconv`
    elif conv.stride == (1, 1) and conv.kernel_size == (3, 3):
        y = _map(x, conv.out_channels) if out is None else out
        return sr_conv.load(x.device).conv(x, conv.weight, conv.bias, y, prelu=act.weight, copy=copy)
    else:
        y = cudnn_hacc.conv_half_acc(x, conv.weight, None, conv.padding, conv.stride, conv.dilation, out=out)
    return sr_ops.bias_activation(y, conv.bias, act.weight)


def _conv_acts(seq: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """A Sequential of (conv, PReLU) pairs, or of one after a module of its own."""
    mods = list(seq)
    while mods:
        m = mods.pop(0)
        x = _conv_act(m, mods.pop(0), x) if mods and isinstance(mods[0], nn.PReLU) else m(x)
    return x


# ------------------------------------------------------------------------------------------------ backbone
def _positions(h: int, w: int, like: torch.Tensor, cache: dict) -> torch.Tensor:
    """Upstream's `get_cor` as `[h * w, 2]` tokens."""
    key = ("positions", h, w, like.device)
    if (out := cache.get(key)) is None:
        x, y = (torch.linspace(-1.0, 1.0, n, device=like.device) for n in (w, h))
        out = torch.stack((x.expand(h, w), y.view(h, 1).expand(h, w)), -1).view(h * w, 2).to(like.dtype)
        while len(cache) >= _LANE:  # about four sizes, oldest out first
            del cache[next(iter(cache))]
        cache[key] = out
    retain_for_cuda_graph(out)
    return out


def _block(blk: Patched, x: torch.Tensor, positions: torch.Tensor, h: int, w: int) -> Pair:
    """`MotionFormerBlock.forward` on `[2N, h * w, C]` tokens: the tokens and their motion."""
    attn, mlp = blk.attn, blk.mlp
    x = blk.norm1(x)
    pad = blk._pad_token  # noqa: SLF001 - set by `prepare`
    app, motion = ema_vfi.attention(attn.q(x), attn.kv(x), attn.cor_embed(positions), pad, (h, w), blk.shift_size[0])
    x = conv_ops.linear(app, attn.proj.weight, attn.proj.bias, x)  # upstream: the residual on the normed tokens
    del app
    motion = attn.motion_proj(motion)
    y = mlp.fc1(blk.norm2(x))
    b, n, c = y.shape
    y = cudnn_hacc.module_depthwise(mlp.dwconv.dwconv, y.view(b, h, w, c).permute(0, 3, 1, 2), act=conv_ops.GELU)
    y = y.permute(0, 2, 3, 1).reshape(b, n, c)
    return conv_ops.linear(y, mlp.fc2.weight, mlp.fc2.bias, x), motion


def encode(net: MultiScaleFlow, first: torch.Tensor, second: torch.Tensor, cache: dict) -> Encoded:
    """`MotionFormer.forward` of float32 RGB frames `[N, 3, H, W]`."""
    m = cast("Patched", net.feature_bone)
    x = conv_ops.input_nhwc8(torch.cat((first, second)))
    features, motions = [], []
    for i in range(m.num_stages):
        embed: Any = getattr(m, f"patch_embed{i + 1}", None)
        block = getattr(m, f"block{i + 1}")
        if i < m.conv_stages:
            x = block(x if embed is None else embed(x))
        else:
            x, h, w = embed(features) if i == m.conv_stages else embed(x)
            positions, moved = _positions(h, w, x, cache), []
            for blk in block:
                x, motion = _block(blk, x, positions, h, w)
                moved.append(motion)
            motions.append(moved)
            x = getattr(m, f"norm{i + 1}")(x).view(len(x), h, w, -1).permute(0, 3, 1, 2)
        features.append(x)
    return (first.contiguous(memory_format=_CL), second.contiguous(memory_format=_CL)), features, motions


# ------------------------------------------------------------------------------------------------ flow and frame
def _flow(net: MultiScaleFlow, encoded: Encoded, t: torch.Tensor) -> ema_vfi.Flow:
    """The flow to both frames, the mask and the warped frames."""
    frames, features, motions = encoded
    state = None
    for i, hd in enumerate(cast("Patched", net.block)):
        x = ema_vfi.head_input(motions[-1 - i], features[-1 - i], t, frames, state, hd.scale)
        state = ema_vfi.flow_step(hd.conv(x), frames, state)
    return cast("ema_vfi.Flow", state)


def _refined(net: MultiScaleFlow, frames: Pair, features: list[torch.Tensor], state: ema_vfi.Flow) -> torch.Tensor:
    """The U-Net's output before its sigmoid; empties `features`, so that each level is freed after its use."""
    unet, flow = cast("Patched", net.unet), state.flow
    features.reverse()
    x = ema_vfi.refine_input(frames, state, features.pop())
    joined = []  # the decoder's inputs: its map, then the encoder's of the same size
    downs, ups = (unet.down0, unet.down1, unet.down2, unet.down3), (unet.up0, unet.up1, unet.up2)
    for i, down in enumerate(downs):
        x = down.conv1(x)
        n, c = x.shape[:2]
        warped = features.pop()
        x_next, copy = _map(x, c + 2 * warped.shape[1]), None
        if i < len(ups):
            joined.append(_map(x, 2 * c))
            copy = joined[-1][:, c:]
        _conv_act(*down.conv2, x, x_next[:, :c], copy)
        del x
        flow = F.interpolate(flow, scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5
        ema_warp.pair_into(warped[:n], warped[n:], flow, x_next[:, c:])
        x = x_next
        del x_next, copy, warped
    for up in ups:
        y = joined.pop()
        _conv_act(*up, x, y[:, : y.shape[1] // 2])
        x = y
        del y
    return unet.conv(unet.up3(x))


def decode(net: MultiScaleFlow, encoded: Encoded, t: torch.Tensor, small: Encoded | None = None) -> torch.Tensor:
    """The frame at `t` (float32 `[N, 1, 1, 1]`), within 0 ... 1; `small`: a resized pair to estimate the flow from."""
    frames, features, _ = encoded
    state = _flow(net, small or encoded, t)
    if small is not None:
        up = frames[0].shape[-1] / small[0][0].shape[-1]
        flow, mask = (F.interpolate(x, scale_factor=up, mode="bilinear", align_corners=False) for x in state[:2])
        flow = flow.mul_(up).contiguous(memory_format=_CL)
        state = ema_vfi.Flow(flow, mask, *ema_warp.pair(*frames, flow))
    return ema_vfi.blend(_refined(net, frames, features, state), state)
