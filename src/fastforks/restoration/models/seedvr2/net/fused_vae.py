"""The SeedVR2 VAE (kernels): float16 convolutions in the fused passes of `shared.sd2`'s VAE.

`FusedVAE`: one frame. Every 3-D window then reads copies of it, so a convolution is the 2-D one with the kernel summed
over time. What remains is the Stable Diffusion VAE without its 1x1 latent convolutions, and with another upsampler.

`ClipVAE`: the same passes with the frames of a clip as the batch. A convolution over time puts the last frames of its
previous call in front (`_ClipPasses.past`) and runs as a volume; each upsampler is one transposed convolution.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._optimize.conv_ops import Deconv
from fastforks.kernels import cudnn_hacc
from fastforks.shared.sd2 import old_attention_names
from fastforks.shared.sd2.net.fast import FastVAE, group_norm
from fastforks.shared.sd2.net.vae import Decoder, Encoder

from ..params import CHANNELS, LATENT, SCALE, TEMPORAL_DOWN, TEMPORAL_UP
from .dit import BF
from .vae import chunks

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .vae import VAE

_ONES = 8  # constant input channels of the upsampler: they carry its bias
_LAST = 1 / 16  # the last decoder block's residual stream reaches 37000, near float16's 65504: it is stored at 1/16


def upsample_weight(w: torch.Tensor, b: torch.Tensor, conv: torch.Tensor) -> torch.Tensor:
    """`Upsample3D` of one frame as a stride-2, padding-1 transposed convolution of `x` and `_ONES` channels of ones.

    `w` `[4 t c, C, 1, 1]`, `b`: the projection before the pixel shuffle (of whose `t` frames the first is kept); its
    bias differs between the four output pixels, hence the ones. `conv` `[c, c, 3, 3]`: the convolution after it.
    """
    c = conv.shape[1]
    w = torch.cat((w[:, :, 0, 0], (b / _ONES)[:, None].expand(-1, _ONES)), 1)
    w = w.view(2, 2, -1, c, w.shape[1])[:, :, 0]
    return F.conv2d(w.permute(3, 2, 0, 1), conv, padding=2)


def upsample_weights(w: torch.Tensor, b: torch.Tensor, conv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`Upsample3D` of a clip after its first frame, as `upsample_weight` for one: `[C + _ONES, c, t + 2, 4, 4]`.

    A transposed convolution with stride `(t, 2, 2)` and padding `(2, 1, 1)` of the new frames behind the last `3 - t`
    of the frames before them. The second weight is for `t` = 2 where the frame before is the clip's first: its second
    copy is dropped, and the first stands for all before it.
    """
    c = conv.shape[1]
    w = torch.cat((w[:, :, 0, 0, 0], (b / _ONES)[:, None].expand(-1, _ONES)), 1)
    w = w.view(2, 2, -1, c, w.shape[1]).permute(4, 3, 2, 0, 1)
    rest = F.conv3d(w, conv, padding=2)
    second = F.conv3d(w[:, :, :1].expand_as(w), conv, padding=2)
    return rest, torch.cat((rest[:, :, :2], second[:, :, 2:]), 2)


def _with_ones(x: torch.Tensor) -> torch.Tensor:
    n, k, h, w = x.shape
    y = torch.empty((n, k + _ONES, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    y[:, :k] = x
    y[:, k:] = 1
    return y


class _Passes(FastVAE):
    def upconv(self, x: torch.Tensor, c: nn.Conv2d, *, exact: bool = False) -> torch.Tensor:  # noqa: ARG002 - as the base
        return self.upconvs[c](_with_ones(x), c.bias)


def _volume(x: torch.Tensor) -> torch.Tensor:
    """Channels-last frames `[T, C, H, W]` as the volume `[1, C, T, H, W]` (a view)."""
    return x.transpose(0, 1)[None]


def _frames(x: torch.Tensor) -> torch.Tensor:
    return x[0].transpose(0, 1)


class _ClipPasses(_Passes):
    """The passes on consecutive frames `[T, C, H, W]`; a clip starts with a call of one frame."""

    vae_tile_bytes = 0  # a convolution over time needs whole frames

    def __init__(self) -> None:
        super().__init__()
        self.past: dict[nn.Conv2d, tuple[torch.Tensor, ...]] = {}
        self.stride: dict[nn.Conv2d, int] = {}  # over time, where it is not 1
        self.clip_upconvs: dict[nn.Conv2d, tuple[Deconv, ...]] = {}
        self.second: set[nn.Conv2d] = set()  # upsamplers past the clip's second frame

    def forget(self) -> None:
        """End a clip."""
        self.past.clear()
        self.second.clear()

    def conv(
        self, x: torch.Tensor, c: nn.Conv2d, bias: torch.Tensor | None = None, res: torch.Tensor | None = None
    ) -> torch.Tensor:
        if c.weight.ndim == 4:  # noqa: PLR2004 - not over time
            return super().conv(x, c, bias, res)
        step = self.stride.get(c, 1)
        frames = (*self.past.get(c, (x, x)), *x.split(1))
        self.past[c] = frames[step - 3 :]
        v = _volume(torch.cat(frames))
        res = None if res is None else _volume(res)
        bias = c.bias if bias is None else bias
        return _frames(cudnn_hacc.conv_half_acc(v, c.weight, bias, (0, *c.padding), (step, *c.stride), res=res))

    def upconv(self, x: torch.Tensor, c: nn.Conv2d, *, exact: bool = False) -> torch.Tensor:  # noqa: ARG002 - as the base
        """The upsampled frames of one frame."""
        x = _with_ones(x)
        rest, *second = self.clip_upconvs[c]
        t = rest.stride[0]
        past = self.past.get(c)
        if past is None:  # the clip's first frame
            self.past[c] = (x,) * (3 - t)
            return self.upconvs[c](x, c.bias)
        frames = (*past, x)
        self.past[c] = frames[1:]
        up = second[0] if second and c not in self.second else rest
        self.second.add(c)
        return _frames(up(_volume(torch.cat(frames)), c.bias))


def _sample(moments: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    mean, logvar = moments.float().chunk(2, 1)
    z = mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * eps
    return (z * SCALE).permute(0, 2, 3, 1).to(BF)


class FusedVAE(nn.Module):
    """`VAE` for clips of one frame, from its weights."""

    passes = _Passes
    clip = False

    def __init__(self, vae: VAE) -> None:
        super().__init__()
        sd = {
            old_attention_names(k): v.float().sum(2)
            if v.ndim == 5 and not (self.clip and v.shape[2] > 1)  # noqa: PLR2004 - 3-D kernels
            else v.float()
            for k, v in vae.state_dict().items()
        }
        up = {k: sd.pop(k) for k in list(sd) if "upscale_conv" in k}
        last = "decoder.up_blocks.3.resnets."
        for k, v in sd.items():
            if k.startswith(last) and ("conv2" in k or "shortcut" in k):
                sd[k] = v * _LAST  # not in place: a float32 weight is still the one of `vae`
        with torch.device("meta"):
            self.encoder, self.decoder = Encoder(CHANNELS, LATENT), Decoder(CHANNELS, LATENT)
        self.fast = self.passes()
        for i, blk in enumerate(self.decoder.up_blocks[:-1]):
            k = f"decoder.up_blocks.{i}.upsamplers.0."
            project, after = (up[k + "upscale_conv.weight"], up[k + "upscale_conv.bias"]), sd.pop(k + "conv.weight")
            conv = blk.upsamplers[0].conv
            conv.weight = None
            if self.clip:
                t = 1 + TEMPORAL_UP[i]
                self.fast.clip_upconvs[conv] = tuple(
                    Deconv(w.half(), (2, 1, 1), (t, 2, 2)) for w in upsample_weights(*project, after)[:t]
                )
                after = after.sum(2)
            self.fast.upconvs[conv] = Deconv(upsample_weight(*project, after).half(), (1, 1), (2, 2))
        for norm in (*(r.norm1 for r in self.decoder.up_blocks[-1].resnets[1:]), self.decoder.conv_norm_out):
            norm.eps *= _LAST**2
        volumes = {self.get_submodule(k.removesuffix(".weight")): sd.pop(k) for k in list(sd) if sd[k].ndim == 5}  # noqa: PLR2004
        for conv in volumes:
            conv.weight = None
        self.load_state_dict({k: v.half() for k, v in sd.items()}, assign=True)
        self.to(memory_format=torch.channels_last)
        for conv, w in volumes.items():
            conv.weight = nn.Parameter(w.half().contiguous(memory_format=torch.channels_last_3d))
        self.requires_grad_(False)

    def encode(self, x: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """`VAE.encode`: `[1, 3, 1, H, W]` -> `[1, h, w, 16]`."""
        return _sample(self.fast.encoder(self.encoder, x[:, :, 0].half()), eps[:, :, 0])

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """`VAE.decode`: `[1, h, w, 16]` -> `[1, 3, 1, 8h, 8w]`."""
        return self.fast.decoder(self.decoder, (z.float() / SCALE).permute(0, 3, 1, 2).half())[:, :, None]


class ClipVAE(FusedVAE):
    """`VAE` for clips of `4n + 1` frames: at full size one frame at a time, as the plain one."""

    passes = _ClipPasses
    clip = True

    def __init__(self, vae: VAE) -> None:
        super().__init__(vae)
        for blk, temporal in zip(self.encoder.down_blocks, TEMPORAL_DOWN, strict=False):
            if temporal:
                self.fast.stride[blk.downsamplers[0].conv] = 2

    def _down(self, i: int, x: torch.Tensor) -> torch.Tensor:
        blk = self.encoder.down_blocks[i]
        for r in blk.resnets:  # ty: ignore[not-iterable] - ModuleList
            x = self.fast.resnet(r, x, None)
        return x if blk.downsamplers is None else self.fast.conv(F.pad(x, (0, 1, 0, 1)), blk.downsamplers[0].conv)

    def encode(self, x: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """`VAE.encode`: `[1, 3, T, H, W]` -> `[t, h, w, 16]`."""
        fast, e, out = self.fast, self.encoder, []
        for start, end, _ in chunks(x.shape[2], 4):
            y = torch.cat([
                self._down(0, fast.conv(f.half().contiguous(memory_format=torch.channels_last), e.conv_in))
                for f in x[0, :, start:end].transpose(0, 1).split(1)
            ])  # fmt: skip
            for i in range(1, len(e.down_blocks)):
                y = self._down(i, y)
            out.append(fast.conv(group_norm(fast.vae_mid(e.mid_block, y), e.conv_norm_out, silu=True), e.conv_out))
        fast.forget()
        return _sample(torch.cat(out), eps[0].transpose(0, 1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """`VAE.decode`: `[t, h, w, 16]` -> `[1, 3, 4t - 3, 8h, 8w]`."""
        fast, d, out = self.fast, self.decoder, []
        for x in (z.float() / SCALE).permute(0, 3, 1, 2).half().split(1):
            x = fast.conv(x.contiguous(memory_format=torch.channels_last), d.conv_in)  # noqa: PLW2901
            out.extend(self._up(0, fast.vae_mid(d.mid_block, x)))
        fast.forget()
        return torch.cat(out).transpose(0, 1)[None]

    def _up(self, i: int, x: torch.Tensor) -> Iterator[torch.Tensor]:
        """Block `i` and all after it, one frame of `x` at a time."""
        fast, d = self.fast, self.decoder
        for f in x.split(1):
            if i == len(d.up_blocks):
                yield fast.conv(group_norm(f, d.conv_norm_out, silu=True, fused=True), d.conv_out)
            else:
                y, blk = f, d.up_blocks[i]
                for r in blk.resnets:  # ty: ignore[not-iterable] - ModuleList
                    y = fast.resnet(r, y, None)
                yield from self._up(i + 1, y if blk.upsamplers is None else fast.upconv(y, blk.upsamplers[0].conv))
