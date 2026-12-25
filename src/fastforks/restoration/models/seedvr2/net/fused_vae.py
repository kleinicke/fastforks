"""The SeedVR2 VAE on one frame (kernels): 2-D float16 convolutions in the fused passes of `shared.sd2`'s VAE.

With one frame every 3-D window reads copies of it, so a convolution is the 2-D one with the kernel summed over time.
What remains is the Stable Diffusion VAE without its 1x1 latent convolutions, and with another upsampler.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._optimize.conv_ops import Deconv
from fastforks.shared.sd2 import old_attention_names
from fastforks.shared.sd2.net.fast import FastVAE
from fastforks.shared.sd2.net.vae import Decoder, Encoder

from ..params import CHANNELS, LATENT, SCALE
from .dit import BF

if TYPE_CHECKING:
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


class _Passes(FastVAE):
    def upconv(self, x: torch.Tensor, c: nn.Conv2d, *, exact: bool = False) -> torch.Tensor:  # noqa: ARG002 - as the base
        n, k, h, w = x.shape
        y = torch.empty((n, k + _ONES, h, w), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
        y[:, :k] = x
        y[:, k:] = 1
        return self.upconvs[c](y, c.bias)


class FusedVAE(nn.Module):
    """`VAE` for clips of one frame, from its weights."""

    def __init__(self, vae: VAE) -> None:
        super().__init__()
        sd = {
            old_attention_names(k): v.float().sum(2) if v.ndim == 5 else v.float()  # noqa: PLR2004 - 3-D kernels
            for k, v in vae.state_dict().items()
        }
        up = {k: sd.pop(k) for k in list(sd) if "upscale_conv" in k}
        last = "decoder.up_blocks.3.resnets."
        for k, v in sd.items():
            if k.startswith(last) and ("conv2" in k or "shortcut" in k):
                sd[k] = v * _LAST  # not in place: a float32 weight is still the one of `vae`
        with torch.device("meta"):
            self.encoder, self.decoder = Encoder(CHANNELS, LATENT), Decoder(CHANNELS, LATENT)
        self.fast = _Passes()
        for i, blk in enumerate(self.decoder.up_blocks[:-1]):
            k = f"decoder.up_blocks.{i}.upsamplers.0."
            w = upsample_weight(up[k + "upscale_conv.weight"], up[k + "upscale_conv.bias"], sd.pop(k + "conv.weight"))
            conv = blk.upsamplers[0].conv
            conv.weight = None
            self.fast.upconvs[conv] = Deconv(w.half(), (1, 1), (2, 2))
        for norm in (*(r.norm1 for r in self.decoder.up_blocks[-1].resnets[1:]), self.decoder.conv_norm_out):
            norm.eps *= _LAST**2
        self.load_state_dict({k: v.half() for k, v in sd.items()}, assign=True)
        self.to(memory_format=torch.channels_last).requires_grad_(False)

    def encode(self, x: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """`VAE.encode`: `[1, 3, 1, H, W]` -> `[1, h, w, 16]`."""
        mean, logvar = self.fast.encoder(self.encoder, x[:, :, 0].half()).float().chunk(2, 1)
        z = mean + torch.exp(0.5 * logvar.clamp(-30.0, 20.0)) * eps[:, :, 0]
        return (z * SCALE).permute(0, 2, 3, 1).to(BF)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """`VAE.decode`: `[1, h, w, 16]` -> `[1, 3, 1, 8h, 8w]`."""
        return self.fast.decoder(self.decoder, (z.float() / SCALE).permute(0, 3, 1, 2).half())[:, :, None]
