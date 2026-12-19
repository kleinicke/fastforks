"""Anime line art runners: weights -> network and the portable forward pass.

Inference as controlnet_aux's `LineartAnimeDetector` (ComfyUI's "Anime Lineart"): the image resized to the detect size
(`edges._runner.to_detect`), then with OpenCV's `INTER_CUBIC` (uint8) to the next multiple of 256, scaled to [-1, 1],
the U-Net's tanh map back to 0..255, `INTER_CUBIC` (float) to the detect size, clipped and inverted (upstream: `255 -
map` of the 8-bit map; here float, 1 = line), then resized to the input size (bilinear).

`portable`: upstream's modules in plain PyTorch, fp32 or fp16. `kernels` (fp16 CUDA): the same U-Net channels-last, each
instance norm one `vol_norm` pass pair with the conv bias and the following LeakyReLU / ReLU inside, each transposed
conv a 2x2 parity conv and a gather (`shared.up_deconv`; cuDNN's data-gradient kernels run at a fraction of the
tensor-core rate here: U-Net at 512 x 1024 5.18 -> 3.47 ms, RTX 5060 Ti).
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.edges._runner import Forward, Runner, to_detect, to_detect_cuda, to_input
from fastforks.kernels import cv_resample, sr_ops, vol_norm
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.cv2_resize import cv2_resize
from fastforks.shared.up_deconv import parity_weight

from .net import UnetGenerator
from .params import PAD, Params

if TYPE_CHECKING:
    from fastforks.edges._runner import Context


def _unet() -> UnetGenerator:
    """The (untrained) U-Net."""
    norm = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    return UnetGenerator(3, 1, 8, 64, norm_layer=norm, use_dropout=False)


class Portable(Runner):
    """Upstream's U-Net in plain PyTorch, float32 or float16."""

    # images per network call: launch bound (RTX 5060 Ti, Windows, fp16, 8 images, ms per image: 512 px 4.4 -> 2.6,
    # 1024 px 4.7 -> 3.3); the network runs at the detect size, so memory per image does not grow with the input
    batch = 16

    _detect = staticmethod(to_detect)
    _resize = staticmethod(cv2_resize)
    Params = Params
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = _unet()
        net.load_state_dict(ctx.state_dict())  # `module.` (DataParallel) is stripped
        self.net = net.eval().to(ctx.device, self.dtype)  # NCHW: channels-last is 25-40 % slower (instance norm)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Line map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        x = self._detect(image, self.ctx.params.short_side)
        h, w = x.shape[-2:]
        hn, wn = PAD * math.ceil(h / PAD), PAD * math.ceil(w / PAD)
        if (hn, wn) != (h, w):
            x = self._resize(x, hn, wn, "cubic")
        y = self._lines(x)
        if (hn, wn) != (h, w):
            y = self._resize(y, h, w, "cubic", levels=False)
        return {"edges": to_input(1 - y[:, 0].clamp(0, 255) / 255, image)}

    def _lines(self, x: torch.Tensor) -> torch.Tensor:
        """The network's line levels `[B, 1, H, W]` (0..255) of the padded `x` `[B, 3, H, W]` in 0..255."""
        return self.net((x / 127.5 - 1).to(self.dtype))[:, :1].float() * 127.5 + 127.5

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> edges `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["edges"])


# kernels replays a CUDA graph up to this many images x H x W at the network size: launch bound (RTX 5060 Ti,
# Windows, fp16: one 512 px image 5.0 -> 3.8 ms, 1024 x 768 6.3 -> 6.0);
# batches beyond it gain nothing (the batch amortizes the launches)
GRAPH_PIXELS = 4 * 512 * 512  # fixed: a speed threshold, not the architecture


_CL = torch.channels_last
_SLOPE = 0.2  # fixed: upstream's LeakyReLU(0.2) before each down conv


class _Unet:
    """The U-Net in fp16 channels-last: fused instance norms, transposed convs as parity convs.

    Upstream applies its LeakyReLU in place to each block input, which the skip `cat` then holds, and the parent's
    ReLU to the whole `cat`: a level gets its input already LeakyReLU'd (in the norm pass that made it) and returns
    `relu(cat)`, the next transposed conv's input.
    """

    def __init__(self, net: UnetGenerator) -> None:
        """Rearrange `net`'s weights in place (channels-last convs, parity deconvs): `net` no longer runs upstream."""
        self.down: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.up: list[tuple[torch.Tensor, torch.Tensor]] = []
        block: nn.Module | None = net.model
        while block is not None:
            mods = list(block.model)
            conv = next(m for m in mods if isinstance(m, nn.Conv2d))
            deconv = next(m for m in mods if isinstance(m, nn.ConvTranspose2d))
            conv.weight.data = conv.weight.data.contiguous(memory_format=_CL)  # in place: no second copy
            deconv.weight.data = parity_weight(deconv.weight.data)
            self.down.append((conv.weight.data, cast("torch.Tensor", conv.bias).data))  # both convs have a bias
            self.up.append((deconv.weight.data, cast("torch.Tensor", deconv.bias).data))
            block = next((m for m in mods if isinstance(m, type(net.model))), None)
        ref = self.up[0][1]
        self.out_bias = ref.repeat(4)  # the 1-channel output conv's bias for its 4 parity channels
        sizes = {w.shape[0] for w, _ in self.down} | {w.shape[0] // 4 for w, _ in self.up}
        self.units = {c: (ref.new_ones(c), ref.new_zeros(c)) for c in sizes}

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The tanh map `[B, 1, H, W]` (float32) of the channels-last fp16 `x` in [-1, 1]."""
        d = F.leaky_relu_(F.conv2d(x, *self.down[0], 2, 1), _SLOPE)
        z = F.conv2d(self._level(1, d), self.up[0][0], self.out_bias, 1, 1).tanh_()  # [B, 4, H / 2 + 1, W / 2 + 1]
        n, _, h1, w1 = z.shape
        h, w = h1 - 1, w1 - 1
        out = torch.empty((n, 1, 2 * h, 2 * w), device=x.device)
        sn, _, sh, sw = z.stride()  # parity channel (a, b) at (i + a, j + b) is the output at (2i + a, 2j + b)
        out.view(n, h, 2, w, 2).copy_(z.as_strided((n, h, 2, w, 2), (sn, sh, sh + 2, sw, sw + 1), z.storage_offset()))
        return out

    def _norm(self, x: torch.Tensor, bias: torch.Tensor, slope: float) -> torch.Tensor:
        """Instance norm of the bias-free conv output `x` (bias added first), then LeakyReLU `slope`, in place."""
        return vol_norm.norm_act_(x.unsqueeze(2), *self.units[x.shape[1]], 1e-5, slope, conv_bias=bias).squeeze(2)

    def _level(self, i: int, xl: torch.Tensor) -> torch.Tensor:
        """`relu(cat(x, block(x)))` of level `i` for its LeakyReLU'd input `xl`."""
        w, b = self.down[i]
        if i + 1 == len(self.down):  # innermost: conv, ReLU, deconv, norm
            d = F.conv2d(xl, w, b, 2, 1).relu_()
        else:
            d = self._level(i + 1, self._norm(F.conv2d(xl, w, None, 2, 1), b, _SLOPE))
        w, b = self.up[i]
        u = self._norm(sr_ops.deconv_gather(F.conv2d(d, w, None, 1, 1)), b, 0.0)
        c = xl.shape[1]
        out = torch.empty(
            (xl.shape[0], c + u.shape[1], *xl.shape[2:]), device=xl.device, dtype=xl.dtype, memory_format=_CL
        )
        torch.clamp(xl, min=0, out=out[:, :c])
        out[:, c:].copy_(u)
        return out


class Kernels(Portable):
    """OpenCV-compatible resizes on CUDA; fp16 CUDA: the channels-last U-Net (`_Unet`)."""

    module = Runner.module
    _resize = staticmethod(cv_resample.resize)

    _detect = staticmethod(to_detect_cuda)

    def __init__(self, ctx: Context) -> None:
        """The network, replayed from CUDA graphs for small repeated shapes."""
        super().__init__(ctx)
        forward = super()._lines
        if self.dtype == torch.float16 and self.net.model.model[0].weight.is_cuda:
            self.unet = _Unet(self.net)
            forward = self._unet_lines
        self.graphs = SmallShapeGraphs(forward, pixels=GRAPH_PIXELS, enabled=ctx.params.cuda_graphs)

    def _unet_lines(self, x: torch.Tensor) -> torch.Tensor:
        """`Portable._lines` with `_Unet`."""
        return self.unet((x / 127.5 - 1).to(torch.float16, memory_format=_CL)) * 127.5 + 127.5

    def release_graphs(self) -> None:
        """Release the CUDA graphs and their pool."""
        self.graphs.release()

    def _lines(self, x: torch.Tensor) -> torch.Tensor:
        """`Portable._lines`, from a CUDA graph for a small repeated shape."""
        return self.graphs(x)


class _OneImage(Portable):
    """Portable for the exported-graph MLX port: one image per call, as before batching."""

    batch = 1


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaces
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_OneImage)}
