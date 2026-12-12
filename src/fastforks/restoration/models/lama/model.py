"""LaMa (big-lama) runners: `FFCResNetGenerator` and the call of upstream `bin/predict.py`.

As upstream (`predict.py` with `configs/prediction/default.yaml`: no refinement, `pad_out_to_modulo` 8): the RGB
image and the binary mask (nonzero = hole) are padded symmetrically at the bottom / right to a multiple of 8, the
network sees the masked image plus the mask (`DefaultInpaintingTrainingModule`, `concat_mask`), and its output is
pasted into the hole (`mask * predicted + (1 - mask) * image`), then cropped. Upstream runs float32.

fastforks folds the eval BatchNorms into the convolutions and runs them in the card's dtype (channels-last on CUDA),
pads each FFC input once (reflect, keeping channels-last) and transforms the NHWC view in the Fourier units, which
stay float32 (cuFFT's half precision needs power-of-two sizes).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.checkpoint import Inert, config_globals, load_strict
from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import base_type, is_base, override
from fastforks._core.preprocess import Crop, pad_widths
from fastforks.kernels import cudnn_hacc, fft_layout, hitnet_conv
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache

from .net import FFCResNetGenerator
from .net.ffc import FFC_BN_ACT, FourierUnit, SpectralTransform, fold_batchnorm, reflect_pad
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.restoration._runner import Context

# Lightning checkpoint: the hyper-parameters are OmegaConf containers, the callbacks Lightning's
_GLOBALS = {**config_globals(), ("pytorch_lightning.callbacks.model_checkpoint", "ModelCheckpoint"): Inert}


def _skeleton(_: Params | None = None) -> FFCResNetGenerator:
    """The generator without weights."""
    return FFCResNetGenerator()


def _network(ctx: Context) -> FFCResNetGenerator:
    """The generator with the checkpoint loaded (float32, CPU, eval; the BatchNorms not yet folded)."""
    net = FFCResNetGenerator()
    sd = ctx.state_dict(key="state_dict", strip="", extra=_GLOBALS)
    gen = {k.removeprefix("generator."): v for k, v in sd.items() if k.startswith("generator.")}
    load_strict(net, gen, f"{ctx.variant.ref} checkpoint")
    return net.eval()


def _symmetric(x: torch.Tensor, bottom: int, right: int) -> torch.Tensor:
    """As numpy `pad(mode="symmetric")` at the bottom / right (the edge row / column repeated, then mirrored)."""
    if bottom:
        x = torch.cat([x, x[..., x.shape[-2] - bottom :, :].flip(-2)], -2)
    if right:
        x = torch.cat([x, x[..., x.shape[-1] - right :].flip(-1)], -1)
    return x


class Portable(Runner):
    """Plain PyTorch, BatchNorms folded, convolutions in the card's dtype (channels-last on CUDA), FFTs in float32."""

    dtypes = ("float32", "float16")
    Params = Params
    mask = "required"

    def __init__(self, ctx: Context) -> None:
        """Build the generator, fold its BatchNorms."""
        super().__init__(ctx)
        self.net = FFCResNetGenerator()
        sd = ctx.state_dict(key="state_dict", strip="", extra=_GLOBALS)
        gen = {k.removeprefix("generator."): v for k, v in sd.items() if k.startswith("generator.")}
        load_strict(self.net, gen, f"{ctx.variant.ref} checkpoint")
        fold_batchnorm(self.net.eval())
        self.fmt = torch.channels_last if torch.device(ctx.device).type == "cuda" else torch.contiguous_format
        self.dtype = getattr(torch, ctx.dtype)
        self.net.to(ctx.device, self.dtype).to(memory_format=self.fmt)
        for m in self.net.modules():
            if isinstance(m, FourierUnit):
                m.float()

    def pad(self, x: torch.Tensor) -> tuple[torch.Tensor, Crop]:
        """Symmetric padding at the bottom / right to a multiple of 8 (upstream `pad_img_to_modulo`)."""
        h, w = x.shape[-2:]
        left, right, top, bottom = pad_widths(h, w, self.ctx.io)
        return _symmetric(x, bottom, right), Crop(top, left, h, w)

    def _inpaint(self, x: torch.Tensor) -> torch.Tensor:
        image, mask = x[:, :3], x[:, 3:]
        inp = torch.cat([image * (1 - mask), mask], 1).to(self.dtype).contiguous(memory_format=self.fmt)
        pred = self.net(inp).float()
        return mask * pred + (1 - mask) * image

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The inpainted batch (RGB + mask channels in, RGB out)."""
        return {"image": self._inpaint(image)}

    def module(self) -> torch.nn.Module:
        """The generator with the masking and the paste-back."""
        return Forward(self.net, lambda _net, image: self._inpaint(image))


def _drop_zero_biases(net: torch.nn.Module) -> None:
    """The BatchNorm fold leaves an all-zero bias on each conv after the first of a sum: drop it (an `add_` each)."""
    for m in net.modules():
        if is_base(m, torch.nn.Conv2d) and m.bias is not None and not m.bias.detach().any():
            m.bias = None


def _fused_ffc(m: FFC_BN_ACT, x: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """A ResNet block's `FFC_BN_ACT` (3x3, local + global): each output `relu(conv(local) + bias + other)`.

    `other` is the global-to-local conv (local output) or the spectral transform (global output); upstream sums the two
    convolutions, then adds the folded BatchNorm's shift and applies the ReLU in separate passes.
    """
    f = m.ffc
    x_l, x_g = x
    p_l = reflect_pad(x_l, f.padding)
    act = m.ffc_act
    out_l = m.fused_l(p_l, res=f.convg2l(reflect_pad(x_g, f.padding)), act=act)
    out_g = m.fused_g(p_l, res=f.convg2g(x_g), act=act)
    if act != hitnet_conv.ACT_RELU:  # a build without the ReLU epilogue (`HitnetConv.acts`)
        out_l, out_g = out_l.relu_(), out_g.relu_()
    return out_l, out_g


def _fourier_unit(m: FourierUnit, x: torch.Tensor) -> torch.Tensor:
    """`FourierUnit.forward`'s float32 block on NCHW planes (`fft_layout`), several times faster cuFFT transforms.

    The FFT's interleaved (c, h * w2, 2) output is the spectral 1x1 conv's input as is: a (1, 2) kernel at stride
    (1, 2) over it is that conv with the real / imaginary channel interleave folded into the weights (no copy).
    Upstream permutes to channels c * 2 + real / imag and back around the conv (1080p Orin Nano big-lama with this
    unit: 1456 -> 1021 ms).
    """
    if not x.is_contiguous(memory_format=torch.channels_last):
        return base_type(m).forward(m, x)
    b, c, h, w = x.shape
    f = torch.view_as_real(torch.fft.rfftn(fft_layout.to_planes(x), dim=(-2, -1), norm="ortho"))  # (b, c, h, w2, 2)
    w2 = f.shape[-2]
    y = torch.nn.functional.conv2d(f.view(b, c, h * w2, 2), m.fft_weight, stride=(1, 2))  # (b, 2c, h * w2, 1)
    f = fft_layout.interleave_bias_relu(y.view(b, -1, h, w2), m.fft_bias)
    out = torch.fft.irfftn(torch.view_as_complex(f), s=(h, w), dim=(-2, -1), norm="ortho")
    return fft_layout.to_channels_last(out)


def _route_fourier_units(net: torch.nn.Module) -> None:
    """Run each Fourier unit (BatchNorm folded, ReLU) through `_fourier_unit`."""
    for m in net.modules():
        if isinstance(m, FourierUnit) and isinstance(m.bn, torch.nn.Identity) and isinstance(m.relu, torch.nn.ReLU):
            conv = m.conv_layer
            o, i = conv.weight.shape[:2]
            m.fft_weight = conv.weight.detach().float().reshape(o, i // 2, 1, 2).contiguous()
            m.fft_bias = (
                conv.bias.detach().float() if conv.bias is not None else conv.weight.new_zeros(o, dtype=torch.float32)
            )
            override(m, _fourier_unit)


class Kernels(Portable):
    """float16, channels-last, fp16-accumulate convolutions (`cudnn_hacc`), a CUDA graph per input shape."""

    module = Runner.module  # fp16-accumulate convolutions are cuDNN plans, not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the generator, route its half-precision convolutions through `cudnn_hacc`, set up the graphs."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        _drop_zero_biases(self.net)
        if "hitnet_conv" in ctx.card.kernel_libs_on(ctx.device) and ctx.dtype == "float16":
            lib = hitnet_conv.load(ctx.device)
            for m in self.net.modules():
                f = getattr(m, "ffc", None)
                if (
                    isinstance(m, FFC_BN_ACT)
                    and f is not None
                    and isinstance(f.convl2l, torch.nn.Conv2d)
                    and isinstance(f.convg2l, torch.nn.Conv2d)
                    and isinstance(f.convl2g, torch.nn.Conv2d)
                    and isinstance(f.convg2g, SpectralTransform)
                    and f.convl2l.stride == (1, 1)
                ):
                    m.fused_l = hitnet_conv.FusedConv(f.convl2l, lib)
                    m.fused_g = hitnet_conv.FusedConv(f.convl2g, lib)
                    relu = lib.acts >> hitnet_conv.ACT_RELU & 1
                    m.ffc_act = hitnet_conv.ACT_RELU if relu else hitnet_conv.ACT_NONE
                    override(m, _fused_ffc)
        for m in self.net.modules():
            if is_base(m, torch.nn.Conv2d) and m.weight.dtype == torch.float16 and m.groups == 1:
                # the bias in the conv's cuDNN graph, not a separate pass (1024^2: 79.0 -> 75.3 ms, the golden passes)
                override(m, cudnn_hacc.module_conv_fused_bias)
        if "fft_layout" in ctx.card.kernel_libs_on(ctx.device) and ctx.dtype == "float16":
            fft_layout.load(ctx.device)
            _route_fourier_units(self.net)
        after = cudnn_hacc.capture_after()
        self.graphs = (
            GraphCache(self._eager, graphs=1, capture_after=after, capture_warmup=cudnn_hacc.BUILD_AFTER > 0)
            if ctx.params.cuda_graphs
            else None
        )

    def _eager(self, x: torch.Tensor) -> torch.Tensor:
        with fp16_accumulate():
            return self._inpaint(x)

    def __call__(
        self, image: torch.Tensor, *, post: Callable[[torch.Tensor], torch.Tensor] | None = None
    ) -> dict[str, torch.Tensor]:
        """The inpainted batch, optionally finalized into a new output tensor."""
        if self.graphs is not None:
            key = (image.device, image.dtype, tuple(image.shape))
            out = self.graphs.run(key, image, post=post)
            if out is not None:
                return {"image": out}
        out = self._eager(image)
        return {"image": out if post is None else post(out)}

    def run_with_post(self, image: torch.Tensor, post: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Crop and clamp the borrowed replay output before the cache unlocks."""
        return self(image, post=post)["image"]

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        if self.graphs is not None:
            self.graphs.release()


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaces
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, whole=True)}
