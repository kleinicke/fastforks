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

from typing import TYPE_CHECKING, Any, cast

import torch

from fastforks._core.checkpoint import Inert, config_globals, load_strict
from fastforks._core.patch import base_type, is_base, override
from fastforks._core.preprocess import Crop, pad_widths
from fastforks._optimize.conv_ops import RELU, FusedConv, lin
from fastforks.kernels import cudnn_hacc, fft_layout
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import plan_graphs

from .net import FFCResNetGenerator
from .net.ffc import FFC, FFC_BN_ACT, FourierUnit, ReflectionPad, SpectralTransform, fold_batchnorm, reflect_pad
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.restoration._runner import Context

    # Attributes installed by the CUDA routing passes on individual modules.
    class _FusedFFC(FFC_BN_ACT):
        fused_l: FusedConv
        fused_g: FusedConv
        pad: Callable[[torch.Tensor, int], torch.Tensor]

    class _Spectral(SpectralTransform):
        conv1_w: torch.Tensor
        fu: _Fourier

    class _Fourier(FourierUnit):
        fft_weight: torch.Tensor
        fft_bias: torch.Tensor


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


def _fused_ffc(m: _FusedFFC, x: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """A ResNet block's `FFC_BN_ACT` (3x3, local + global): each output `relu(conv(local) + bias + other)`.

    `other` is the global-to-local conv (local output) or the spectral transform (global output); upstream sums the two
    convolutions, then adds the folded BatchNorm's shift and applies the ReLU in separate passes.
    """
    f = m.ffc
    x_l, x_g = x
    p_l = m.pad(x_l, f.padding)
    out_l = m.fused_l(p_l, res=f.convg2l(m.pad(x_g, f.padding)), act=RELU)
    return out_l, m.fused_g(p_l, res=f.convg2g(x_g), act=RELU)


def _fast_pad(x: torch.Tensor, p: int) -> torch.Tensor:
    """`reflect_pad` in one pass (`fft_layout.reflect_pad`) where it applies: fp16 channels-last, channels % 8 == 0."""
    if (
        0 < p < min(x.shape[-2:])
        and x.dtype == torch.float16
        and x.shape[1] % 8 == 0
        and x.is_contiguous(memory_format=torch.channels_last)
    ):
        return fft_layout.reflect_pad(x, p)
    return reflect_pad(x, p)  # the 4-channel network input, 0-padding convs


def _ffc(
    f: FFC, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor | int]
) -> tuple[torch.Tensor | int, torch.Tensor | int]:
    """`FFC.forward` with `_fast_pad` (the downsampling convs; the ResNet blocks run `_fused_ffc`)."""
    x_l, x_g = x if isinstance(x, tuple) else (x, 0)
    out_xl, out_xg = 0, 0
    p_l = _fast_pad(x_l, f.padding)
    p_g = _fast_pad(x_g, f.padding) if torch.is_tensor(x_g) and isinstance(f.convg2l, torch.nn.Conv2d) else x_g
    if f.ratio_gout != 1:
        out_xl = f.convl2l(p_l) + f.convg2l(p_g)
    if f.ratio_gout != 0:
        out_xg = f.convl2g(p_l) + f.convg2g(x_g)
    return out_xl, out_xg


def _bias_relu(y: torch.Tensor, bias: torch.Tensor | None, act: torch.nn.Module) -> torch.Tensor:
    """`act(y + bias)`: one vectorised pass (`fft_layout.bias_relu_`) for a ReLU on fp16 channels-last maps."""
    if (
        bias is not None
        and isinstance(act, torch.nn.ReLU)
        and y.dtype == torch.float16
        and y.shape[1] % 8 == 0
        and y.is_contiguous(memory_format=torch.channels_last)
    ):
        return fft_layout.bias_relu_(y, bias)
    if bias is not None:
        y = y.add_(bias.view(1, -1, 1, 1))
    return act(y)


def _ffc_bn_act(m: FFC_BN_ACT, x: torch.Tensor | tuple[torch.Tensor, int]) -> tuple[torch.Tensor | int, ...]:
    """The first conv and the downsamplings (no global input; BatchNorm folded): conv, then bias + ReLU in one pass.

    Upstream adds the (absent) global branch's 0, the folded bias, and applies the ReLU in three passes, the bias add
    unvectorised on channels-last maps (the 64-channel full-resolution first conv: 24.5 -> 5.5 ms on the Orin Nano).
    """
    f = m.ffc
    x_l = x[0] if isinstance(x, tuple) else x
    p = _fast_pad(x_l, f.padding)
    out = []
    for conv, act in ((f.convl2l, m.act_l), (f.convl2g, m.act_g)):
        if not isinstance(conv, torch.nn.Conv2d):
            out.append(0)  # no output channels on this side: upstream's 0
            continue
        y = cudnn_hacc.conv_half_acc(p, conv.weight, None, conv.padding, conv.stride, conv.dilation)
        out.append(_bias_relu(y, conv.bias, act))
    return tuple(out)


def _spectral_transform(m: _Spectral, x: torch.Tensor) -> torch.Tensor:
    """`conv2(x + fu(x))` with the add in the Fourier unit's last layout pass (`fft_layout.to_channels_last`).

    conv1 (1x1, BatchNorm folded, ReLU) is one GEMM with its bias and ReLU.
    """
    if hasattr(m, "conv1_w") and x.is_contiguous(memory_format=torch.channels_last):
        bias = cast("torch.Tensor", m.conv1[0].bias)
        x = lin(x.permute(0, 2, 3, 1), m.conv1_w, bias, act=RELU).permute(0, 3, 1, 2)
    else:
        x = m.conv1(x)
    return m.conv2(_fourier_unit(m.fu, x, res=x))


# the spectrum enters the fp16 GEMM divided by this (exact): 1080p spectra peak near 5.5e3 (noise input), fp16 at 6.5e4
_SPECTRUM_SCALE = 16.0  # fixed: exact power-of-two scaling for the fp16 spectrum GEMM


def _fourier_unit(m: _Fourier, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
    """`FourierUnit.forward` on NCHW planes (`fft_layout`): cuFFT several times faster than on channels-last maps.

    The spectral 1x1 conv runs as an fp16 GEMM over (pixel, 2c) rows instead of a TF32 conv
    (same 10-bit mantissa; spectra scaled by 1 / `_SPECTRUM_SCALE` against overflow); `res` (SpectralTransform's
    `x + fu(x)`) is added in the last layout pass, and the FFTs' "ortho" scaling is folded into the layout passes.
    1080p Orin Nano big-lama: 1456 -> 735 ms with `_route_fft_layout` and `_route_epilogues`.
    """
    if not x.is_contiguous(memory_format=torch.channels_last):
        y = base_type(m).forward(m, x)
        return y if res is None else res + y
    h, w = x.shape[2:]
    norm = (h * w) ** -0.5  # "ortho" on both FFTs, folded into the layout passes (no extra scaling kernels)
    f = torch.fft.rfftn(fft_layout.to_planes(x), dim=(-2, -1), norm="backward")  # (b, c, h, w2) complex64, unscaled
    rows = fft_layout.spectrum_to_rows(f, norm / _SPECTRUM_SCALE)  # (b, h, w2, 2c) fp16
    f = fft_layout.rows_to_spectrum(lin(rows, m.fft_weight), m.fft_bias, _SPECTRUM_SCALE, norm)
    out = torch.fft.irfftn(f, s=(h, w), dim=(-2, -1), norm="forward")  # unscaled
    return fft_layout.to_channels_last(out, res)


def _reflection_pad(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `ReflectionPad`
    return _fast_pad(x, m.p)


def _route_fft_layout(net: torch.nn.Module) -> None:
    """Fourier units (BatchNorm folded, ReLU) through `_fourier_unit`, the reflect pads through `_fast_pad`."""
    for m in net.modules():
        if isinstance(m, FFC_BN_ACT) and hasattr(m, "fused_l"):
            cast("_FusedFFC", m).pad = _fast_pad
        elif isinstance(m, FFC):
            override(m, _ffc)
        elif isinstance(m, ReflectionPad):
            override(m, _reflection_pad)
        if isinstance(m, FourierUnit) and isinstance(m.bn, torch.nn.Identity) and isinstance(m.relu, torch.nn.ReLU):
            conv = m.conv_layer
            o, i = conv.weight.shape[:2]
            m = cast("_Fourier", m)
            m.fft_weight = conv.weight.detach().reshape(o, i).half()
            m.fft_bias = (
                conv.bias.detach().float() if conv.bias is not None else conv.weight.new_zeros(o, dtype=torch.float32)
            )
            override(m, _fourier_unit)
    for m in net.modules():
        if isinstance(m, SpectralTransform) and hasattr(m.fu, "fft_weight"):
            override(m, _spectral_transform)


def _route_epilogues(net: FFCResNetGenerator) -> None:
    """Bias + ReLU of the plain convs in one pass (`_ffc_bn_act`), spectral conv1s with a ReLU epilogue."""
    for m in net.modules():
        if (
            isinstance(m, FFC_BN_ACT)
            and not hasattr(m, "fused_l")
            and m.ffc.global_in_num == 0
            and isinstance(m.bn_l, torch.nn.Identity)
            and isinstance(m.bn_g, torch.nn.Identity)
        ):
            override(m, _ffc_bn_act)
        elif (
            isinstance(m, SpectralTransform)
            and isinstance(m.conv1[1], torch.nn.Identity)
            and isinstance(m.conv1[2], torch.nn.ReLU)
            and m.conv1[0].bias is not None
            and m.conv1[0].weight.dtype == torch.float16
        ):
            w = cast("torch.Tensor", m.conv1[0].weight)
            cast("_Spectral", m).conv1_w = w.detach().reshape(w.shape[0], -1).contiguous()


class Kernels(Portable):
    """float16, channels-last, fused convolutions (`cudnn_hacc`), a CUDA graph per input shape."""

    module = Runner.module  # our kernels are not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the generator, route its half-precision convolutions through `cudnn_hacc`, set up the graphs."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        _drop_zero_biases(self.net)
        if ctx.dtype == "float16":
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
                    m = cast("_FusedFFC", m)
                    m.fused_l = FusedConv(f.convl2l)
                    m.fused_g = FusedConv(f.convl2g)
                    m.pad = reflect_pad
                    override(m, _fused_ffc)
        cudnn_hacc.route_convs(self.net.modules())
        if "fft_layout" in ctx.card.kernel_libs_on(ctx.device) and ctx.dtype == "float16":
            fft_layout.load(ctx.device)
            _route_fft_layout(self.net)
            _route_epilogues(self.net)
        self.graphs = plan_graphs(self._eager, cudnn_hacc.capture_after(), enabled=ctx.params.cuda_graphs)

    def _eager(self, x: torch.Tensor) -> torch.Tensor:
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
