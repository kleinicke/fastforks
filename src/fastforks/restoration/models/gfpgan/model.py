"""GFPGAN runners: TencentARC/GFPGAN's `GFPGANv1Clean` and `GFPGANer.enhance`'s call on one aligned face.

Upstream normalises the aligned 512 x 512 face crop to [-1, 1], runs `net(x, return_rgb=False)[0]` and maps the
output from [-1, 1] back (`tensor2img(min_max=(-1, 1))`); face detection, alignment and pasting back are not part of
the network and not part of this family: the input is the aligned crop.

Changes: the StyleGAN2 noise is the checkpoint's stored noise (`randomize_noise=False`; upstream draws new noise on
every call, so its output varies from call to call: noise weights <= 0.06, see the results file); the intermediate
RGB outputs (`return_rgb`) are not computed and the SFT conditions are not cloned; the SFT of the second channel half
runs in place; the modulated convolutions take the noise-free bias as the convolution bias and fold StyleConv's
sqrt(2) into the modulated weight (modulation and demodulation in float32); the unet's upsampling ResBlocks apply
their bias-free 1x1 skip convolution before the bilinear upsampling (both linear: the same result at a quarter of
the cost). CUDA: channels-last.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import WeightsError
from fastforks._core.layout import conv_layout
from fastforks._core.mlx_cast import to_float32, to_run_dtype
from fastforks.kernels import cudnn_hacc, dpt_fused, seg_up, style_weights
from fastforks.restoration._runner import Crop, Forward, Runner, aligned_face
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import plan_graphs

from .net import GFPGANv1Clean
from .net.stylegan2_clean_arch import ModulatedConv2d
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fastforks.restoration._runner import Context

    from .net.gfpganv1_clean_arch import ResBlock

    Conv = Callable[..., torch.Tensor]


def _bilinear(x: torch.Tensor, scale: float) -> torch.Tensor:
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)


def _nhwc_bilinear(k: dpt_fused.DptFused) -> Callable[[torch.Tensor, float], torch.Tensor]:
    """`_bilinear` of fp16 channels-last maps with 8 | C as `dpt_fused`'s NHWC kernel (PyTorch's arithmetic).

    Orin: PyTorch's channels-last bilinear kernel ran 41 ms of a 124 ms face (13.6 ms for one 128 x 256^2 -> 512^2).
    The 3-channel RGB skip stays on PyTorch.
    """

    def up(x: torch.Tensor, scale: float) -> torch.Tensor:
        h, w = x.shape[-2:]
        nhwc = x.permute(0, 2, 3, 1)
        if x.shape[1] % 8 or x.dtype != torch.float16 or not nhwc.is_contiguous():
            return _bilinear(x, scale)
        return k.bilinear(nhwc, (int(h * scale), int(w * scale)), align_corners=False).permute(0, 3, 1, 2)

    return up


def _torch_conv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, padding: int, groups: int) -> torch.Tensor:
    return F.conv2d(x, w, b, padding=padding, groups=groups)


def _hacc(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, padding: int, groups: int) -> torch.Tensor:
    if groups != 1:  # Kernels runs one face at a time
        msg = "cudnn_hacc convolutions have groups 1"
        raise ValueError(msg)
    w = w.contiguous(memory_format=torch.channels_last)
    return cudnn_hacc.conv_half_acc(x, w, b, (padding, padding), (1, 1))


def _weights(m: ModulatedConv2d, style: torch.Tensor, gain: float) -> torch.Tensor:
    b, c = style.shape
    s = to_float32(style).view(b, 1, c, 1, 1)  # float32 on MLX too: the squared sums overflow float16
    w = to_float32(m.weight) * s
    if m.demodulate:
        w = w * torch.rsqrt(w.pow(2).sum([2, 3, 4]) + m.eps).view(b, -1, 1, 1, 1)
    return to_run_dtype(w * gain, style.dtype).view(b * m.out_channels, c, m.kernel_size, m.kernel_size)


def _cuda_weights(m: ModulatedConv2d, style: torch.Tensor, gain: float) -> torch.Tensor:
    return style_weights.pack(m.weight[0], style, gain, m.eps, demodulate=m.demodulate)


def _modconv(  # noqa: PLR0913, PLR0917 - style, convolution and the selected weight preparation
    m: ModulatedConv2d,
    x: torch.Tensor,
    style: torch.Tensor,
    gain: float,
    bias: torch.Tensor | None,
    conv: Conv,
    pack: Callable[[ModulatedConv2d, torch.Tensor, float], torch.Tensor],
    interp: Callable[[torch.Tensor, float], torch.Tensor] = _bilinear,
) -> torch.Tensor:
    """Modulated convolution for a group per face (the CUDA weight kernel takes one face)."""
    b, c = x.shape[:2]
    w = pack(m, m.modulation(style), gain)
    if m.sample_mode == "upsample":
        x = interp(x, 2)
    if b == 1:  # no reshape: it would give the batch a stride of C, which sends the upsampling to its NCHW kernel
        return conv(x, w, None if bias is None else bias.to(x.dtype), m.padding, 1)
    h, wd = x.shape[-2:]
    bias = None if bias is None else bias.to(x.dtype).repeat(b)
    out = conv(x.reshape(1, b * c, h, wd), w, bias, m.padding, b)
    return out.reshape(b, m.out_channels, *out.shape[-2:])


def _resblock(
    m: ResBlock,
    x: torch.Tensor,
    leaky: Callable[[torch.nn.Conv2d, torch.Tensor], torch.Tensor],
    up_add: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    interp: Callable[[torch.Tensor, float], torch.Tensor] = _bilinear,
) -> torch.Tensor:
    """`ResBlock.forward`; upsampling: the 1x1 skip before the bilinear upsampling (both linear, no bias).

    `leaky(conv, x)`: a convolution with its LeakyReLU(0.2); `up_add(z, out)`: `out + upsample(z)` of the upsampling
    blocks in one pass (kernels).
    """
    out = leaky(m.conv1, x)
    out = leaky(m.conv2, interp(out, m.scale_factor))
    if up_add is not None:  # kernels
        if m.scale_factor > 1:
            return up_add(m.skip(x), out)
        return cudnn_hacc.module_conv(m.skip, interp(x, m.scale_factor), res=out)
    return out + (interp(m.skip(x), m.scale_factor) if m.scale_factor > 1 else m.skip(interp(x, m.scale_factor)))


def _leaky(m: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return F.leaky_relu_(m(x), 0.2)


def _leaky_hacc(m: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return cudnn_hacc.module_conv(m, x, act=cudnn_hacc.conv_ops().LEAKY)


def _seg_up_add(z: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """`out += upsample(z)` (bilinear 2x, fp16 channels-last) in one `seg_up` pass."""
    o = out.permute(0, 2, 3, 1)
    seg_up.up_add(z.permute(0, 2, 3, 1), o, o, (o.shape[1], o.shape[2]), relu=False)
    return out


def _finish(out: torch.Tensor, noise: torch.Tensor, sft: tuple[Any, Any, torch.Tensor] | None = None) -> torch.Tensor:
    """A StyleConv behind its convolution, in place, then the SFT `(scale, shift, feature)` of the second half."""
    out = F.leaky_relu_(out.add_(noise), 0.2)
    if sft is not None:
        scale, shift, feat = sft
        out[:, out.shape[1] // 2 :].mul_(scale(feat)).add_(shift(feat))
    return out


def _finish_kernels(
    out: torch.Tensor, noise: torch.Tensor, sft: tuple[Any, Any, torch.Tensor] | None = None
) -> torch.Tensor:
    if sft is None:
        return style_weights.noise_act(out, noise)
    scale, shift, feat = sft
    return style_weights.noise_act(out, noise, scale(feat), shift(feat))


def _forward(  # noqa: PLR0913, PLR0917 - the network, its input and the selected ops
    m: GFPGANv1Clean,
    x: torch.Tensor,
    noise: list[torch.Tensor],
    conv: Conv,
    pack: Callable[[ModulatedConv2d, torch.Tensor, float], torch.Tensor] = _weights,
    up_add: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    interp: Callable[[torch.Tensor, float], torch.Tensor] = _bilinear,
    leaky: Callable[[torch.nn.Conv2d, torch.Tensor], torch.Tensor] = _leaky,
    finish: Callable[..., torch.Tensor] = _finish,
) -> torch.Tensor:
    """`GFPGANv1Clean.forward(x, return_rgb=False, randomize_noise=False)[0]` (v1.3 / v1.4 configs).

    v1.3 / v1.4: input_is_latent, different_w, sft_half; `noise` = the decoder's noise buffers times each StyleConv's
    noise weight.
    """
    feat = leaky(m.conv_body_first, x)
    skips = []
    for block in m.conv_body_down:
        feat = _resblock(block, feat, leaky, up_add, interp)  # ty: ignore[invalid-argument-type]
        skips.append(feat)
    feat = leaky(m.final_conv, feat)
    latent = m.final_linear(feat.flatten(1)).view(feat.shape[0], -1, m.num_style_feat)
    d = m.stylegan_decoder
    sqrt2 = 2**0.5

    def style_conv(sc: Any, out: torch.Tensor, style: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
        return _modconv(sc.modulated_conv, out, style, sqrt2, sc.bias.view(-1), conv, pack, interp)

    def to_rgb(tr: Any, out: torch.Tensor, style: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:  # noqa: ANN401
        out = _modconv(tr.modulated_conv, out, style, 1.0, tr.bias.view(-1), conv, pack, interp)
        if skip is None:
            return out
        return out.add_(interp(skip, 2))

    out = d.constant_input.weight.repeat(latent.shape[0], 1, 1, 1)
    out = finish(style_conv(d.style_conv1, out, latent[:, 0]), noise[0])
    skip = to_rgb(d.to_rgb1, out, latent[:, 1], None)
    convs = d.style_convs
    for j, (rgb, block) in enumerate(zip(d.to_rgbs, m.conv_body_up, strict=True)):
        i = 2 * j + 1
        out = style_conv(convs[2 * j], out, latent[:, i])
        # Each resolution's SFT depends only on its current U-Net feature. Consume each map as it is produced.
        feat = _resblock(block, feat + skips.pop(), leaky, up_add, interp)  # ty: ignore[invalid-argument-type]
        out = finish(out, noise[i], (m.condition_scale[j], m.condition_shift[j], feat))
        out = finish(style_conv(convs[2 * j + 1], out, latent[:, i + 1]), noise[i + 1])
        skip = to_rgb(rgb, out, latent[:, i + 2], skip)
    return skip


def _noise(net: GFPGANv1Clean) -> list[torch.Tensor]:
    d = net.stylegan_decoder
    layers = [d.style_conv1, *d.style_convs]
    return [sc.weight * getattr(d.noises, f"noise{i}") for i, sc in enumerate(layers)]


class Portable(Runner):
    """Plain PyTorch in the card's dtype, channels-last on CUDA."""

    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network (`GFPGANer`'s clean arguments) and load `params_ema`."""
        super().__init__(ctx)
        p = ctx.params
        self.net = _build(p.size)
        load_strict(self.net, ctx.state_dict(key=p.key), f"{ctx.variant.ref} checkpoint")
        self.fmt = conv_layout(ctx.device)
        self.net.eval().to(ctx.device, getattr(torch, ctx.dtype))
        for m in self.net.modules():  # not `net.to(memory_format=)`: the modulated weights are 5-D
            if isinstance(m, torch.nn.Conv2d):
                m.to(memory_format=self.fmt)
        with torch.no_grad():
            self.noise = _noise(self.net)

    def pad(self, x: torch.Tensor) -> tuple[torch.Tensor, Crop]:
        """No padding: the network takes exactly the aligned `size` x `size` face crop."""
        return aligned_face(x, self.ctx.params.size, "GFPGAN")

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        x = (image.to(getattr(torch, self.ctx.dtype)) * 2 - 1).contiguous(memory_format=self.fmt)
        return (_forward(self.net, x, self.noise, _torch_conv).float() + 1) / 2

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The restored face in [0, 1] (the network works in [-1, 1])."""
        return {"image": self._run(image)}

    def module(self) -> torch.nn.Module:
        """The network in the card's dtype, [0, 1] in and out."""
        dtype, fmt, noise = getattr(torch, self.ctx.dtype), self.fmt, self.noise
        return Forward(
            self.net,
            lambda net, image: (
                (_forward(net, (image.to(dtype) * 2 - 1).contiguous(memory_format=fmt), noise, _torch_conv).float() + 1)
                / 2
            ),
        )


class Kernels(Portable):
    """float16, channels-last, fused convolutions (`cudnn_hacc`, modulated ones included); one face a call.

    The faces replay from a CUDA graph per input shape (about 350 launches a face, host-bound on Windows).
    """

    module = Runner.module  # our kernels are not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        self.interp = _nhwc_bilinear(dpt_fused.load(ctx.device))
        for m in self.net.modules():
            if isinstance(m, ModulatedConv2d):
                weight = m.weight[0].detach().contiguous(memory_format=torch.channels_last)
                m.weight = torch.nn.Parameter(weight.unsqueeze(0), requires_grad=False)
        cudnn_hacc.route_convs(self.net.modules())
        self.graphs = plan_graphs(self._eager, cudnn_hacc.capture_after(), enabled=ctx.params.cuda_graphs)

    def _eager(self, image: torch.Tensor) -> torch.Tensor:
        x = (image.to(torch.float16) * 2 - 1).contiguous(memory_format=self.fmt)
        ops = (_hacc, _cuda_weights, _seg_up_add)
        out = [
            _forward(self.net, x[i : i + 1], self.noise, *ops, self.interp, _leaky_hacc, _finish_kernels)
            for i in range(x.shape[0])
        ]
        faces = out[0] if len(out) == 1 else torch.cat(out)
        return (faces.float() + 1) / 2

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The restored faces in [0, 1]."""
        out = None if self.graphs is None else self.graphs.run((image.device, image.dtype, tuple(image.shape)), image)
        return {"image": self._eager(image) if out is None else out}


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, whole=True)}


def _skeleton(p: Params) -> GFPGANv1Clean:
    """The network of `p` without weights."""
    return _build(p.size)


def _network(ctx: Context) -> GFPGANv1Clean:
    """The network with `params_ema` loaded (float32, CPU, eval)."""
    net = _build(ctx.params.size)
    load_strict(net, ctx.state_dict(key=ctx.params.key), f"{ctx.variant.ref} checkpoint")
    return net.eval()


def _build(size: int) -> GFPGANv1Clean:
    return GFPGANv1Clean(out_size=size, num_style_feat=512, channel_multiplier=2, decoder_load_path=None,
                         fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True, narrow=1,
                         sft_half=True)  # fmt: skip


_SHAPES = {  # the clean 512 network of v1.3 / v1.4 (GFPGANer, arch "clean"): key -> leading dims
    "conv_body_down.6.conv2.weight": (256, 256),  # out_size 512: 7 downsampling blocks
    "final_linear.weight": (16 * 512, 256 * 16),  # different_w: one style per latent
    "condition_scale.0.2.weight": (256, 256),  # sft_half
    "stylegan_decoder.style_convs.8.modulated_conv.weight": (1, 256),  # channel_multiplier 2 (128 x 128)
}


def from_checkpoint(sd: Mapping[str, torch.Tensor]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """`load(path)`: a clean GFPGAN (v1.3 / v1.4 layout) as a variant, params, keys."""
    if "stylegan_decoder.style_convs.0.modulated_conv.weight" not in sd or "conv_body_first.weight" not in sd:
        return None
    bad = [k for k, dims in _SHAPES.items() if k not in sd or tuple(sd[k].shape[: len(dims)]) != dims]
    if bad:
        msg = (
            f"GFPGAN checkpoint differs from the clean v1.3 / v1.4 network (out_size 512, channel_multiplier 2,"
            f" different_w, sft_half) at {', '.join(bad)}: not supported"
        )
        raise WeightsError(msg)
    return "gfpgan-v1.4", {}, dict(sd)
