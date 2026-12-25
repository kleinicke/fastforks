"""StableNormal turbo runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `YOSONormalsPipeline.__call__` as hubconf's `StableNormal_turbo` sets it up (`t_start=0`, one
step, the default `processing_resolution=768`, `ensemble_size=1`): map to `[-1, 1]`, resize the longest side to
`long_side` (bilinear, antialiased, sides truncated), pad the bottom / right to a multiple of 8 (replicate), encode with
the VAE (posterior mode x 0.18215), run the ControlNet encoder (a UNet encoder, `ControlNetVAEModel`: its zero
convolutions are skipped upstream) on the image latent at timestep 0, run the UNet at timestep 0 on a Gaussian latent
with the ControlNet's outputs added to its skips and mid block, decode, normalise, remove the padding, resize to the
input size (bilinear, not antialiased) and normalise again. Both networks see the empty prompt as diffusers'
`encode_prompt` makes it (padded to 77 tokens). StableNormal's normals point x left, y up, z towards the camera (as
Lotus'; measured: the x flip takes the mean angular error on iBims-1 from 66 to 18 degrees); they are returned in the
camera frame (x right, y down, z forward).

The Gaussian latent comes from a CPU generator seeded with `seed` (float32, then moved to the device); upstream draws it
from the unseeded global RNG. The UNet's encoder sees nothing but this noise (the image enters through the ControlNet's
outputs), so its outputs are computed once per latent shape (`Noise`), eagerly and outside the traced graph: `module()`
compiles and exports, and a traced or exported module reuses the noise of its traced shape.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import TYPE_CHECKING, cast

import numpy as np

from fastforks._core.lazy import lazy
from fastforks._core.tracing import in_onnx_export
from fastforks._core.upload import device_tensor
from fastforks.depth._runner import Runner
from fastforks.shared.sd2 import EMPTY_PROMPT_77, LATENT_SCALE
from fastforks.shared.sd2.graph import DiffusionStage
from fastforks.shared.torch_cpu_np import linear_matrix

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
    import torch.nn.functional as F
    from torch import nn

    from fastforks.depth._runner import Context
    from fastforks.shared.sd2 import Noise, SD2Net
    from fastforks.shared.sd2.net.fast import Fast
    from fastforks.shared.sd2.net.unet import ControlNetEncoder, ResnetBlock2D
    from fastforks.shared.sd2.net.vae import DecoderBlock
else:  # an MLX run on a warm cache never imports torch (`MlxPortable`)
    torch = lazy("torch")
    F = lazy("torch.nn.functional")
    nn = lazy("torch.nn")

TIMESTEP = 0  # fixed: hubconf StableNormal_turbo `t_start=0`, the ControlNet's and the UNet's timestep
_ALIGN = 8  # fixed: the VAE downsampling factor; the input is padded to a multiple of it
_CAMERA = (-1.0, -1.0, -1.0)  # fixed: StableNormal's (x left, y up, z to the viewer) -> camera (y down, z forward)
_UNUSED = ("controlnet_cond_embedding.", "controlnet_down_blocks.", "controlnet_mid_block.")  # skipped upstream
_LARGE_DECODER_PIXELS = 1_000_000  # fixed: input size from which the decoder runs memory-bounded (no numerics change)


@dataclass(frozen=True)
class Params:
    """Load options."""

    long_side: int  # longest side of the network input; 0 = the input size
    seed: int  # noise seed


def network_size(h: int, w: int, res: int) -> tuple[int, int]:
    """The diffusers `resize_to_max_edge`: the longest side becomes `res` (sides truncated)."""
    new_h, new_w = h * res // max(h, w), w * res // max(h, w)
    if not (new_h and new_w):
        msg = f"extreme aspect ratio of the input image: {w} x {h}"
        raise ValueError(msg)
    return new_h, new_w


def prepare(image: torch.Tensor, res: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """`[B, 3, H, W]` in `[0, 1]` -> the padded network input in `[-1, 1]` (float32) and the padding (bottom, right)."""
    x = image * 2.0 - 1.0
    if res > 0:
        x = F.interpolate(x, network_size(*image.shape[-2:], res), mode="bilinear", antialias=True)
    ph, pw = -x.shape[-2] % _ALIGN, -x.shape[-1] % _ALIGN
    return F.pad(x, (0, pw, 0, ph), mode="replicate"), (ph, pw)


def _unit(n: torch.Tensor) -> torch.Tensor:
    """Upstream `normalize_normals` (norm clamped at 1e-6)."""
    return n / torch.linalg.vector_norm(n, dim=1, keepdim=True).clamp(min=1e-6)


def finish(n: torch.Tensor, pad: tuple[int, int], size: tuple[int, ...]) -> torch.Tensor:
    """Decoded `[B, 3, h, w]` -> unit normals `[B, H, W, 3]` in the camera frame (float32)."""
    ph, pw = pad
    n = _unit(n.float())[:, :, : -ph or None, : -pw or None]
    if tuple(n.shape[-2:]) != tuple(size):
        n = F.interpolate(n, size, mode="bilinear")
    n = _unit(n) * device_tensor(_CAMERA, device=n.device, dtype=n.dtype)[:, None, None]
    return n.permute(0, 2, 3, 1)


def _nets(ctx: Context) -> tuple[SD2Net, ControlNetEncoder]:
    """UNet + VAE + the 77-token empty prompt (files 0, 1) and the ControlNet encoder (file 2)."""
    from fastforks.shared.sd2 import load_net  # noqa: PLC0415 - torch
    from fastforks.shared.sd2.net.unet import ControlNetEncoder  # noqa: PLC0415

    net = load_net(ctx, prompt=EMPTY_PROMPT_77, cin=4)
    with torch.device("meta"):
        control = ControlNetEncoder(cin=4).to(dtype=net.empty_text.dtype)
    control.to_empty(device=ctx.device)
    control.load_state_dict({k: v for k, v in ctx.state_dict(2, strip="").items() if not k.startswith(_UNUSED)})
    return net, control.eval()


def _encode(net: SD2Net, z: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The UNet's time embedding, mid output and skips for the noise `z`."""
    ctx = net.empty_text.expand(z.shape[0], -1, -1)
    mid, skips, temb = net.unet.encode(z, device_tensor(TIMESTEP, device=z.device), ctx)
    return temb, mid, *skips


def _encode_fast(fast: Fast, z: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The UNet's mid output and skips for the noise `z`."""
    mid, skips = fast.encode(z, TIMESTEP)
    return mid, *skips


def infer(net: SD2Net, control: ControlNetEncoder, image: torch.Tensor, params: Params, noise: Noise) -> torch.Tensor:
    """The pipeline on one image (the plain modules, in the dtype of `net`)."""
    x, pad = prepare(image, params.long_side)
    ctx = net.empty_text.expand(x.shape[0], -1, -1)
    rgb = net.vae.encode_mean(x.to(ctx.dtype)) * LATENT_SCALE
    temb, *encoded = noise(rgb.shape, rgb.device, ctx.dtype)
    residuals = control(rgb, device_tensor(TIMESTEP, device=rgb.device), ctx)
    mid, *skips = (e + r for e, r in zip(encoded, residuals, strict=True))
    pred = net.unet.decode(mid, skips, temb, ctx)
    return finish(net.vae.decode(pred / LATENT_SCALE), pad, image.shape[-2:])


@lru_cache(maxsize=1)
def _both_class() -> type:
    """`_Both`: the SD2 network and the ControlNet encoder as one module (`Forward` traces one). Made at first use."""

    class _Both(nn.Module):
        def __init__(self, net: SD2Net, control: ControlNetEncoder) -> None:
            super().__init__()
            self.net, self.control = net, control

    return _Both


@lru_cache(maxsize=1)
def _decoder_conv_class() -> type:
    """`_DecoderConv`: bounds the final VAE block's convolution workspace in large CUDA inference calls."""

    class _DecoderConv(nn.Conv2d):
        def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - match nn.Conv2d.forward
            """Convolve four row groups with the padding halo of the original 3 x 3 convolution."""
            convolve = super().forward
            if (
                input.dtype != torch.float16
                or not input.is_cuda
                or not input.is_contiguous()
                or torch.is_grad_enabled()
                or torch.compiler.is_compiling()
                or torch.jit.is_tracing()
                or in_onnx_export()
                or input.shape[-2] * input.shape[-1] < _LARGE_DECODER_PIXELS
            ):
                return convolve(input)

            batch, _, height, width = input.shape
            rows = (height + 3) // 4
            out = input.new_empty((batch, self.out_channels, height, width))
            for start in range(0, height, rows):
                stop = min(height, start + rows)
                first, last = max(0, start - 1), min(height, stop + 1)
                part = convolve(input[..., first:last, :].contiguous())
                offset = start - first
                out[..., start:stop, :].copy_(part[..., offset : offset + stop - start, :])
                del part
            return out

    return _DecoderConv


class Portable(DiffusionStage, Runner):
    """Plain PyTorch (SDPA attention): float32, or float16 weights and activations."""

    dtypes = ("float32", "float16")
    batch = 1  # the seeded noise is per image
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the networks."""
        super().__init__(ctx)
        from fastforks.shared.sd2 import Noise  # noqa: PLC0415 - torch

        self.dtype = torch.float16 if ctx.dtype == "float16" else torch.float32
        self.both = _both_class()(*_nets(ctx)).to(self.dtype)
        if ctx.device.type == "cuda" and self.dtype == torch.float16:
            final = cast("DecoderBlock", self.both.net.vae.decoder.up_blocks[-1])
            for resnet in cast("Iterable[ResnetBlock2D]", final.resnets):
                resnet.conv1.__class__ = _decoder_conv_class()
                resnet.conv2.__class__ = _decoder_conv_class()
        self.noise = Noise(ctx.params.seed, then=partial(_encode, self.both.net))

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        return infer(self.both.net, self.both.control, image, self.ctx.params, self.noise)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Surface normals of one image."""
        return {"normals": self._net(image)}

    def module(self) -> torch.nn.Module:
        """The networks with their input handling: `[1, 3, H, W]` in `[0, 1]` -> normals `[1, H, W, 3]`.

        Call it once eagerly per input size before tracing: the seeded noise is drawn outside the graph (`Noise`).
        """
        from fastforks.depth._runner import Forward  # noqa: PLC0415 - a torch class, made at first use

        return Forward(self.both, lambda _net, image: self._forward_crop(image))


class Kernels(DiffusionStage, Runner):
    """float16 channels-last, fused convs, constants of the prompt and the timestep computed once."""

    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the networks, convert them and precompute the constants."""
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - torch
        from fastforks.shared.sd2 import Noise  # noqa: PLC0415
        from fastforks.shared.sd2.net.fast import Fast  # noqa: PLC0415

        cudnn_hacc.load(ctx.device)
        net, control = _nets(ctx)
        self.net = net.half().to(memory_format=torch.channels_last)
        control = control.half().to(memory_format=torch.channels_last)
        text = self.net.empty_text.half()
        with torch.inference_mode():
            self.fast = Fast(self.net.unet, text, [TIMESTEP])
            self.fast_control = Fast(control, text, [TIMESTEP])
            self.fast.release_constant_projections()
            self.fast_control.release_constant_projections()
        self.noise = Noise(ctx.params.seed, then=partial(_encode_fast, self.fast))

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Surface normals of one image."""
        return {"normals": self._net(image)}

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        f = self.fast
        x, pad = prepare(image, self.ctx.params.long_side)
        rgb = f.encode_mean(self.net.vae, x.half()) * LATENT_SCALE
        encoded = self.noise(rgb.shape, rgb.device, torch.float16)
        residuals = _encode_fast(self.fast_control, rgb)
        mid, *skips = (r.add_(e) for r, e in zip(residuals, encoded, strict=True))
        pred = f.unet_decode(mid, skips, TIMESTEP)
        return finish(f.decode(self.net.vae, pred / LATENT_SCALE), pad, image.shape[-2:])


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the hand-written SD2 UNet, VAE and ControlNet encoder (`shared.sd2.mlx_net`).

    NumPy in and out (`arrays`). One step: the ControlNet encoder on the image latent, the UNet on the noise with its
    outputs added to the skips and the mid output (one `mx.compile`d function); the noise comes from the host (NumPy
    float32, equal to the CPU generator's up to the last bit of `log` / `cos`). Both resizes are MLX matrix products.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = 1  # the seeded noise is per image
    Params = Params
    cache_mb = 128  # as marigold (swept there)

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX networks."""
        super().__init__(ctx)
        from fastforks._core.mlx import mx, request_cache, tuning  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared.sd2 import mlx_net  # noqa: PLC0415

        self.unet, self.vae, self.control = mlx_net.load_control(ctx, EMPTY_PROMPT_77, 2)
        unet, control = self.unet, self.control
        self.noise: tuple[tuple[int, ...], np.ndarray] | None = None

        def step(z: mx.array, rgb: mx.array, *tb: mx.array) -> mx.array:
            n = len(unet.resnets)
            mid, skips = control.encode(rgb, dict(zip(control.resnets, tb[n:], strict=True)))
            return unet.forward(z, dict(zip(unet.resnets, tb[:n], strict=True)), residuals=(skips, mid))

        self.step = mx.compile(step) if tuning().compile_steps else step
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        intrinsics: np.ndarray | None,  # noqa: ARG002 - unused
    ) -> dict[str, np.ndarray]:
        """Surface normals `[1, H, W, 3]` of a `[1, 3, H, W]` float32 image in `[0, 1]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - MLX resizes
        from fastforks.shared.sd2 import mlx_net  # noqa: PLC0415

        p, dt = self.ctx.params, self.unet.dtype
        size = tuple(image.shape[-2:])
        x = mx.array(image) * 2.0 - 1.0
        if p.long_side > 0:
            x = mlx_resize.antialias(x, network_size(*size, p.long_side), "bilinear")
        ph, pw = -x.shape[-2] % _ALIGN, -x.shape[-1] % _ALIGN
        x = mx.pad(x, [(0, 0), (0, 0), (0, ph), (0, pw)], mode="edge").transpose(0, 2, 3, 1).astype(dt)
        rgb = (self.vae.encode_mean(x) * LATENT_SCALE).astype(dt)
        shape = (rgb.shape[0], rgb.shape[3], rgb.shape[1], rgb.shape[2])  # NCHW, as torch draws it
        if self.noise is None or self.noise[0] != shape:
            (eps,) = mlx_net.randn(shape, p.seed)
            self.noise = (shape, eps.transpose(0, 2, 3, 1))
        tb = [*self.unet.time_bias(TIMESTEP).values(), *self.control.time_bias(TIMESTEP).values()]
        pred = self.step(mx.array(self.noise[1]).astype(dt), rgb, *tb)
        y = self.vae.decode((pred / LATENT_SCALE).astype(dt)).astype(mx.float32)
        y = y / mx.maximum(mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True)), 1e-6)
        h, w = y.shape[1] - ph, y.shape[2] - pw
        y = y[:, :h, :w]
        if (h, w) != size:
            wh, ww = mx.array(linear_matrix(h, size[0])), mx.array(linear_matrix(w, size[1]))
            y = mx.einsum("oh,bhwc->bowc", wh, y)
            y = mx.einsum("pw,bowc->bopc", ww, y)
        y = y / mx.maximum(mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True)), 1e-6) * mx.array(_CAMERA)
        mx.eval(y)
        return {"normals": np.asarray(y)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,
    "kernels_mlx": MlxPortable,
}


def __getattr__(name: str) -> object:
    """`GRAPH_RUNNERS` (FASTFORKS_MLX_GRAPH=1, tools/mlx_core_ab.py): the exported-graph port the MLX port replaced.

    Built on demand: `mlx_wrap` imports torch, which an MLX run does not.
    """
    if name == "GRAPH_RUNNERS":
        from fastforks.shared import mlx_wrap  # noqa: PLC0415

        port = mlx_wrap.port(
            Portable,
            attrs=("both.control",),
            methods=("both.net.unet.encode", "both.net.unet.decode", "both.net.vae.encode_mean", "both.net.vae.decode"),
            cache_mb=1024,
        )
        return {"portable_mlx": port, "kernels_mlx": port}
    raise AttributeError(name)
