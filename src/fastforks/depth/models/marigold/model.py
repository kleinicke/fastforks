"""Marigold runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `MarigoldDepthPipeline.__call__` with `ensemble_size=1`: resize the longest side to
`long_side` (bilinear, antialiased, rounded to 8-bit as upstream resizes the uint8 image), map to `[-1, 1]`, encode
with the VAE (posterior mean x 0.18215), denoise a Gaussian latent in `steps` DDIM steps (v-prediction, trailing
timesteps, zero terminal SNR) with the UNet conditioned on the image latent and the empty-prompt CLIP embedding, decode,
average the three channels, clip to `[-1, 1]`, map to `[0, 1]`, resize to the input size (bilinear) and clip.

The initial noise is `torch.randn` from a CPU generator seeded with `seed` (float32, then moved to the device), so a
given seed and input size give the same noise on every device and in every mode. Upstream draws it from the generator
the caller passes (`marigold_depth_pipeline.py`, `single_infer`), on the pipeline's device and dtype: the values equal
upstream's with a seeded CPU generator, but differ from upstream's CUDA generator (and fp16 noise) for the same seed.
The noise is drawn eagerly (`Noise`) and kept for the last latent shape, outside the traced graph, so `module()`
compiles and exports; a traced or exported module reuses the noise of the shape it was traced with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.lazy import lazy
from fastforks._core.upload import device_tensor
from fastforks.depth._runner import Runner
from fastforks.shared.sd2 import EMPTY_PROMPT, LATENT_SCALE
from fastforks.shared.sd2.graph import DiffusionStage

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as F

    from fastforks.depth._runner import Context
    from fastforks.shared.sd2 import Noise, SD2Net

    from .net.ddim import DDIM
else:  # an MLX run on a warm cache never imports torch (`MlxPortable`)
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

_MIN_SIDE = 8  # fixed: smallest network input side (the VAE encoder fails below 8: measured 3..7 fail, 8 works)


@dataclass(frozen=True)
class Params:
    """Load options."""

    steps: int  # DDIM denoising steps
    long_side: int  # longest side of the network input; 0 = the input size
    seed: int  # initial-noise seed


def network_size(h: int, w: int, res: int) -> tuple[int, int]:
    """Upstream `resize_max_res`: scale the longest side to `res` (sides truncated).

    A side below `_MIN_SIDE` (aspect ratio above ~100, where the VAE fails) is `_MIN_SIDE` (stretched).
    """
    f = min(res / w, res / h)
    return max(_MIN_SIDE, int(h * f)), max(_MIN_SIDE, int(w * f))


def prepare(image: torch.Tensor, res: int) -> torch.Tensor:
    """`[B, 3, H, W]` in `[0, 1]` -> network input in `[-1, 1]` (float32)."""
    rgb = image * 255.0
    if res > 0:
        size = network_size(*image.shape[-2:], res)
        rgb = F.interpolate(rgb, size, mode="bilinear", align_corners=False, antialias=True).round_().clamp_(0, 255)
    return rgb / 255.0 * 2.0 - 1.0


def finish(d: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """Decoded `[B, 3, h, w]` -> depth `[B, H, W]` in `[0, 1]` (float32)."""
    d = (d.mean(dim=1, keepdim=True).clip(-1.0, 1.0) + 1.0) / 2.0
    return F.interpolate(d.float(), size, mode="bilinear", align_corners=False, antialias=True)[:, 0].clip(0, 1)


def infer(net: SD2Net, image: torch.Tensor, params: Params, noise: Noise, ddim: DDIM) -> torch.Tensor:
    """Upstream `single_infer` on one image (the plain modules, in the dtype of `net`)."""
    dtype = net.empty_text.dtype
    x = prepare(image, params.long_side).to(dtype)
    rgb = net.vae.encode_mean(x) * LATENT_SCALE
    (z,) = noise(rgb.shape, rgb.device, dtype)
    ctx = net.empty_text.to(dtype).expand(rgb.shape[0], -1, -1)
    for t in ddim.timesteps:
        v = net.unet(torch.cat([rgb, z], dim=1), device_tensor(t, device=rgb.device), ctx)
        z = ddim.step(v, t, z)
    return finish(net.vae.decode(z / LATENT_SCALE), image.shape[-2:])


class Portable(DiffusionStage, Runner):
    """Plain PyTorch (SDPA attention): float32, or float16 weights and activations (upstream `half_precision`)."""

    dtypes = ("float32", "float16")
    batch = 1  # the seeded noise is per image
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        from fastforks.shared.sd2 import Noise, load_net  # noqa: PLC0415 - torch

        from .net.ddim import DDIM  # noqa: PLC0415

        self.net = load_net(ctx)
        self.dtype = torch.float16 if ctx.dtype == "float16" else torch.float32
        self.net.to(self.dtype)
        self.noise = Noise(ctx.params.seed)
        with torch.inference_mode(False):  # noqa: FBT003 - constants of the traced module(); positional (dynamo)
            self.ddim = DDIM(ctx.params.steps)

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        return infer(self.net, image, self.ctx.params, self.noise, self.ddim)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Affine-invariant depth of one image."""
        return {"depth": self._net(image)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[1, 3, H, W]` in `[0, 1]` -> depth `[1, H, W]` in `[0, 1]`.

        Call it once eagerly per input size before tracing: the seeded noise is drawn outside the graph (`Noise`).
        """
        from fastforks.depth._runner import Forward  # noqa: PLC0415 - a torch class, made at first use

        return Forward(self.net, lambda _net, image: self._forward_crop(image))


class Kernels(DiffusionStage, Runner):
    """float16 channels-last, cuDNN fp16-accumulate convs, constants of the prompt and the timesteps computed once."""

    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network, convert it and precompute the constants."""
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - torch
        from fastforks.shared.sd2 import Noise, load_net  # noqa: PLC0415
        from fastforks.shared.sd2.net.fast import Fast  # noqa: PLC0415

        from .net.ddim import DDIM  # noqa: PLC0415

        cudnn_hacc.load(ctx.device)
        self.net = load_net(ctx).half().to(memory_format=torch.channels_last)
        self.ddim = DDIM(ctx.params.steps)
        with torch.inference_mode():
            self.fast = Fast(self.net.unet, self.net.empty_text.half(), self.ddim.timesteps)
            self.fast.release_constant_projections()
        self.noise = Noise(ctx.params.seed)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Affine-invariant depth of one image."""
        return {"depth": self._net(image)}

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        p, f = self.ctx.params, self.fast
        x = prepare(image, p.long_side).half()
        rgb = f.encode_mean(self.net.vae, x) * LATENT_SCALE
        (z,) = self.noise(rgb.shape, rgb.device, torch.float16)
        for t in self.ddim.timesteps:
            z = self.ddim.step(f.unet_forward(torch.cat([rgb, z], dim=1), t), t, z)
        return finish(f.decode(self.net.vae, z / LATENT_SCALE), image.shape[-2:])


def ddim_coefficients(steps: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    """`DDIM(steps)`'s timesteps and step coefficients in NumPy float32 (torch-free, for the MLX runner)."""
    n = 1000
    betas = np.linspace(0.00085**0.5, 0.012**0.5, n, dtype=np.float32) ** 2
    s = np.sqrt(np.cumprod(np.float32(1) - betas, dtype=np.float64).astype(np.float32))  # torch: a double product
    s0, st = s[0], s[-1]
    s = (s - st) * (s0 / (s0 - st))
    bar = s**2
    alphas = np.concatenate([bar[:1], bar[1:] / bar[:-1]]).astype(np.float32)
    cum = np.cumprod(np.float32(1) - (np.float32(1) - alphas), dtype=np.float64).astype(np.float32)
    ts = (np.round(np.arange(n, 0, -n / steps)).astype(np.int64) - 1).tolist()
    out = []
    for t in ts:
        prev = t - n // steps
        a_t, a_p = cum[t], cum[prev] if prev >= 0 else cum[0]
        sa, sb, sp, d = (float(v) for v in (np.sqrt(a_t), np.sqrt(1 - a_t), np.sqrt(a_p), np.sqrt(1 - a_p)))
        out.append((t, (sa, sb, sp, d)))
    return out


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the hand-written SD2 UNet and VAE (`fastforks.shared.sd2.mlx_net`).

    NumPy in and out (`arrays`). The DDIM loop and the noise stay on the host (NumPy float32, the noise equal to the
    CPU generator's up to the last bit of `log` / `cos`); one evaluated UNet call per step, the latent float32
    between steps. Both antialiased resizes are MLX matmuls.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = 1  # the seeded noise is per image
    Params = Params
    cache_mb = 128  # swept 128/256/512 end to end: fp16 flat, fp32 3.4 % faster at 512 for a 10 % higher peak

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared.sd2 import mlx_net  # noqa: PLC0415

        self.unet, self.vae = mlx_net.load(ctx, EMPTY_PROMPT)
        self.steps = ddim_coefficients(ctx.params.steps)
        self.noise: tuple[tuple[int, ...], np.ndarray] | None = None
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        intrinsics: np.ndarray | None,  # noqa: ARG002 - unused
    ) -> dict[str, np.ndarray]:
        """Affine-invariant depth `[1, H, W]` of a `[1, 3, H, W]` float32 image in `[0, 1]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - MLX resizes
        from fastforks.shared.sd2 import mlx_net  # noqa: PLC0415

        p, dt = self.ctx.params, self.unet.dtype
        x = mx.array(image) * 255.0
        if p.long_side > 0:
            x = mx.clip(
                mx.round(mlx_resize.antialias(x, network_size(*image.shape[-2:], p.long_side), "bilinear")), 0, 255
            )
        x = (x / 255.0 * 2.0 - 1.0).transpose(0, 2, 3, 1).astype(dt)
        rgb = (self.vae.encode_mean(x) * LATENT_SCALE).astype(dt)
        mx.eval(rgb)
        shape = (rgb.shape[0], rgb.shape[3], rgb.shape[1], rgb.shape[2])  # NCHW, as torch draws it
        if self.noise is None or self.noise[0] != shape:
            (z0,) = mlx_net.randn(shape, p.seed)
            self.noise = (shape, z0)
        z = mx.array(self.noise[1].transpose(0, 2, 3, 1))
        for t, (sa, sb, sp, d) in self.steps:
            v = self.unet(mx.concatenate([rgb, z.astype(dt)], axis=-1), t).astype(mx.float32)
            z = sp * (sa * z - sb * v) + d * (sa * v + sb * z)
            mx.eval(z)
        y = self.vae.decode((z / LATENT_SCALE).astype(dt)).astype(mx.float32)
        y = (mx.clip(y.mean(axis=-1), -1.0, 1.0) + 1.0) / 2.0
        y = mx.clip(mlx_resize.antialias(y[:, None], image.shape[-2:], "bilinear")[:, 0], 0, 1)
        mx.eval(y)
        return {"depth": np.asarray(y)}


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

        port = mlx_wrap.port(Portable, attrs=("net.unet",), methods=("net.vae.encode_mean", "net.vae.decode"))
        return {"portable_mlx": port, "kernels_mlx": port}
    raise AttributeError(name)
