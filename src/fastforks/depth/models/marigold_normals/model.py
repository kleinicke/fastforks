"""Marigold normals runners: weights -> network and the portable / kernels forward passes.

Both follow diffusers `MarigoldNormalsPipeline.__call__` with `ensemble_size=1` and `use_full_z_range`: map to
`[-1, 1]`, resize the longest side to `long_side` (bilinear, antialiased, sides truncated), pad the bottom / right to a
multiple of 8 (replicate), encode with the VAE (posterior mean x 0.18215), denoise a Gaussian latent in `steps` steps
(v-prediction; LCM for v0.1, Marigold depth's DDIM for v1-1) with the UNet conditioned on the image latent and the
empty-prompt CLIP embedding, decode, clip to `[-1, 1]`, normalise, remove the padding, resize to the input size
(bilinear, not antialiased) and normalise again.
Marigold's normals point x right, y up, z towards the camera; they are returned in the camera frame (y down, z forward).

The initial latent and LCM's noise of every step but the last are drawn in that order from one CPU generator seeded with
`seed` (float32, then moved to the device): the values equal diffusers' with a seeded CPU generator (float32), but
differ from a CUDA generator's. The noise is drawn eagerly (`Noise`) and kept for the last latent shape, outside the
traced graph, so `module()` compiles and exports; a traced or exported module reuses the noise of its traced shape.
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
from fastforks.shared.torch_cpu_np import linear_matrix

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as F

    from fastforks.depth._runner import Context
    from fastforks.depth.models.marigold.net.ddim import DDIM
    from fastforks.shared.sd2 import Noise, SD2Net

    from .net.lcm import LCM
else:  # an MLX run on a warm cache never imports torch (`MlxPortable`)
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

_ALIGN = 8  # fixed: the VAE downsampling factor; the input is padded to a multiple of it
_CAMERA = (1.0, -1.0, -1.0)  # fixed: Marigold's (x right, y up, z to the viewer) -> camera (y down, z forward)


@dataclass(frozen=True)
class Params:
    """Load options."""

    scheduler: str  # "lcm" or "ddim"
    steps: int  # denoising steps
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
    """The diffusers `normalize_normals` (norm clamped at 1e-6)."""
    return n / torch.linalg.vector_norm(n, dim=1, keepdim=True).clamp(min=1e-6)


def finish(n: torch.Tensor, pad: tuple[int, int], size: tuple[int, ...]) -> torch.Tensor:
    """Decoded `[B, 3, h, w]` -> unit normals `[B, H, W, 3]` in the camera frame (float32)."""
    ph, pw = pad
    n = _unit(n.float().clip(-1.0, 1.0))[:, :, : -ph or None, : -pw or None]
    if tuple(n.shape[-2:]) != tuple(size):
        n = F.interpolate(n, size, mode="bilinear")
    n = _unit(n) * device_tensor(_CAMERA, device=n.device, dtype=n.dtype)[:, None, None]
    return n.permute(0, 2, 3, 1)


def _schedule(p: Params) -> tuple[LCM | DDIM, Noise]:
    """The variant's denoising steps and their noise: the initial latent; LCM draws once more per step but the last."""
    from fastforks.shared.sd2 import Noise  # noqa: PLC0415 - torch

    if p.scheduler == "ddim":
        from fastforks.depth.models.marigold.net.ddim import DDIM  # noqa: PLC0415

        return DDIM(p.steps), Noise(p.seed)
    from .net.lcm import LCM  # noqa: PLC0415

    return LCM(p.steps), Noise(p.seed, draws=p.steps)


def infer(net: SD2Net, image: torch.Tensor, params: Params, noise: Noise, schedule: LCM | DDIM) -> torch.Tensor:
    """The pipeline on one image (the plain modules, in the dtype of `net`)."""
    dtype = net.empty_text.dtype
    x, pad = prepare(image, params.long_side)
    rgb = net.vae.encode_mean(x.to(dtype)) * LATENT_SCALE
    z, *step_noise = noise(rgb.shape, rgb.device, dtype)
    ctx = net.empty_text.to(dtype).expand(rgb.shape[0], -1, -1)
    for i, t in enumerate(schedule.timesteps):
        v = net.unet(torch.cat([rgb, z], dim=1), device_tensor(t, device=rgb.device), ctx)
        z = schedule.step(v, t, z, *step_noise[i : i + 1])
    return finish(net.vae.decode(z / LATENT_SCALE), pad, image.shape[-2:])


class Portable(DiffusionStage, Runner):
    """Plain PyTorch (SDPA attention): float32, or float16 weights and activations."""

    dtypes = ("float32", "float16")
    batch = 1  # the seeded noise is per image
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        from fastforks.shared.sd2 import load_net  # noqa: PLC0415 - torch

        self.net = load_net(ctx)
        self.dtype = torch.float16 if ctx.dtype == "float16" else torch.float32
        self.net.to(self.dtype)
        with torch.inference_mode(False):  # noqa: FBT003 - constants of the traced module(); positional (dynamo)
            self.schedule, self.noise = _schedule(ctx.params)

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        return infer(self.net, image, self.ctx.params, self.noise, self.schedule)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Surface normals of one image."""
        return {"normals": self._net(image)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[1, 3, H, W]` in `[0, 1]` -> normals `[1, H, W, 3]`.

        Call it once eagerly per input size before tracing: the seeded noise is drawn outside the graph (`Noise`).
        """
        from fastforks.depth._runner import Forward  # noqa: PLC0415 - a torch class, made at first use

        return Forward(self.net, lambda _net, image: self._forward_crop(image))


class Kernels(DiffusionStage, Runner):
    """float16 channels-last, fused convs, constants of the prompt and the timesteps computed once."""

    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network, convert it and precompute the constants."""
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - torch
        from fastforks.shared.sd2 import load_net  # noqa: PLC0415
        from fastforks.shared.sd2.net.fast import Fast  # noqa: PLC0415

        cudnn_hacc.load(ctx.device)
        self.net = load_net(ctx).half().to(memory_format=torch.channels_last)
        self.schedule, self.noise = _schedule(ctx.params)
        with torch.inference_mode():
            self.fast = Fast(self.net.unet, self.net.empty_text.half(), self.schedule.timesteps)
            self.fast.release_constant_projections()

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Surface normals of one image."""
        return {"normals": self._net(image)}

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        p, f = self.ctx.params, self.fast
        x, pad = prepare(image, p.long_side)
        rgb = f.encode_mean(self.net.vae, x.half()) * LATENT_SCALE
        z, *step_noise = self.noise(rgb.shape, rgb.device, torch.float16)
        for i, t in enumerate(self.schedule.timesteps):
            v = f.unet_forward(torch.cat([rgb, z], dim=1), t)
            z = self.schedule.step(v, t, z, *step_noise[i : i + 1])
        return finish(f.decode(self.net.vae, z / LATENT_SCALE), pad, image.shape[-2:])


def lcm_coefficients(steps: int) -> list[tuple[int, tuple[float, ...]]]:
    """`LCM(steps)`'s timesteps and step coefficients in NumPy float32 (torch-free).

    Per step `sa`, `sb`, `c_out`, `c_skip`, `sp`, `sq`.
    """
    f = np.float32
    n, orig, scaling, sigma = 1000, 50, 10.0, 0.5
    betas = np.linspace(0.00085**0.5, 0.012**0.5, n, dtype=f) ** 2
    cum = np.cumprod(f(1) - betas, dtype=np.float64).astype(f)  # torch: a double product
    k = n // orig
    origin = (np.arange(1, orig + 1) * k - 1)[::-1]
    ts = [int(t) for t in origin[np.floor(np.linspace(0, len(origin), num=steps, endpoint=False)).astype(np.int64)]]
    out = []
    for t, nxt in zip(ts, [*ts[1:], None], strict=True):
        a_t = cum[t]
        p = t if nxt is None else nxt
        a_p = cum[p] if p >= 0 else cum[0]
        scaled = f(t) * f(scaling)
        c_skip = f(sigma**2) / (scaled**2 + f(sigma**2))
        c_out = scaled / (scaled**2 + f(sigma**2)) ** f(0.5)
        out.append(
            (
                t,
                tuple(
                    float(v)
                    for v in (np.sqrt(a_t), np.sqrt(f(1) - a_t), c_out, c_skip, np.sqrt(a_p), np.sqrt(f(1) - a_p))
                ),
            )
        )
    return out


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the hand-written SD2 UNet and VAE (`fastforks.shared.sd2.mlx_net`).

    NumPy in and out (`arrays`). The denoising loop and the noise stay on the host (NumPy float32, the noise equal to
    the CPU generator's up to the last bit of `log` / `cos`); one evaluated UNet call per step, the latent float32
    between steps. The antialiased resize and the final bilinear resize are MLX matrix products.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = 1  # the seeded noise is per image
    Params = Params
    cache_mb = 128  # as marigold (swept there)

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - needs the mlx extra
        from fastforks.depth.models.marigold.model import ddim_coefficients  # noqa: PLC0415
        from fastforks.shared.sd2 import mlx_net  # noqa: PLC0415

        self.unet, self.vae = mlx_net.load(ctx, EMPTY_PROMPT)
        self.ddim = ctx.params.scheduler == "ddim"
        self.steps = (ddim_coefficients if self.ddim else lcm_coefficients)(ctx.params.steps)
        self.noise: tuple[tuple[int, ...], list[np.ndarray]] | None = None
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
        mx.eval(rgb)
        shape = (rgb.shape[0], rgb.shape[3], rgb.shape[1], rgb.shape[2])  # NCHW, as torch draws it
        if self.noise is None or self.noise[0] != shape:
            draws = mlx_net.randn(shape, p.seed, 1 if self.ddim else p.steps)
            self.noise = (shape, [d.transpose(0, 2, 3, 1) for d in draws])
        z = mx.array(self.noise[1][0])
        for i, (t, coefficients) in enumerate(self.steps):
            v = self.unet(mx.concatenate([rgb, z.astype(dt)], axis=-1), t).astype(mx.float32)
            if self.ddim:
                sa, sb, sp, sq = coefficients
                z = sp * (sa * z - sb * v) + sq * (sa * v + sb * z)
            else:
                sa, sb, c_out, c_skip, sp, sq = coefficients
                z = c_out * (sa * z - sb * v) + c_skip * z
                if i + 1 < len(self.steps):
                    z = sp * z + sq * mx.array(self.noise[1][i + 1])
            mx.eval(z)
        y = mx.clip(self.vae.decode((z / LATENT_SCALE).astype(dt)).astype(mx.float32), -1.0, 1.0)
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

        port = mlx_wrap.port(Portable, attrs=("net.unet",), methods=("net.vae.encode_mean", "net.vae.decode"))
        return {"portable_mlx": port, "kernels_mlx": port}
    raise AttributeError(name)
