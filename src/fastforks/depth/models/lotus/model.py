"""Lotus normals runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `LotusGPipeline` / `LotusDPipeline.__call__` with `infer.py`'s settings (one step at timestep 999,
the empty prompt, the normals task switcher): map to `[-1, 1]`, resize the longest side to `long_side` (bilinear,
antialiased, sides truncated as upstream's float arithmetic does), encode with the VAE (a posterior sample x 0.18215),
run the UNet once (sample prediction) on the image latent (Lotus-D) or on the image latent next to a Gaussian latent
(Lotus-G), decode, map to `[0, 1]` (clamped), resize to the input size (nearest-exact) and return `2 x - 1` normalised.
Lotus' normals point x left, y up, z towards the camera (its Hypersim training normals: `x *= -1` only); they are
returned in the camera frame (x right, y down, z forward).

The noise is one tensor from a CPU generator seeded with `seed` (float32, then moved to the device), used both as the
Lotus-G latent and as the posterior sample's noise: upstream draws the latent from its seeded generator and the
posterior noise from the global RNG, both seeded with the same seed by `infer.py --seed` (`seed_all`), so for the first
image they are the same tensor (CPU). A CUDA generator's values differ. The noise is drawn eagerly (`Noise`) outside the
traced graph, so `module()` compiles and exports; a traced or exported module reuses the noise of its traced shape.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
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
else:  # an MLX run on a warm cache never imports torch (`MlxPortable`)
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

TIMESTEP = 999  # fixed: upstream infer.py / eval.py `--timestep` default, the one the models were trained at
TASK = (math.sin(1.0), math.sin(0.0), math.cos(1.0), math.cos(0.0))  # fixed: upstream's normals task switcher
_CAMERA = (-1.0, -1.0, -1.0)  # fixed: Lotus' (x left, y up, z to the viewer) -> camera (x right, y down, z forward)


@dataclass(frozen=True)
class Params:
    """Load options."""

    generative: bool  # Lotus-G: the UNet also gets a noise latent (8 input channels); Lotus-D: the image latent only
    long_side: int  # longest side of the network input; 0 = the input size
    seed: int  # noise seed


def network_size(h: int, w: int, res: int) -> tuple[int, int]:
    """Upstream `resize_max_res`: the longest side becomes `res`, sides truncated (in its float arithmetic)."""
    f = min(res / w, res / h)
    new_h, new_w = int(h * f), int(w * f)
    if not (new_h and new_w):
        msg = f"extreme aspect ratio of the input image: {w} x {h}"
        raise ValueError(msg)
    return new_h, new_w


def prepare(image: torch.Tensor, res: int) -> torch.Tensor:
    """`[B, 3, H, W]` in `[0, 1]` -> the network input in `[-1, 1]` (not padded: the VAE floors odd sizes)."""
    x = image * 2.0 - 1.0
    if res > 0:
        x = F.interpolate(x, network_size(*image.shape[-2:], res), mode="bilinear", antialias=True)
    return x


def finish(n: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """Decoded `[B, 3, h, w]` -> unit normals `[B, H, W, 3]` in the camera frame (float32)."""
    n = (n.float() / 2 + 0.5).clamp(0.0, 1.0)  # upstream's image postprocessing
    if tuple(n.shape[-2:]) != tuple(size):
        n = F.interpolate(n, size, mode="nearest-exact")  # upstream maps "nearest" to NEAREST_EXACT
    n = n * 2.0 - 1.0
    n = (
        n
        / torch.linalg.vector_norm(n, dim=1, keepdim=True).clamp(min=1e-6)
        * device_tensor(_CAMERA, device=n.device, dtype=n.dtype)[:, None, None]
    )
    return n.permute(0, 2, 3, 1)


def _net(ctx: Context) -> SD2Net:
    from fastforks.shared.sd2 import load_net  # noqa: PLC0415 - torch

    return load_net(ctx, cin=8 if ctx.params.generative else 4, class_embed=len(TASK))


def infer(net: SD2Net, image: torch.Tensor, params: Params, noise: Noise) -> torch.Tensor:
    """The pipeline on one image (the plain modules, in the dtype of `net`)."""
    from fastforks.shared.sd2.net.vae import sample  # noqa: PLC0415 - torch

    dtype = net.empty_text.dtype
    moments = net.vae.encode_moments(prepare(image, params.long_side).to(dtype))
    (eps,) = noise(torch.Size((moments.shape[0], moments.shape[1] // 2, *moments.shape[2:])), moments.device, dtype)
    rgb = sample(moments, eps) * LATENT_SCALE
    x = torch.cat([rgb, eps], dim=1) if params.generative else rgb
    ctx = net.empty_text.to(dtype).expand(rgb.shape[0], -1, -1)
    labels = device_tensor([TASK], device=rgb.device, dtype=dtype).expand(rgb.shape[0], -1)
    pred = net.unet(x, device_tensor(TIMESTEP, device=rgb.device), ctx, labels)
    return finish(net.vae.decode(pred / LATENT_SCALE), image.shape[-2:])


class Portable(DiffusionStage, Runner):
    """Plain PyTorch (SDPA attention): float32, or float16 weights and activations."""

    dtypes = ("float32", "float16")
    batch = 1  # the seeded noise is per image
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        from fastforks.shared.sd2 import Noise  # noqa: PLC0415 - torch

        self.net = _net(ctx)
        self.dtype = torch.float16 if ctx.dtype == "float16" else torch.float32
        self.net.to(self.dtype)
        self.noise = Noise(ctx.params.seed)

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        return infer(self.net, image, self.ctx.params, self.noise)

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
    """float16 channels-last, cuDNN fp16-accumulate convs, constants of the prompt, timestep and task computed once."""

    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network, convert it and precompute the constants."""
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - torch
        from fastforks.shared.sd2 import Noise  # noqa: PLC0415
        from fastforks.shared.sd2.net.fast import Fast  # noqa: PLC0415
        from fastforks.shared.sd2.net.vae import sample  # noqa: PLC0415

        self._sample = sample
        cudnn_hacc.load(ctx.device)
        self.net = _net(ctx).half().to(memory_format=torch.channels_last)
        with torch.inference_mode():
            labels = torch.tensor([TASK], device=ctx.device)
            self.fast = Fast(self.net.unet, self.net.empty_text.half(), [TIMESTEP], labels)
            self.fast.release_constant_projections()
        self.noise = Noise(ctx.params.seed)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Surface normals of one image."""
        return {"normals": self._net(image)}

    def _forward_crop(self, image: torch.Tensor) -> torch.Tensor:
        p, f = self.ctx.params, self.fast
        moments = f.encode_moments(self.net.vae, prepare(image, p.long_side).half())
        (eps,) = self.noise(
            torch.Size((moments.shape[0], moments.shape[1] // 2, *moments.shape[2:])), moments.device, torch.half
        )
        rgb = self._sample(moments, eps) * LATENT_SCALE
        pred = f.unet_forward(torch.cat([rgb, eps], dim=1) if p.generative else rgb, TIMESTEP)
        return finish(f.decode(self.net.vae, pred / LATENT_SCALE), image.shape[-2:])


@lru_cache(maxsize=16)
def _nearest_exact(n_in: int, n_out: int) -> np.ndarray:
    """Source indices of `F.interpolate(mode="nearest-exact")` along one axis (float32 arithmetic as torch)."""
    f = np.float32
    return np.minimum(np.floor((np.arange(n_out, dtype=f) + f(0.5)) * f(n_in / n_out)).astype(np.int64), n_in - 1)


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the hand-written SD2 UNet (class labels) and VAE (`fastforks.shared.sd2.mlx_net`).

    NumPy in and out (`arrays`). One UNet call; the noise comes from the host (NumPy float32, equal to the CPU
    generator's up to the last bit of `log` / `cos`). The antialiased resize is an MLX matrix product.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = 1  # the seeded noise is per image
    Params = Params
    cache_mb = 128  # as marigold

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared.sd2 import mlx_net  # noqa: PLC0415

        self.unet, self.vae = mlx_net.load(ctx, EMPTY_PROMPT)
        self.labels = np.asarray([TASK], np.float32)
        self.noise: tuple[tuple[int, ...], np.ndarray] | None = None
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
        moments = self.vae.encode_moments(x.transpose(0, 2, 3, 1).astype(dt)).astype(mx.float32)
        c = moments.shape[-1] // 2
        shape = (moments.shape[0], c, moments.shape[1], moments.shape[2])  # NCHW, as torch draws it
        if self.noise is None or self.noise[0] != shape:
            (eps0,) = mlx_net.randn(shape, p.seed)
            self.noise = (shape, eps0.transpose(0, 2, 3, 1))
        eps = mx.array(self.noise[1])
        rgb = moments[..., :c] + mx.exp(0.5 * mx.clip(moments[..., c:], -30.0, 20.0)) * eps
        rgb = rgb * LATENT_SCALE
        x = mx.concatenate([rgb, eps], axis=-1) if p.generative else rgb
        pred = self.unet(x.astype(dt), TIMESTEP, self.labels)
        n = mx.clip(self.vae.decode((pred / LATENT_SCALE).astype(dt)).astype(mx.float32) / 2 + 0.5, 0.0, 1.0)
        if tuple(n.shape[1:3]) != size:
            n = n[:, mx.array(_nearest_exact(n.shape[1], size[0]))][:, :, mx.array(_nearest_exact(n.shape[2], size[1]))]
        n = n * 2.0 - 1.0
        n = n / mx.maximum(mx.sqrt(mx.sum(n * n, axis=-1, keepdims=True)), 1e-6) * mx.array(_CAMERA)
        mx.eval(n)
        return {"normals": np.asarray(n)}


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
            Portable, attrs=("net.unet",), methods=("net.vae.encode_moments", "net.vae.decode"), cache_mb=1024
        )
        return {"portable_mlx": port, "kernels_mlx": port}
    raise AttributeError(name)
