"""DepthFM runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `DepthFM.forward` as `inference.py` calls it: resize the input (the longest side to `long_side`,
or the input size; both sides rounded to multiples of 64; Pillow's 8-bit bilinear, bit-exact, as upstream resizes the
PIL image), map to `[-1, 1]`, encode with the Stable Diffusion 1.5 VAE (posterior mode x 0.18215), noise the latent to
the checkpoint's `noising_step` (cosine schedule), integrate the flow from t = 0 to 1 in `steps` Euler steps with the
UNet conditioned on the image latent (concatenated) and the checkpoint's empty-prompt embedding, decode, average the
three channels and the `ensemble` members, take `exp` and min-max normalise to `[0, 1]`, resize to the input size
(bilinear, antialiased).

Upstream encodes the image once per ensemble member; the latent is the same, so it is encoded once here. The noise is
`torch.randn` `[ensemble, 4, h/8, w/8]` from a CPU generator seeded with `seed` (float32), as `Noise` draws it; upstream
draws `torch.randn_like` on the device. The flow state stays float32 in every mode (upstream: the autocast dtype).
"""

from __future__ import annotations

import itertools
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from fastforks._core.checkpoint import NUMPY_ARRAYS, config_globals
from fastforks._core.lazy import lazy
from fastforks._core.mps import release
from fastforks._core.upload import device_tensor
from fastforks.depth._runner import Runner
from fastforks.shared.sd2 import LATENT_SCALE, old_attention_names

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import torch
    import torch.nn.functional as F

    from fastforks.depth._runner import Context
    from fastforks.shared.sd2 import SD2Net
else:  # an MLX run on a warm cache never imports torch (`MlxPortable`)
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

_MULTIPLE = 64  # fixed: upstream `resize_max_res` rounds both sides to multiples of 64
_DECODE_PIXELS = 2 * 1024 * 1024
_PIL_BITS = 22  # fixed: Pillow `PRECISION_BITS` of the 8-bit resampling (`shared.pil_resize.PIL_BITS`)
_DIFFUSION_STEPS = 1000  # fixed: upstream `q_sample(n_diffusion_timesteps=1000)`
_HEADS = (8, 8, 8, 8)  # fixed: the checkpoint's `ldm_hparams` (num_heads 8 at every level)
_RESNET = {  # fixed: LDM `ResBlock` -> diffusers `ResnetBlock2D` names
    "in_layers.0.": "norm1.",
    "in_layers.2.": "conv1.",
    "emb_layers.1.": "time_emb_proj.",
    "out_layers.0.": "norm2.",
    "out_layers.3.": "conv2.",
    "skip_connection.": "conv_shortcut.",
}


@dataclass(frozen=True)
class Params:
    """Load options."""

    steps: int  # Euler steps of the flow
    ensemble: int  # noise samples averaged
    long_side: int  # longest side of the network input before rounding to 64; 0 = the input size
    seed: int  # initial-noise seed


def _resnet(rest: str) -> str:
    for old, new in _RESNET.items():
        if rest.startswith(old):
            return new + rest.removeprefix(old)
    return rest


def _ldm_key(part: list[str]) -> str:
    head, rest = part[0], _resnet(".".join(part[3:]))
    if head == "input_blocks":
        level, j = divmod(int(part[1]) - 1, 3)
        if j == 2:  # noqa: PLR2004 - the third block of a level is the downsampler
            return f"down_blocks.{level}.downsamplers.0.conv.{part[-1]}"
        return f"down_blocks.{level}.{'resnets' if part[2] == '0' else 'attentions'}.{j}.{rest}"
    if head == "output_blocks":
        level, j = divmod(int(part[1]), 3)
        if part[2] != "0" and part[3] == "conv":  # the upsampler (after the resnet, or after the attention)
            return f"up_blocks.{level}.upsamplers.0.conv.{part[-1]}"
        return f"up_blocks.{level}.{'resnets' if part[2] == '0' else 'attentions'}.{j}.{rest}"
    sub = {"0": "resnets.0", "1": "attentions.0", "2": "resnets.1"}[part[1]]  # middle_block
    return f"mid_block.{sub}.{_resnet('.'.join(part[2:]))}"


def ldm_unet_keys(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """An LDM `openaimodel.UNetModel` state dict (SD2 layout: 4 levels of 2 resnets) -> `UNet2DConditionModel` names."""
    out = {}
    for key, v in sd.items():
        part = key.split(".")
        if part[0] == "time_embed":
            name = f"time_embedding.linear_{1 + int(part[1]) // 2}.{part[2]}"
        elif part[0] == "out":
            name = f"{'conv_norm_out' if part[1] == '0' else 'conv_out'}.{part[2]}"
        elif part[0] == "input_blocks" and part[1] == "0":
            name = f"conv_in.{part[3]}"
        else:
            name = _ldm_key(part)
        out[name] = v
    return out


def build(ctx: Context) -> tuple[SD2Net, float]:
    """The checkpoint's UNet and empty-prompt embedding (file 0) and the VAE (file 1); also sqrt(alpha_bar)."""
    ckpt = cast("dict[str, object]", ctx.state_dict(0, strip="", extra={**NUMPY_ARRAYS, **config_globals()}))
    text = cast("torch.Tensor", ckpt["empty_text_embedding"])
    # Allocate the checkpoint destination directly in inference precision. A float32 skeleton converted to float16
    # on the device left 3.1 GiB in the MPS driver pool for good (5.3 instead of 2.2 GiB after loading).
    dtype = torch.float16 if ctx.mode == "kernels" else ctx.torch_dtype
    from fastforks.shared.sd2 import SD2Net  # noqa: PLC0415 - torch

    with torch.device("meta"):
        net = SD2Net(text.shape[1], heads=_HEADS).to(dtype=dtype)
    net.to_empty(device=ctx.device)
    unet = cast("dict[str, torch.Tensor]", ckpt["state_dict"])
    net.unet.load_state_dict(ldm_unet_keys(unet))
    net.vae.load_state_dict({old_attention_names(k): v for k, v in ctx.state_dict(1, strip="").items()})
    net.empty_text.copy_(text)
    return net.eval(), alpha_bar_of(cast("int", ckpt["noising_step"]))


def network_size(h: int, w: int, res: int) -> tuple[int, int]:
    """Upstream `resize_max_res`: the longest side to `res` (input size for 0; truncated), both rounded to 64."""
    f = min(res / w, res / h) if res > 0 else 1.0
    return max(_MULTIPLE, round(int(h * f) / _MULTIPLE) * _MULTIPLE), max(
        _MULTIPLE, round(int(w * f) / _MULTIPLE) * _MULTIPLE
    )


def prepare(image: torch.Tensor, res: int) -> torch.Tensor:
    """`[1, 3, H, W]` in `[0, 1]` -> network input in `[-1, 1]` (float32)."""
    size = network_size(*image.shape[-2:], res)
    from fastforks.shared.pil_resize import pil_bilinear  # noqa: PLC0415 - torch

    rgb = image.float().mul(255).round_()  # upstream reads 8-bit images
    if size != tuple(image.shape[-2:]):
        rgb = pil_bilinear(rgb, size)
    return rgb / 127.5 - 1.0


def times(steps: int) -> list[float]:
    """The Euler grid of upstream's `odeint(method="euler", step_size=1 / steps)` on [0, 1], end point included."""
    return [k / steps for k in range(steps)] + [1.0]


def finish(d: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """Decoded `[E, 3, h, w]` -> depth `[1, H, W]` in `[0, 1]` (float32)."""
    d = d.float().mean(dim=1, keepdim=True).mean(dim=0, keepdim=True).exp()
    # ONNX's amin/amax lowering needs explicit axes, including for a global reduction.
    axes = (0, 1, 2, 3)
    lo, hi = d.amin(dim=axes), d.amax(dim=axes)
    d = (d - lo) / (hi - lo)
    return F.interpolate(d, size, mode="bilinear", align_corners=False, antialias=True)[:, 0].clip(0, 1)


def _decode_ensemble(decode: Callable[[torch.Tensor], torch.Tensor], latent: torch.Tensor) -> torch.Tensor:
    # The VAE decodes ensemble members independently. Bound the full-resolution activation size in eager runs (CUDA,
    # MPS, and the MLX port, whose latent sits on the CPU): at 1024x1472 four members at once need ~12 GiB of decoder
    # activations. Traced graphs keep one batch.
    capture = torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.compiler.is_exporting()
    if not capture and not torch.is_grad_enabled():
        pixels = 64 * latent.shape[-2] * latent.shape[-1]  # VAE upscales each spatial axis by eight
        batch = max(1, _DECODE_PIXELS // pixels)
        if latent.shape[0] > batch:
            return torch.cat([decode(part) for part in latent.split(batch, dim=0)])
    return decode(latent)


class Portable(Runner):
    """Plain PyTorch (SDPA attention): float32, or float16 weights and activations (upstream's fp16 autocast)."""

    dtypes = ("float32", "float16")
    batch = 1  # the ensemble and its seeded noise are per image
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        from fastforks.shared.sd2 import Noise  # noqa: PLC0415 - torch

        self.net, self.alpha_bar = build(ctx)
        self.dtype = torch.float16 if ctx.dtype == "float16" else torch.float32
        self.net.to(self.dtype)
        self.noise = Noise(ctx.params.seed)

    def _run(self, image: torch.Tensor) -> torch.Tensor:
        p, net, dt = self.ctx.params, self.net, self.dtype
        x = prepare(image, p.long_side).to(dt)
        z = net.vae.encode_mean(x).float() * LATENT_SCALE
        release(z)  # MPS: the next stage cannot reuse this one's cached buffers (5 GiB after the encoder)
        (noise,) = self.noise(torch.Size((p.ensemble, *z.shape[1:])), z.device, torch.float32)
        y = math.sqrt(self.alpha_bar) * z + math.sqrt(1 - self.alpha_bar) * noise
        cond = z.to(dt).expand(p.ensemble, -1, -1, -1)
        text = net.empty_text.to(dt).expand(p.ensemble, -1, -1)
        grid = times(p.steps)
        for t, t1 in itertools.pairwise(grid):
            v = net.unet(torch.cat([y.to(dt), cond], dim=1), device_tensor(t, device=z.device), text)
            y = y + (t1 - t) * v.float()
        release(z)
        decoded = _decode_ensemble(net.vae.decode, (y / LATENT_SCALE).to(dt))
        return finish(decoded, image.shape[-2:])

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Affine-invariant depth of one image."""
        return {"depth": self._run(image)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[1, 3, H, W]` in `[0, 1]` -> depth `[1, H, W]` in `[0, 1]`.

        Call it once eagerly per input size before tracing: the seeded noise is drawn outside the graph (`Noise`).
        """
        from fastforks.depth._runner import Forward  # noqa: PLC0415 - a torch class, made at first use

        return Forward(self.net, lambda _net, image: self._run(image))


def _fast_class() -> type:
    """`Fast` with bounded VAE bands and a fused GroupNorm affine pass at native image resolution."""
    from fastforks.shared.sd2.net.fast import Fast  # noqa: PLC0415 - torch

    class DepthFMFast(Fast):
        vae_tile_bytes = 192 << 20

    return DepthFMFast


class Kernels(Runner):
    """float16 channels-last, cuDNN fp16-accumulate convs, constants of the prompt and the flow times computed once."""

    batch = 1
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network, convert it and precompute the constants."""
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc, group_silu  # noqa: PLC0415 - torch
        from fastforks.shared.sd2 import Noise  # noqa: PLC0415

        cudnn_hacc.load(ctx.device)
        group_silu.load(ctx.device)
        net, self.alpha_bar = build(ctx)
        self.net = net.half().to(memory_format=torch.channels_last)
        self.grid = times(ctx.params.steps)
        # The native allocator can reuse this workspace at full image resolution. The async allocator's peak grew.
        reuse_activation = sys.platform == "linux" and torch.cuda.get_allocator_backend() == "native"
        with torch.inference_mode():
            self.fast = _fast_class()(
                self.net.unet, self.net.empty_text.half(), self.grid[:-1], reuse_resnet_activation=reuse_activation
            )
        self.noise = Noise(ctx.params.seed)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Affine-invariant depth of one image."""
        p, f, grid = self.ctx.params, self.fast, self.grid
        x = prepare(image, p.long_side).half()
        z = f.encode_mean(self.net.vae, x).float() * LATENT_SCALE
        (noise,) = self.noise(torch.Size((p.ensemble, *z.shape[1:])), z.device, torch.float32)
        y = math.sqrt(self.alpha_bar) * z + math.sqrt(1 - self.alpha_bar) * noise
        cond = z.half().expand(p.ensemble, -1, -1, -1)
        for t, t1 in itertools.pairwise(grid):
            y = y + (t1 - t) * f.unet_forward(torch.cat([y.half(), cond], dim=1), t).float()
        decoded = _decode_ensemble(lambda latent: f.decode(self.net.vae, latent), (y / LATENT_SCALE).half())
        return {"depth": finish(decoded, image.shape[-2:])}


@lru_cache(maxsize=16)
def _pil_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Pillow's bilinear `precompute_coeffs` + `normalize_coeffs_8bpc` in NumPy: indices, int weights `[n_out, K]`."""
    scale = n_in / n_out
    fs = max(scale, 1.0)  # the filter widens when downscaling (antialiasing)
    center = (np.arange(n_out, dtype=np.float64) + 0.5) * scale
    lo = np.maximum(np.trunc(center - fs + 0.5), 0)
    n = np.minimum(np.trunc(center + fs + 0.5), n_in) - lo
    t = np.arange(math.ceil(fs) * 2 + 1, dtype=np.float64)[: int(n.max())]  # trailing taps are zero for every output
    w = np.maximum(1 - np.abs((t + lo[:, None] - center[:, None] + 0.5) * (1 / fs)), 0)
    w = np.where(t < n[:, None], w, 0.0)
    w = w / w.sum(1, keepdims=True) * (1 << _PIL_BITS)
    k = np.trunc(w + np.where(w < 0, -0.5, 0.5)).astype(np.int32)  # (int)(k * 2^22 +- 0.5)
    return np.minimum(lo[:, None] + t, n_in - 1).astype(np.int64), k


def pil_bilinear_host(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Pillow `Image.resize(BILINEAR)` of a uint8-valued `[B, C, H, W]` array, bit-exact (`shared.pil_resize` in NumPy).

    Two passes in Pillow's fixed-point arithmetic, each rounded to uint8; vertical first only when the height shrinks
    by more than twice the width's reduction.
    """
    (h, w), (nh, nw) = x.shape[-2:], size
    passes = [(-1, w, nw), (-2, h, nh)]
    if h - nh > max(0, 2 * (w - nw)):
        passes.reverse()
    x = x.astype(np.int32)
    for axis, n_in, n_out in passes:
        if n_in == n_out:
            continue
        idx, k = _pil_taps(n_in, n_out)
        k = k.reshape(*k.shape, *[1] * (-1 - axis)) if axis == -2 else k  # noqa: PLR2004 - the rows pass's width
        acc = np.take(x, idx[:, 0], axis=axis) * k[:, 0] + (1 << (_PIL_BITS - 1))
        for j in range(1, idx.shape[1]):
            acc += np.take(x, idx[:, j], axis=axis) * k[:, j]
        x = np.clip(acc >> _PIL_BITS, 0, 255)
    return x.astype(np.float32)


def alpha_bar_of(noising_step: int) -> float:
    """Upstream `cosine_alpha_bar` at the checkpoint's `noising_step` (a float64 Python computation)."""
    t = noising_step / _DIFFUSION_STEPS
    return 1 / (1 + math.exp(2 * math.log(math.tan(math.pi * t / 2) + 1e-5)))


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the hand-written SD2 UNet and VAE (`fastforks.shared.sd2.mlx_net`).

    NumPy in and out (`arrays`). The Euler steps of the flow and the seeded noise stay on the host (NumPy float32, the
    noise equal to the CPU generator's up to the last bit of `log` / `cos`); the flow state is float32 between the
    UNet calls, one evaluated UNet call per step. The input resize is Pillow's 8-bit bilinear, bit-exact, in NumPy; the
    final antialiased resize is an MLX matrix product. The ensemble is decoded in bounded groups.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = 1  # the ensemble and its seeded noise are per image
    Params = Params
    cache_mb = 128  # as marigold (swept there)

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - needs the mlx extra

        self.unet, self.vae, self.alpha_bar = _load_mlx(ctx)
        self.grid = times(ctx.params.steps)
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
        size = tuple(image.shape[-2:])
        rgb = np.round(image * np.float32(255))  # upstream reads 8-bit images
        target = network_size(*size, p.long_side)
        if target != size:
            rgb = pil_bilinear_host(rgb, target)
        x = (mx.array(rgb) / 127.5 - 1.0).transpose(0, 2, 3, 1).astype(dt)
        z = self.vae.encode_mean(x).astype(mx.float32) * LATENT_SCALE
        mx.eval(z)
        shape = (p.ensemble, z.shape[3], z.shape[1], z.shape[2])  # NCHW, as torch draws it
        if self.noise is None or self.noise[0] != shape:
            (eps,) = mlx_net.randn(shape, p.seed)
            self.noise = (shape, eps.transpose(0, 2, 3, 1))
        a = math.sqrt(self.alpha_bar)
        y = a * z + math.sqrt(1 - self.alpha_bar) * mx.array(self.noise[1])
        cond = mx.broadcast_to(z.astype(dt), (p.ensemble, *z.shape[1:]))
        for t, t1 in itertools.pairwise(self.grid):
            self.unet._bias.clear()  # noqa: SLF001 - the time bias is memoised by int(t): the flow times are fractions
            v = self.unet(mx.concatenate([y.astype(dt), cond], axis=-1), t).astype(mx.float32)
            y = y + (t1 - t) * v
            mx.eval(y)
        latent = (y / LATENT_SCALE).astype(dt)
        group = max(1, _DECODE_PIXELS // (64 * latent.shape[1] * latent.shape[2]))
        parts = []
        for i in range(0, p.ensemble, group):
            d = self.vae.decode(latent[i : i + group]).astype(mx.float32).mean(axis=-1)
            mx.eval(d)
            parts.append(d.sum(axis=0))
        d = mx.exp(sum(parts[1:], parts[0]) / p.ensemble)[None, None]  # [1, 1, h, w]
        d = (d - mx.min(d)) / (mx.max(d) - mx.min(d))
        if tuple(d.shape[-2:]) != size:
            d = mlx_resize.antialias(d, size, "bilinear")
        d = mx.clip(d[:, 0], 0.0, 1.0)
        mx.eval(d)
        return {"depth": np.asarray(d)}


def _load_mlx(ctx: Context) -> tuple[Any, Any, float]:
    """The UNet and VAE in `ctx.dtype` and the checkpoint's noised fraction, converted once (`convert_cached`)."""
    from fastforks._core.mlx import convert_cached, mx  # noqa: PLC0415 - needs the mlx extra
    from fastforks.shared.sd2 import mlx_net  # noqa: PLC0415

    def build() -> tuple[dict[str, Any], dict[str, Any]]:
        ckpt = cast("dict[str, object]", ctx.state_dict(0, strip="", extra={**NUMPY_ARRAYS, **config_globals()}))
        usd = ldm_unet_keys(cast("dict[str, torch.Tensor]", ckpt["state_dict"]))
        arrays = mlx_net.prepare_unet(usd, _HEADS, ckpt["empty_text_embedding"]).arrays
        ucfg = mlx_net.unet_config(usd, _HEADS)
        del usd
        vsd = {old_attention_names(k): v for k, v in ctx.state_dict(1, strip="").items()}
        arrays |= mlx_net.prepare_vae(vsd).arrays
        cfg = {
            "unet": ucfg,
            "vae": mlx_net.vae_config(vsd),
            "alpha_bar": alpha_bar_of(cast("int", ckpt["noising_step"])),
        }
        return arrays, cfg

    conv = convert_cached(
        ctx, f"{mlx_net.LAYOUT}-depthfm-v1", build, dtype=ctx.dtype, sources=(Path(mlx_net.__file__), Path(__file__))
    )
    dtype = mx.float16 if ctx.dtype == "float16" else mx.float32
    unet = mlx_net.Unet(conv.arrays, conv.config["unet"], dtype)
    return unet, mlx_net.Vae(conv.arrays, conv.config["vae"], dtype), conv.config["alpha_bar"]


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
