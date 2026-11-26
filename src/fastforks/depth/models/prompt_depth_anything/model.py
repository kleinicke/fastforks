"""Prompt Depth Anything runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `PromptDA.forward`: the image is shrunk to at most `max_size` on its longer side with both sides a
multiple of 14 (upstream `load_image`: area interpolation), normalised with the ImageNet mean / std; the depth prompt is
scaled to `[0, 1]` by its own min / max, the sigmoid output is mapped back with them (metres). The result is resampled
to the input size (bilinear).
"""

from __future__ import annotations

import contextlib
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.deferred_init import skipped_init
from fastforks._core.half import pure_half
from fastforks._core.mlx_cast import keep_float32
from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Forward, Runner, scale
from fastforks.kernels.dpt_fused import load as load_dpt_fused
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.cv2_resize import cv2_resize
from fastforks.shared.depth_anything_v2 import fold_layer_scale, use_sdpa_attention

from .fused import FusedViT, PromptFusedHead
from .net import PromptDepthAnything

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks._core.mlx import mx
    from fastforks.depth._runner import Context

PATCH = 14  # fixed: the DINOv2 ViT-*/14 patch; upstream hard-codes it in `load_image`
_CONFIGS = {  # upstream model_configs
    "vits": {"features": 64, "out_channels": [48, 96, 192, 384]},
    "vitl": {"features": 256, "out_channels": [256, 512, 1024, 1024]},
}
_EPS = 1e-6  # fixed: a constant prompt would divide by zero in upstream's min / max scaling


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "vits" or "vitl"
    max_size: int  # longest network side, rounded down to a multiple of 14
    cuda_graphs: bool


def network_size(h: int, w: int, max_size: int) -> tuple[int, int]:
    """Upstream `load_image`: shrink so that the longer side is `max_size // 14 * 14`; each side rounds down to 14."""
    m = max(max_size // PATCH, 1) * PATCH
    s = min(1.0, m / max(h, w))
    return max(int(h * s) // PATCH, 1) * PATCH, max(int(w * s) // PATCH, 1) * PATCH


def _assign_checkpoint(ctx: Context) -> bool:
    """Leave official Linux CUDA weights mapped until the kernels converter reads them."""
    return (
        sys.platform == "linux"
        and ctx.mode == "kernels"
        and ctx.device.type == "cuda"
        and ctx.dtype == "float16"
        and ctx.variant.ref == "prompt-depth-anything-l@1"
        and ctx.user_weights is None
        and ctx.user_state is None
    )


def _net(ctx: Context) -> PromptDepthAnything:
    cfg = _CONFIGS[ctx.params.arch]
    assign = _assign_checkpoint(ctx)
    with skipped_init() if assign else contextlib.nullcontext():
        net = PromptDepthAnything(ctx.params.arch, int(cfg["features"]), list(cfg["out_channels"]))  # ty: ignore[invalid-argument-type]
    sd = ctx.state_dict(key="state_dict", strip="pipeline.")
    sd.pop("_mean", None)  # the runners normalise
    sd.pop("_std", None)
    if assign:
        load_strict(net, sd, f"{ctx.variant.ref} checkpoint", assign=True)
    else:
        net.load_state_dict(sd)
    return net.eval()


def _resize(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Upstream's `cv2.INTER_AREA` when shrinking, bicubic for the odd up-rounding.

    OpenCV's exact box-overlap weights: torch's `area` mode is an adaptive pool, which blurs near-unit scales such as
    480 -> 476 (6 % worse AbsRel on NYUv2).
    """
    if tuple(image.shape[-2:]) == size:
        return image
    if size[0] <= image.shape[-2] and size[1] <= image.shape[-1]:
        return cv2_resize(image, *size, "area", levels=False).to(image.dtype)
    return F.interpolate(image, size, mode="bicubic", align_corners=False)


def _range(prompt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample min and the (non-zero) max - min of a prompt `[B, 1, h, w]`, both `[B, 1, 1, 1]`."""
    lo = prompt.amin((1, 2, 3), keepdim=True)
    return lo, (prompt.amax((1, 2, 3), keepdim=True) - lo).clamp_min(_EPS)


def _restore(d: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Network output `[B, h, w]` -> float32 `[B, H, W]` at the input size."""
    return F.interpolate(d[:, None].float(), size, mode="bilinear", align_corners=False)[:, 0]


class Portable(Runner):
    """Plain PyTorch with fused SDPA attention: float32, or on CUDA the network in fp16 (channels-last convs).

    The fp16 network has no autocast: weights are cast once, the 1-channel output conv runs in fp32 (depth precision).
    """

    dtypes = ("float32", "float16")
    batch = None
    Params = Params
    prompt_depth = "required"

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx).to(ctx.device)
        use_sdpa_attention(self.net)
        fold_layer_scale(self.net)
        if ctx.dtype == "float16":
            pure_half(self.net, fp32=[self.net.depth_head.scratch.output_conv2[2]])
        elif mlx_wrap.twin_dtype() == "float16":  # the twin of a float16 MLX replay: the same conv stays float32
            keep_float32(self.net.depth_head.scratch.output_conv2[2])

    def _run(self, image: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        x = scale(_resize(image, network_size(*image.shape[-2:], self.ctx.params.max_size)), self.ctx.io)
        lo, span = _range(prompt)
        d = self.net(x, (prompt - lo) / span).float() * span[:, 0] + lo[:, 0]
        return _restore(d, image.shape[-2:])

    def __call__(  # ty: ignore[invalid-method-override]
        self,
        image: torch.Tensor,
        _intrinsics: torch.Tensor | None,
        prompt_depth: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Metric depth `[B, H, W]` of a batch and its depth prompts `[B, 1, h, w]`."""
        return {"depth": self._run(image, prompt_depth)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `([B, 3, H, W] in [0, 1], prompt [B, 1, h, w])` -> depth `[B, H, W]`."""
        return Forward(self.net, lambda _net, image, prompt: self._run(image, prompt))


class Kernels(Runner):
    """dpt_fused kernels: fused-epilogue CUTLASS GEMMs / convs (fp16 accumulation), flash attention, NHWC fp16 head.

    The ViT is the Depth Anything V2 one; the head adds the fused prompt branches (`fused.py`). Weights are converted
    on the CPU, so the GPU holds only the fp16 network.
    """

    batch = None
    Params = Params
    prompt_depth = "required"
    _GRAPH_PIXELS = 384 * 576  # fixed: cap both the processed image and prompt (ViT-S)

    def __init__(self, ctx: Context) -> None:
        """Build the network on the CPU, convert it, move it to the device."""
        super().__init__(ctx)
        net = _net(ctx)
        k = load_dpt_fused(ctx.device)
        self.vit = FusedViT(net.pretrained, ctx.device, k, "hh")
        self.head = PromptFusedHead(net.depth_head, ctx.device, k)
        self.layers = net.layers
        self._graphs = SmallShapeGraphs(
            self._predict,
            pixels=self._GRAPH_PIXELS,
            enabled=ctx.params.cuda_graphs and ctx.params.arch == "vits",
            capture_after=2,
            size=self._graph_pixels,
            one_shape=True,
        )

    def _graph_pixels(self, image: torch.Tensor, prompt: torch.Tensor) -> int:
        return max(image.numel() // image.shape[1], prompt.numel())

    def _predict(self, image: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        h, w = image.shape[-2:]
        # The caller has resized the image. The only shape-owned tables read here are the ViT's own.
        feats = self.vit.features(image, (h, w), self.layers)
        return self.head(feats, h // PATCH, w // PATCH, prompt)

    def __call__(  # ty: ignore[invalid-method-override]
        self,
        image: torch.Tensor,
        _intrinsics: torch.Tensor | None,
        prompt_depth: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Metric depth `[B, H, W]` of a batch and its depth prompts `[B, 1, h, w]`."""
        size = network_size(*image.shape[-2:], self.ctx.params.max_size)
        lo, span = _range(prompt_depth)
        with torch.autocast("cuda", enabled=False):
            d = self._graphs(_resize(image, size), (prompt_depth - lo) / span)
        return {"depth": _restore(d * span[:, 0] + lo[:, 0], image.shape[-2:])}

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        self._graphs.release()


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2 ViT, the DPT head and the prompt branches in MLX operations.

    NumPy in and out (`arrays`), no PyTorch network: the image resize (OpenCV's area weights), the prompt's min / max
    scaling and the output resize run in MLX and NumPy. Float32 or fp16 (fp32 output convolution).
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    prompt_depth = "required"
    cache_mb = 128  # swept 128/256/512/1024: warm within 4 % (s) or flat (l), peak 15-30 % lower than at 1024

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared.depth_anything_v2 import mlx_net as dav2  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        def build() -> dict[str, Any]:
            sd = ctx.state_dict(key="state_dict", strip="pipeline.")
            return mlx_net.prepare(sd)

        p32 = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=dav2.fp32)
        self.engine = mlx_net.Engine(p32, ctx.params.arch, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"prompt_depth_anything: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).reshape(1, 3, 1, 1) for v in norm)
        request_cache(self, self.cache_mb)

    def _image(self, image: np.ndarray, size: tuple[int, int]) -> mx.array:
        """`[B, 3, H, W]` float32 in `[0, 1]` -> the normalised network input (`_resize` and `scale`)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        from . import mlx_net  # noqa: PLC0415

        x = mx.array(image)
        mean, std = self.norm
        if size[0] > image.shape[-2] or size[1] > image.shape[-1]:  # the odd up-rounding: bicubic
            return mlx_resize.bicubic(x, size, mean.ravel().tolist(), std.ravel().tolist())
        if tuple(image.shape[-2:]) != size:
            x = mlx_net.area(x, *size)
        return (x - mx.array(mean)) / mx.array(std)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        _intrinsics: np.ndarray | None,
        prompt_depth: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Metric depth `[B, H, W]` of a `[B, 3, H, W]` float32 batch and its depth prompts `[B, 1, h, w]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        x = self._image(image, network_size(*image.shape[-2:], self.ctx.params.max_size))
        lo = prompt_depth.min(axis=(1, 2, 3), keepdims=True)
        span = np.maximum(prompt_depth.max(axis=(1, 2, 3), keepdims=True) - lo, np.float32(_EPS))
        prompt = mx.array(((prompt_depth - lo) / span).transpose(0, 2, 3, 1))
        d = self.engine(x, prompt) * mx.array(span[:, 0]) + mx.array(lo[:, 0])
        d = mlx_net.bilinear(d[..., None], *image.shape[-2:])[..., 0]
        mx.eval(d)
        return {"depth": np.asarray(d)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,
    "kernels_mlx": MlxPortable,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": mlx_wrap.port(Portable),
    "kernels_mlx": mlx_wrap.port(Portable),
}
