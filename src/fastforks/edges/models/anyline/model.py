"""AnyLine runners: weights -> network and the portable forward pass.

Inference as controlnet_aux's `AnylineDetector` with the float blend of TheMistoAI/ComfyUI-Anyline, all at the detect
size (`edges._runner.to_detect`, 0..255 floats), then resized to the input size (bilinear):

- base: MTEED's four outputs bilinear to the detect size, the sigmoid of their mean, `safe_step(edge, 2)`;
- line art: `min_c(gaussian(x, sigma 2) - x)` (OpenCV's 17-tap kernel, reflect-101 border) clipped to [0, 255], divided
  by `max(16, median of the values > 3)` per image, times 127, truncated to uint8 levels; 4-connected specks of fewer
  than 12 pixels removed (upstream: `remove_small_objects(min_size=36, connectivity=1)` on the 3-channel copy);
- out: `1 - (1 - top) * (1 - base)` where the line art `top` is drawn, else `base`.

`portable`: upstream's modules in plain PyTorch, fp32 or fp16; the line art in float32. On Apple MLX both modes are
`mlx.py` (NumPy arrays, no torch): MTEED in `mlx.core` operations, the line art in Metal kernels.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._core.tracing import in_onnx_export
from fastforks._core.upload import to_device
from fastforks.edges._runner import Forward, Runner, safe_step, to_detect, to_detect_cuda, to_input
from fastforks.kernels import cv_resample, edge_components
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import TunableImageStage
from fastforks.shared.quantile import kth_smallest
from fastforks.shared.teed import TED, edge_map
from fastforks.shared.teed.fused import FusedTED
from fastforks.shared.teed.net.Fsmish import smish as smish_fn
from fastforks.shared.teed.net.ted import DoubleFusion

from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.edges._runner import Context

SIGMA = 2.0  # fixed: upstream hard-codes guassian_sigma
TAPS = 17  # fixed: OpenCV's float32 kernel size for SIGMA: round(sigma * 4 * 2 + 1) | 1
THRESHOLD = 3  # fixed: upstream hard-codes intensity_threshold
_MAX_GRID_Y = 65535  # fixed: CUDA grid y limit; cv_resample.blur_minus_min launches one block row per image row
_INF_BITS = 0x7F800000  # fixed: float32 infinity
MIN_PIXELS = 12  # fixed: upstream remove_small_objects(min_size=36) on 3 identical channels with connectivity 1


def _taps(device: torch.device) -> torch.Tensor:
    """The 17 float32 weights of OpenCV's Gaussian kernel for SIGMA on `device`."""
    t = torch.arange(TAPS, dtype=torch.float64) - TAPS // 2  # float64 on the CPU: MPS has none
    k = torch.exp(-(t**2) / (2 * SIGMA**2))
    return to_device((k / k.sum()).float(), device)


def gaussian_blur(x: torch.Tensor) -> torch.Tensor:
    """OpenCV `GaussianBlur(x, (0, 0), 2.0)` of `[B, C, H, W]` float32 (separable, reflect-101 border)."""
    k = _taps(x.device)
    c, p = x.shape[1], TAPS // 2
    x = F.conv2d(F.pad(x, (p, p, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).expand(c, 1, 1, TAPS), groups=c)
    return F.conv2d(F.pad(x, (0, 0, p, p), mode="reflect"), k.view(1, 1, -1, 1).expand(c, 1, TAPS, 1), groups=c)


def _middle_above(v: torch.Tensor, threshold: float, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """The `lo`-th plus the `hi`-th (`lo` or `lo + 1`) smallest value above `threshold` >= 0 of float32 `[N]`, no sort.

    Non-negative floats sort as their bits do: a histogram of the high bits finds the bucket, one of the low 12 bits in
    it the value; the next one is the same or the smallest above it.
    """
    first = int(np.float32(threshold).view(np.int32)) + 1
    buckets, low = (_INF_BITS - first >> 12) + 1, 1 << 12
    bits = v.view(torch.int32) - first
    ends = torch.histc((bits >> 12).float(), buckets, 0, buckets).long().cumsum(0)  # negative (below): not counted
    bucket = torch.searchsorted(ends, lo, right=True).clamp_(max=buckets - 1)
    start = bucket << 12
    before = torch.where(bucket > 0, ends[(bucket - 1).clamp_(min=0)], 0)
    inside = before + torch.histc((bits - start).float(), low, 0, low).long().cumsum(0)
    at = torch.searchsorted(inside, lo, right=True).clamp_(max=low - 1)
    value = (start + at + first).int().view(torch.float32)
    above = torch.where(v > value, v, math.inf).amin()
    return value + torch.where(inside[at] > hi, value, above)


def median_above(v: torch.Tensor, threshold: float) -> torch.Tensor:
    """Numpy `median(v[v > threshold])` per row of `[B, N]` (the mean of the two middle values); NaN if none."""
    valid = v > threshold
    n = valid.sum(-1, keepdim=True)
    lo, hi = ((n - 1).clamp(min=0) // 2), (n // 2).clamp(max=v.shape[-1] - 1)
    if torch.compiler.is_exporting():
        a = kth_smallest(v, lo[:, 0], valid)
        b = kth_smallest(v, hi[:, 0], valid)
        med = (a + b) / 2
    elif v.is_cuda and v.dtype == torch.float32 and threshold >= 0 and not torch.compiler.is_compiling():
        med = torch.cat([_middle_above(*row) for row in zip(v, [threshold] * len(v), lo, hi, strict=True)]) / 2
    else:
        s = torch.where(valid, v, math.inf).sort(-1).values
        med = (s.gather(-1, lo) + s.gather(-1, hi))[:, 0] / 2
    return torch.where(n[:, 0] > 0, med, math.nan)


def _shifted(t: torch.Tensor, fill: int) -> list[torch.Tensor]:
    """The 4 neighbours of every pixel of `[B, H, W]` (`fill` outside)."""
    p = F.pad(t, (1, 1, 1, 1), value=fill)
    return [p[:, :-2, 1:-1], p[:, 2:, 1:-1], p[:, 1:-1, :-2], p[:, 1:-1, 2:]]


def remove_small(fg: torch.Tensor, min_pixels: int = MIN_PIXELS) -> torch.Tensor:
    """`fg` `[B, H, W]` bool without its 4-connected components of fewer than `min_pixels` pixels.

    skimage `remove_small_objects`, exact: after `min_pixels - 1` min-label propagation steps every small component
    carries a single label (its diameter is at most `min_pixels - 1`); a label group with no differently labelled
    neighbour is a whole component, so its size is that component's.
    """
    n = fg.numel()
    label = torch.where(fg, torch.arange(n, device=fg.device).view(fg.shape), n)
    if torch.compiler.is_compiling():
        for _ in range(min_pixels - 1):
            label = torch.where(fg, torch.minimum(label, torch.stack(_shifted(label, n)).amin(0)), n)
    else:
        background = ~fg
        for _ in range(min_pixels - 1):
            # Padding snapshots the previous labels, so the running minimum can reuse the label buffer.
            for nb in _shifted(label, n):
                torch.minimum(label, nb, out=label)
            label.masked_fill_(background, n)
    differs = torch.zeros_like(fg)
    for nb in _shifted(label, n):
        differs |= (nb != label) & (nb < n)
    nb = None  # release the view of the padded labels before allocating the scatter workspace
    # Give background pixels distinct indices so their zero updates do not
    # contend on one location when the scatter runs on a GPU.
    li = torch.where(fg, label, torch.arange(n, device=fg.device).view(fg.shape))
    # Fixed-size scatter avoids the data-dependent shapes from boolean indexing
    # and bincount, so the complete portable module can be exported.
    # One marked pixel is enough to keep a label group; weight it by the
    # threshold so one reduction encodes both the size and the open flag.
    weight = fg.long() + (differs & fg).long() * min_pixels
    count = torch.zeros(n, dtype=torch.int64, device=fg.device).scatter_add(0, li.flatten(), weight.flatten())
    return fg & (count[li] >= min_pixels)


def line_art(x: torch.Tensor, *, fused: bool = False) -> torch.Tensor:
    """controlnet_aux `lineart_standard` levels of `[B, 3, h, w]` 0..255 floats with the specks removed, in `[0, 1]`."""
    x = x.float()
    b, c, h, w = x.shape
    if fused and x.is_cuda and b * max(c, 1) * h <= _MAX_GRID_Y and min(h, w) > TAPS // 2:
        # the blur, difference, channel minimum and clamp in two kernels, bit for bit (1080p -> 1280 x 2276 on the
        # Jetson Orin: PyTorch's generic depthwise convs + pads ~21 ms)
        intensity = cv_resample.blur_minus_min(x, _taps(x.device))
    else:
        intensity = (gaussian_blur(x) - x).amin(1).clamp_(0, 255)
    med = median_above(intensity.flatten(1), THRESHOLD).nan_to_num(16).clamp(min=16)
    lin = (intensity / med[:, None, None] * 127).clamp_(0, 255).floor_()
    mask = edge_components.keep_twelve(lin > 0) if fused else remove_small(lin > 0)
    return torch.where(mask, lin / 255, 0)


def anyline(outputs: list[torch.Tensor], x: torch.Tensor, *, fused: bool = False) -> torch.Tensor:
    """MTEED outputs + the detect-size input `x` (0..255) -> the AnyLine map `[B, h, w]` in `[0, 1]`."""
    base = safe_step(edge_map(outputs), 2)
    top = line_art(x, fused=fused)
    return torch.where(top > 0, 1 - (1 - top) * (1 - base), base)


def _activation(x: torch.Tensor) -> torch.Tensor:
    """Apply Smish in the original operation order using one activation buffer."""
    return x.sigmoid().add_(1).log_().tanh_().mul_(x)


def _fuse_heads(
    fusion: DoubleFusion, x: torch.Tensor, act: Callable[[torch.Tensor], torch.Tensor] | None = None
) -> torch.Tensor:
    """Fuse the edge heads with a smaller eager CUDA workspace."""
    if (
        not x.is_cuda
        or x.dtype != torch.float16
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or in_onnx_export()
    ):
        return DoubleFusion.forward(fusion, x)
    # PixelShuffle(1) leaves the spatial and channel order unchanged.
    act = act or _activation
    first = fusion.DWconv1(act(x))
    second = fusion.DWconv2(act(first))
    return (smish_fn if act is _activation else act)(second.add_(first).sum(1, keepdim=True))


class Portable(TunableImageStage[torch.Tensor], Runner):
    """Upstream's network in plain PyTorch, float32 or float16 (NCHW); the line art in float32."""

    fused_components = False
    _max_graph_pixels = 3 * 1024**2  # default 1280-pixel short side at 16:9
    Params = Params
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = TED()
        net.load_state_dict(ctx.state_dict())
        if ctx.device.type == "cuda" and self.dtype == torch.float16:
            override(net.block_cat, _fuse_heads)
        self.net = net.eval().to(ctx.device, self.dtype)
        if ctx.device.type == "cuda" and self.dtype == torch.float16:
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversions; with the fused heads
            # 5-7 % faster from 512 px to 4K, same memory (1080p kernels 35.4 -> 33.1 ms, RTX 5060 Ti, Windows)
            self.net.to(memory_format=torch.channels_last)

    def _detect(self, image: torch.Tensor, resolution: int) -> torch.Tensor:
        return to_detect(image, resolution)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """AnyLine map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        x = self._detect(image, self.ctx.params.short_side)
        return {"edges": to_input(self._net(x), image)}

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return anyline(self.net(x.to(self.dtype)), x, fused=self.fused_components)

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> edges `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["edges"])


class Kernels(Portable):
    """MTEED on the shared fused TED kernels (`shared.teed.fused`), the CUDA detector input, the fused components.

    1080 x 1920 fp16, RTX 5060 Ti: 22.1 -> 13.6 ms (TensorRT 23.7).
    """

    fused_components = True
    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Portable's network on the fused fp16 Smish / head kernels (the same fp16 roundings)."""
        super().__init__(ctx)
        self.fused = (
            FusedTED(self.net, ctx.device) if ctx.device.type == "cuda" and self.dtype == torch.float16 else None
        )

    def _detect(self, image: torch.Tensor, resolution: int) -> torch.Tensor:
        return (to_detect_cuda if self.fused is not None else to_detect)(image, resolution)

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused is None:
            return super()._forward_crop(x)
        if x.shape[-2] % 4 or x.shape[-1] % 4:  # the fused head needs sides multiples of 4
            base = safe_step(edge_map(self.net(x.to(self.dtype).contiguous(memory_format=torch.channels_last))), 2)
        else:
            base = self.fused(x, 2)
        top = line_art(x, fused=True)
        return torch.where(top > 0, 1 - (1 - top) * (1 - base), base)


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable), "kernels_mlx": mlx_wrap.port(Portable)}
