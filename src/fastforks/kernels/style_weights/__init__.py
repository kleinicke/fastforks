"""StyleGAN2 filter modulation, demodulation and fp16 channels-last packing; the noise and activation behind a conv."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"style_weights": "pppiiiff", "noise_act": "ppppii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def pack(weight: torch.Tensor, style: torch.Tensor, gain: float, epsilon: float, *, demodulate: bool) -> torch.Tensor:
    """Scale a single face's fp16 OIHW filter in fp32 and store the result directly in cuDNN's channels-last layout."""
    outputs, channels, kh, kw = weight.shape
    if (
        not weight.is_contiguous(memory_format=torch.channels_last)
        or weight.dtype != torch.float16
        or style.dtype != weight.dtype
        or style.device != weight.device
        or style.shape != (1, channels)
        or not style.is_contiguous()
    ):
        msg = "Expected channels-last fp16 filters and a contiguous per-input-channel style for one face"
        raise ValueError(msg)
    out = torch.empty_like(weight, memory_format=torch.channels_last)
    load(weight.device).launch(
        "style_weights",
        (outputs, 1, 1),
        (256, 1, 1),
        weight,
        style,
        out,
        channels,
        channels * kh * kw,
        int(demodulate),
        epsilon,
        gain,
    )
    return out


def noise_act(
    x: torch.Tensor, noise: torch.Tensor, scale: torch.Tensor | None = None, shift: torch.Tensor | None = None
) -> torch.Tensor:
    """`leaky_relu(x + noise, 0.2)` of `[1, C, H, W]` in place; its second half of the channels `* scale + shift`.

    fp16, channels-last, computed in float32; `noise` `[1, 1, H, W]`, `scale` and `shift` `[1, C / 2, H, W]`.
    """
    (n, c, h, w), nhwc = x.shape, torch.channels_last
    maps = [x] if scale is None or shift is None else [x, scale, shift]
    if (
        n != 1
        or c % 16
        or any(m.dtype != torch.float16 or not m.is_contiguous(memory_format=nhwc) for m in (*maps, noise))
        or noise.shape != (1, 1, h, w)
        or any(m.shape != (1, c // 2, h, w) for m in maps[1:])
    ):
        msg = f"noise_act: channels-last fp16 maps of one face expected, C a multiple of 16; got {tuple(x.shape)}"
        raise ValueError(msg)
    count = h * w * c // 8
    launch = load(x.device).launch
    launch("noise_act", (-(-count // 1024), 1, 1), (256, 1, 1), x, noise, scale, shift, c, count)
    return x
