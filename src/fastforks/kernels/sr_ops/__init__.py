"""Inference epilogues for dense, compact and parameter-free-attention super-resolution networks."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "bias_activation": "pppiil",
    "bias_activation8": "pppiil",
    "bias_activation_store8": "pppiil",
    "scaled_residual": "ppl",
    "span_gate": "ppl",
    "shuffle_residual": "pppiiiil",
    "deconv_gather8": "ppppiiiil",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_CL = torch.channels_last


def _features(x: torch.Tensor) -> bool:
    return x.ndim == 4 and x.dtype == torch.float16 and x.is_cuda and x.is_contiguous(memory_format=_CL)  # noqa: PLR2004


def bias_activation(x: torch.Tensor, bias: torch.Tensor, prelu: torch.Tensor | None = None) -> torch.Tensor:
    """Add the bias and apply per-channel PReLU or a 0.2 LeakyReLU in place in an NHWC channel slice."""
    n, c, h, w = x.shape
    pitch = x.stride(3)
    if (
        x.dtype != torch.float16
        or not x.is_cuda
        or x.stride(1) != 1
        or pitch < c
        or (h > 1 and x.stride(2) != w * pitch)
        or (n > 1 and x.stride(0) != h * w * pitch)
        or any(
            t.shape != (c,) or t.dtype != x.dtype or t.device != x.device or not t.is_contiguous()
            for t in (bias, prelu)
            if t is not None
        )
    ):
        msg = "Expected fp16 NHWC channel slices and matching contiguous bias/PReLU vectors"
        raise ValueError(msg)
    lib = load(x.device)
    if c % 8 == 0 and pitch % 8 == 0 and all(t is None or t.data_ptr() % 16 == 0 for t in (x, bias, prelu)):
        lib.launch("bias_activation8", *linear(x.numel() // 8), x, bias, prelu, c, pitch, x.numel() // 8)
        return x
    lib.launch("bias_activation", *linear(x.numel()), x, bias, prelu, c, pitch, x.numel())
    return x


def residual(branch: torch.Tensor, skip: torch.Tensor, *, attention: bool = False) -> torch.Tensor:
    """Write the dense scaled residual or SPAN's gated residual directly into its completed convolution branch."""
    if not (_features(branch) and _features(skip) and branch.shape == skip.shape and branch.device == skip.device):
        msg = "Expected matching channels-last fp16 residual tensors"
        raise ValueError(msg)
    kernel = "span_gate" if attention else "scaled_residual"
    load(branch.device).launch(kernel, *linear(branch.numel()), branch, skip, branch.numel())
    return branch


def shuffle_residual(low: torch.Tensor, skip: torch.Tensor, scale: int) -> torch.Tensor:
    """Pixel-shuffle a low-resolution prediction and add its nearest-neighbour RGB residual in one write."""
    b, c, h, w = skip.shape
    if (
        scale < 1
        or low.shape != (b, c * scale**2, h, w)
        or not (_features(low) and _features(skip))
        or skip.device != low.device
    ):
        msg = "Expected compatible channels-last fp16 packed prediction and low-resolution image"
        raise ValueError(msg)
    out = torch.empty((b, c, h * scale, w * scale), device=low.device, dtype=low.dtype, memory_format=_CL)
    load(low.device).launch("shuffle_residual", *linear(out.numel()), low, skip, out, h, w, c, scale, out.numel())
    return out


def bias_leaky_store(src: torch.Tensor, dst: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """`dst = leaky_relu(src + bias, 0.2)`: contiguous NHWC fp16 `src` into a channel slice `dst` of a packed buffer."""
    n, c, h, w = src.shape
    pitch = dst.stride(3)
    if (
        not src.is_contiguous(memory_format=_CL)
        or src.dtype != torch.float16
        or dst.shape != src.shape
        or dst.stride(1) != 1
        or c % 8
        or pitch % 8
        or (h > 1 and dst.stride(2) != w * pitch)
        or (n > 1 and dst.stride(0) != h * w * pitch)
        or any(t.data_ptr() % 16 for t in (src, dst, bias))
        or bias.shape != (c,)
        or bias.dtype != src.dtype
        or not bias.is_contiguous()
    ):
        msg = "Expected a contiguous fp16 NHWC source, an aligned channel slice and an fp16 bias"
        raise ValueError(msg)
    count = src.numel() // 8
    load(src.device).launch("bias_activation_store8", *linear(count), src, dst, bias, c, pitch, count)
    return dst


def deconv_gather(
    z: torch.Tensor, bias: torch.Tensor | None = None, prelu: torch.Tensor | None = None, *, leaky: bool = False
) -> torch.Tensor:
    """The stride-2 4x4 padding-1 transposed conv's output from its parity conv `z` (`shared.up_deconv.parity_weight`).

    `z` is the channels-last `[N, 4K, H + 1, W + 1]` result of the 2x2 conv (padding 1) with the parity weight; returns
    the channels-last `[N, K, 2H, 2W]` map with the bias added and PReLU (`prelu`) or LeakyReLU 0.2 (`leaky`) applied,
    in one pass (the arithmetic of `bias_activation`).
    """
    n, k4, h1, w1 = z.shape
    k = k4 // 4
    if (
        not _features(z)
        or k4 % 32
        or z.data_ptr() % 16
        or h1 < 2  # noqa: PLR2004 - at least one input row
        or w1 < 2  # noqa: PLR2004
        or (prelu is not None and leaky)
        or any(
            t.shape != (k,) or t.dtype != z.dtype or t.device != z.device or not t.is_contiguous() or t.data_ptr() % 16
            for t in (bias, prelu)
            if t is not None
        )
    ):
        msg = "Expected a channels-last fp16 parity conv output (4K channels, K % 8 == 0) and aligned K-vectors"
        raise ValueError(msg)
    h, w = h1 - 1, w1 - 1
    y = torch.empty((n, k, 2 * h, 2 * w), device=z.device, dtype=z.dtype, memory_format=_CL)
    act = 1 if prelu is not None else 2 if leaky else 0
    count = y.numel() // 8
    load(z.device).launch("deconv_gather8", *linear(count), z, y, bias, prelu, act, h, w, k, count)
    return y
