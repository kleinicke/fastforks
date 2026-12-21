"""BiRefNet's full-resolution detail branch in one kernel.

The decoder's last image block (`ipt_blk1`: conv 3 -> M 3x3, conv M -> C 3x3, zero padding 1, nothing between) and
the final 1x1 projection's C -> 1 part are linear. `fold_detail` composes them in float64 into 243 weights, 9 border
terms and a bias; `detail_head` evaluates the composition per pixel (float32 sums of the fp16 image, the image and
conv1's output zero outside, as the convs pad) and adds it to the resized head of the rest of the projection. The
three convs and their M- and C-channel maps (1080p, 1024 x 1024 net input: 64 and 48 channels, run in row strips)
become one read of the 3-channel image.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {"detail_head": "pllllppii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
WEIGHTS = 9 * 27 + 9 + 1
_TX, _TY = 32, 8


def fold_detail(
    conv1: torch.nn.Conv2d, conv2: torch.nn.Conv2d, proj_w: torch.Tensor, proj_b: torch.Tensor | None
) -> torch.Tensor:
    """The float32 weights of `proj(conv2(conv1(x)))` for `detail_head` (folded in float64; CPU tensors).

    `conv1`: 3 -> M 3x3, `conv2`: M -> C 3x3, both stride 1, padding 1, dilation 1, groups 1, with biases;
    `proj_w`: `[1, C, 1, 1]`, `proj_b`: `[1]` or None.

    Raises:
        ValueError: Other geometries.
    """
    for conv, cin in ((conv1, 3), (conv2, conv1.out_channels)):
        if (
            conv.in_channels != cin
            or tuple(conv.kernel_size) != (3, 3)
            or tuple(conv.stride) != (1, 1)
            or tuple(conv.padding) != (1, 1)
            or tuple(conv.dilation) != (1, 1)
            or conv.groups != 1
            or conv.bias is None
        ):
            msg = f"birefnet_ops: needs 3 -> M -> C 3x3 convs with padding 1 and biases, got {conv}"
            raise ValueError(msg)
    if tuple(proj_w.shape) != (1, conv2.out_channels, 1, 1):
        msg = f"birefnet_ops: the projection must be [1, {conv2.out_channels}, 1, 1], got {tuple(proj_w.shape)}"
        raise ValueError(msg)

    def f64(t: torch.Tensor | None) -> torch.Tensor:
        return cast("torch.Tensor", t).detach().to(device="cpu", dtype=torch.float64)  # biases: checked above

    w1, b1, w2, b2 = f64(conv1.weight), f64(conv1.bias), f64(conv2.weight), f64(conv2.bias)
    wp = f64(proj_w)[0, :, 0, 0]
    wf = torch.einsum("o,omyx->myx", wp, w2)  # the projection folded into conv2: [M, 3, 3]
    w = torch.einsum("myx,mcij->yxcij", wf, w1).reshape(9, 27)  # [d][c, ey, ex]
    b = torch.einsum("myx,m->yx", wf, b1).reshape(9)  # conv1's bias, where conv1's output is inside the image
    b0 = wp @ b2 + (0.0 if proj_b is None else f64(proj_b).reshape(()))
    return torch.cat((w.flatten(), b, b0.reshape(1))).float()


def detail_head(x: torch.Tensor, out: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """`out += proj(conv2(conv1(x)))` with `weights` from `fold_detail`; returns `out`.

    `x`: fp16 CUDA `[N, 3, H, W]`, any strides; `out`: contiguous float32 `[N, 1, H, W]`; `weights`: contiguous float32
    `[WEIGHTS]`; all on one device.

    Raises:
        ValueError: Other layouts.
    """
    n, c, h, w = x.shape
    if (
        c != 3  # noqa: PLR2004 - an image
        or x.dtype != torch.float16
        or not x.is_cuda
        or out.dtype != torch.float32
        or tuple(out.shape) != (n, 1, h, w)
        or not out.is_contiguous()
        or weights.dtype != torch.float32
        or weights.numel() != WEIGHTS
        or not weights.is_contiguous()
        or not x.device == out.device == weights.device
        or n > 65535  # noqa: PLR2004 - grid z
    ):
        msg = (
            f"birefnet_ops.detail_head: needs fp16 CUDA [N, 3, H, W], contiguous float32 [N, 1, H, W] out and "
            f"[{WEIGHTS}] float32 weights on one device; got x {tuple(x.shape)} {x.dtype}, out {tuple(out.shape)} "
            f"{out.dtype}, weights {tuple(weights.shape)} {weights.dtype}"
        )
        raise ValueError(msg)
    if out.numel():
        load(x.device).launch(
            "detail_head", (-(-w // _TX), -(-h // _TY), n), (_TX, _TY, 1), x, *x.stride(), weights, out, h, w
        )
    return out
