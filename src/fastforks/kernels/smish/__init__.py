"""Fused fp16 Smish for TED, its conv bias epilogues, DoubleFusion head + edge map, and the map's bilinear resize."""

import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "smish_table": "",
    "smish": "ppl",
    "bias_act": "pppppiil",
    "pool_add_smish": "pppppiiiiil",
    "teed_head": "pppppppppiii",
    "bilinear": "ppiiiil",
}
_load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_TILE = 16  # fixed: teed_head's tile (smish.cu)


@functools.cache
def load(device: torch.device):  # noqa: ANN201 - CubinModule
    """The library on `device`, its tanh(log(1 + s)) table filled (once per device)."""
    lib = _load(device)
    lib.launch("smish_table", (5, 1, 1), (256, 1, 1))
    return lib


def _dense(x: torch.Tensor) -> torch.Tensor:
    """`x` itself if it is dense (contiguous or channels-last), else a contiguous copy."""
    if x.is_contiguous() or (x.dim() == 4 and x.is_contiguous(memory_format=torch.channels_last)):  # noqa: PLR2004
        return x
    return x.contiguous()


class Activation(torch.nn.Module):
    """Smish on a dense CUDA fp16 tensor (contiguous or channels-last; the output keeps the layout)."""

    def __init__(self, device: torch.device) -> None:
        """Load the CUDA kernel for the network device."""
        super().__init__()
        self.lib = load(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute x * tanh(log(1 + sigmoid(x))) in one pass."""
        if x.dtype != torch.float16:
            msg = "The fused Smish kernel expects fp16 input"
            raise ValueError(msg)
        if x.device != self.lib.device:
            msg = f"The fused Smish kernel is bound to {self.lib.device}, got input on {x.device}"
            raise ValueError(msg)
        x = _dense(x)
        out = torch.empty_like(x)  # same strides: the kernel maps storage element i to i
        self.lib.launch("smish", *linear(x.numel()), x, out, x.numel())
        return out


class Head(torch.nn.Module):
    """TED's DoubleFusion (`block_cat`) and the edge map of the four outputs in one kernel (fp16 network)."""

    def __init__(self, fusion: torch.nn.Module, device: torch.device) -> None:
        """Keep fp32 copies of the fusion's depthwise convs (3 -> 24 grouped, 24 depthwise, both 3 x 3)."""
        super().__init__()
        self.lib = load(device)
        convs = (fusion.DWconv1, fusion.DWconv2)
        if any(c.weight.shape != (24, 1, 3, 3) or c.bias is None for c in convs) or fusion.DWconv1.groups != 3:  # noqa: PLR2004  # ty: ignore[unresolved-attribute]
            msg = "teed_head expects TEED's DoubleFusion(3, 3)"
            raise ValueError(msg)
        self.params = [t.detach().float().contiguous() for c in convs for t in (c.weight, c.bias)]  # ty: ignore[call-non-callable, unresolved-attribute]

    def forward(self, outputs: list[torch.Tensor], biases: torch.Tensor, safe_steps: int) -> torch.Tensor:
        """TED's first three outputs and their biases -> the edge map after `safe_step`.

        `outputs`: `[B, 1, h, w]` fp16 without their last bias, `biases` `[3]`; returns `[B, h, w]` fp32.
        """
        o = [t.contiguous() for t in outputs]  # one channel: channels-last is already contiguous
        b, _, h, w = o[0].shape
        out = o[0].new_empty((b, h, w), dtype=torch.float32)
        grid = ((w + _TILE - 1) // _TILE, (h + _TILE - 1) // _TILE, b)
        self.lib.launch("teed_head", grid, (_TILE, _TILE, 1), *o, biases, *self.params, out, h, w, safe_steps)
        return out


def _nhwc(x: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous(memory_format=torch.channels_last):
        msg = "expected a channels-last fp16 tensor"
        raise ValueError(msg)
    return x


def bias_act(
    a: torch.Tensor,
    a_bias: torch.Tensor | None,
    b: torch.Tensor | None = None,
    b_bias: torch.Tensor | None = None,
    mode: int = 0,
) -> torch.Tensor:
    """In place on `a` (channels-last fp16 `[B, C, H, W]`): `a + a_bias (+ b + b_bias)`, then an activation.

    Mode 0: as is, 1: smish, 2: * 0.5; every add rounded to fp16 as separate fp16 ops.
    """
    _nhwc(a)
    if b is not None:
        _nhwc(b)
    load(a.device).launch("bias_act", *linear(a.numel()), a, a_bias, b, b_bias, a, a.shape[1], mode, a.numel())
    return a


def pool_add_smish(x: torch.Tensor, side: torch.Tensor, side_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`max_pool2d(x, 3, 2, 1)` and `smish(pooled + side + side_bias)` (in place on `side`), channels-last fp16."""
    _, c, h, w = _nhwc(x).shape
    if c % 8:
        msg = "pool_add_smish expects a multiple of 8 channels"
        raise ValueError(msg)
    oh, ow = side.shape[-2:]
    pooled = torch.empty_like(_nhwc(side))
    load(x.device).launch(
        "pool_add_smish", *linear(side.numel()), x, side, side_bias, pooled, side, h, w, oh, ow, c, side.numel()
    )
    return pooled, side


def bilinear(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """`[B, h0, w0]` fp32 -> `[B, h, w]`: `F.interpolate(x[:, None], (h, w), mode="bilinear")[:, 0]`."""
    x = x.float().contiguous()
    b, ih, iw = x.shape
    out = x.new_empty((b, h, w))
    load(x.device).launch("bilinear", *linear(out.numel()), x, out, ih, iw, h, w, out.numel())
    return out
