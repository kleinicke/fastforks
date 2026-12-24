"""EfficientViT-SAM input handling (upstream `EfficientViTSam.transform`) and the encoder in a traceable form.

- input: `SamResize` (PIL bilinear on uint8, longest side `input_size`: 512 for L0-L2, 1024 for XL0 / XL1; skipped
  when the longest side already is `input_size`), normalise, zero-pad bottom-right to a square (`SamPad`). On the CPU
  PIL itself resizes (bit-exact); elsewhere `pil_bilinear` (separable antialiased passes with uint8 rounding in
  between, like PIL).
- encoder: upstream `EfficientViTSamImageEncoder` minus its final `LayerNorm2d` (`Trunk`), with the neck's
  `UpSampleLayer`s (shape-dependent Python) swapped for `Upsample` / identity so `torch.fx` can trace it: the input
  is always the `input_size` square, so which stage already is 64 x 64 is known when the network is built.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._optimize import ops
from fastforks._optimize.graph import attr

from .net.ops import UpSampleLayer

if TYPE_CHECKING:
    from torch import fx

    from .net.sam import EfficientViTSamImageEncoder

EMBED = 64  # fixed: SAM's image embedding is 64 x 64 (the mask decoder's dense positional encoding)
WIDE = 1024  # fixed: linear 1x1 convs from at least this many channels sum exactly (see `wide_points`)


class Upsample(torch.nn.Module):
    """Upstream `UpSampleLayer(size=(64, 64))` as a fixed scale: bicubic in float32, back in the dtype.

    At the encoder's input size the scale gives exactly 64 x 64 (same sampling positions as the fixed size); a scale
    keeps the trunk valid at other sizes, which the BatchNorm-folding probe of `fastforks._optimize` uses.
    """

    def __init__(self, scale: int) -> None:
        """`scale` = 64 / the stage's side at the encoder's input size."""
        super().__init__()
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, C, h, w]` -> `[B, C, scale * h, scale * w]`."""
        return F.interpolate(x.float(), scale_factor=self.scale, mode="bicubic", align_corners=False).to(x.dtype)


class Trunk(torch.nn.Module):
    """Backbone + neck of an upstream image encoder (shared modules): `[B, 3, S, S]` -> `[B, 256, 64, 64]`.

    Without the final `LayerNorm2d`, which the runners apply in float32.
    """

    def __init__(self, enc: EfficientViTSamImageEncoder, input_size: int) -> None:
        """Take `enc`'s modules; swap the neck's `UpSampleLayer`s for their traceable form at `input_size`."""
        super().__init__()
        self.backbone = enc.backbone
        self.neck = enc.neck
        for fid, seq in zip(self.neck.input_keys, self.neck.input_ops, strict=True):
            stride = 2 ** (int(fid.removeprefix("stage")) + 1)  # stage i halves the resolution i + 1 times
            layers = cast("torch.nn.ModuleList", seq.op_list)
            for i, op in enumerate(layers):
                if isinstance(op, UpSampleLayer):
                    side = input_size // stride
                    layers[i] = torch.nn.Identity() if side == EMBED else Upsample(EMBED // side)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The neck's `sam_encoder` output."""
        return self.neck(self.backbone(x))["sam_encoder"]


def tensor_eps(net: torch.nn.Module, device: torch.device) -> int:
    """Each upstream `LiteMLA`'s `eps` (1e-15) as a one-element float32 tensor (same values in PyTorch); how many.

    For the ONNX export: the exporter's optimizer (onnxscript 0.7, no-op rule `x + c` for a scalar `|c| <= 1e-8`)
    drops the scalar `+ eps` of the attention's division, which is then 0 / 0 = NaN wherever a ReLU'd query is all
    zero (onnxruntime and TensorRT alike). It keeps a non-scalar constant.
    """
    n = 0
    for m in net.modules():
        if type(m).__name__ == "LiteMLA" and isinstance(m.eps, float):
            m.eps = torch.full((1,), m.eps, device=device)
            n += 1
    return n


def wide_points(gm: fx.GraphModule, wide: int = WIDE) -> int:
    """Sum the fused linear 1x1 convs from >= `wide` channels exactly (`conv_fused(..., exact=True)`); returns how many.

    These are the projections of the wide MBConv expansions (folded weights up to 150, biases up to 580).
    """
    n = 0
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target is not ops.conv_fused:
            continue
        a: tuple[Any, ...] = node.args
        w = attr(gm, a[1])
        linear = list(a[4]) == [0, 0] and list(a[5]) == [1, 1] and a[6] == 0  # no padding, stride 1, no activation
        if w is None or w.shape[2:] != (1, 1) or w.shape[1] < wide or not linear:
            continue
        node.update_kwarg("exact", True)  # noqa: FBT003 - fx's signature
        n += 1
    gm.recompile()
    return n
