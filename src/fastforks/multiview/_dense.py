"""Memory-bounded feature fusion for the VGGT-Omega and LoopMap depth heads."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch


def _residual(unit: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - vendored residual unit
    hidden = unit.conv1(unit.activation(x))
    return unit.conv2(hidden.relu_()).add_(x)


def fuse_pyramid(
    scratch: Any,  # noqa: ANN401 - vendored head layers
    features: list[torch.Tensor],
    interpolate: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """Consume four private scales from coarse to fine and reuse each result for the next residual.

    Both heads have ReLU residual units and a last refinement at unchanged resolution.
    Leave large-tensor interpolation and its frame limit to each model.
    """
    coarse = scratch.layer4_rn(features.pop())
    out = scratch.refinenet4(coarse, size=features[-1].shape[2:])
    del coarse
    for projection, block in (
        (scratch.layer3_rn, scratch.refinenet3),
        (scratch.layer2_rn, scratch.refinenet2),
        (scratch.layer1_rn, scratch.refinenet1),
    ):
        out.add_(_residual(block.resConfUnit1, projection(features.pop())))
        out = _residual(block.resConfUnit2, out)
        if features:
            out = interpolate(out, size=features[-1].shape[2:], mode="bilinear", align_corners=True)
        out = block.out_conv(out)
    return out
