"""fp16 convs whose output channels are not a multiple of 8, zero-padded to one (plain PyTorch, no kernel binary).

cuDNN runs such convs on an indexed fallback plus a layout transform; with channels-last weights padded to a multiple of
8 output channels it picks its NHWC tensor-core kernels, and the extra zero channels are sliced off (a view).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastforks._core.patch import override


def pad_out_channels(module: torch.nn.Module) -> None:
    """Every `Conv2d` in `module` with output channels not a multiple of 8: channels-last weights zero-padded to one.

    The parameters stay views of the padded weights (no second copy, same state dict); convs with a multiple of 8
    output channels are left as they are.
    """
    for m in module.modules():
        if not isinstance(m, torch.nn.Conv2d) or m.out_channels % 8 == 0:
            continue
        k = m.out_channels
        w = F.pad(m.weight.detach(), (0, 0, 0, 0, 0, 0, 0, -k % 8)).contiguous(memory_format=torch.channels_last)
        m.register_buffer("padded_weight", w, persistent=False)
        m.weight = torch.nn.Parameter(w[:k], requires_grad=False)
        if m.bias is not None:
            b = F.pad(m.bias.detach(), (0, -k % 8))
            m.register_buffer("padded_bias", b, persistent=False)
            m.bias = torch.nn.Parameter(b[:k], requires_grad=False)
        override(m, _padded_conv)


def _padded_conv(self: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """The conv on the padded weights, sliced back to its output channels."""
    bias = self.get_buffer("padded_bias") if self.bias is not None else None
    y = self._conv_forward(x, self.get_buffer("padded_weight"), bias)
    return y if y.shape[1] == self.out_channels else y[:, : self.out_channels]
