"""Kernels inference path for MonSter++ (general: any input size, no per-size compilation / tuning).

Port of our MonSter-plusplus fork's `cuda-kernels` branch (MonSter++/core/monster_fast.py `prepare_monster` /
`forward_fast` @ 9b8fd95, the stereo-zoo configuration: MONSTER_REMP=fast, FASTBB_VIT=hh-g1), which is the same code as
our MonSter fork's: this runs MonSter's kernels forward / prepare (`fastforks.stereo.models.monster.kernels`, see there)
on MonSter++'s network modules, with the group-wise correlation volume as one `igevpp` kernel (fp32 sums, NDHWC output;
as the fork's `igev` kernel).
"""

from collections.abc import Callable

import torch
from torch import nn

from fastforks._core.kernels import linear
from fastforks.kernels import igevpp
from fastforks.shared.cnn_kernels import CL
from fastforks.stereo.models.monster.kernels import inference as monster

from ..net import submodule
from ..net.submodule import build_gwc_volume_fast


def _gwc_volume(left: torch.Tensor, right: torch.Tensor, maxdisp: int) -> torch.Tensor:
    """build_gwc_volume_fast(left, right, maxdisp, 8) as one `igevpp` kernel: [B, 8, D, H, W] channels-last-3d fp16."""
    b, c, h, w = left.shape
    if c != 96 or left.dtype != torch.float16:
        return build_gwc_volume_fast(left, right, maxdisp, 8, True)
    left, right = left.contiguous(memory_format=CL), right.contiguous(memory_format=CL)
    out = torch.empty((b, 8, maxdisp, h, w), device=left.device, dtype=left.dtype, memory_format=torch.channels_last_3d)
    dchunk = 32
    n = b * ((maxdisp + dchunk - 1) // dchunk) * h * w
    igevpp.load(left.device).launch("gwc_volume96", *linear(n), left, c, right, c, out, b, h, w, maxdisp, dchunk)
    return out


def forward_kernels(
    self: nn.Module, image1: torch.Tensor, image2: torch.Tensor, iters: int = 32, *, encode: Callable | None = None
) -> torch.Tensor:
    """MonSter++ test-mode forward with the kernels; returns the disparity [1, 1, H, W]."""
    return monster.forward_kernels(self, image1, image2, iters, gwc_volume=_gwc_volume, name="MonSter++", encode=encode)


def prepare_kernels(model: nn.Module, device: torch.device) -> None:
    """Load the kernel libraries for `device` and patch `model` (on `device`, eval) for forward_kernels."""
    monster.prepare_kernels(model, device, net_modules=submodule, name="MonSter++")
