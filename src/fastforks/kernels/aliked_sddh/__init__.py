"""ALIKED's SDDH descriptor sampling from the four feature levels in two kernels (LightGlue's ALIKED).

`fastforks.shared.aliked.lazy` evaluates the normalized 128-channel descriptor map only at the pixels SDDH reads. In
PyTorch that is a gather of the fine level, three `grid_sample`s of the coarse levels, a concatenation and a norm for
the 3 x 3 patches and again for the four corners of each of the 16 deformable samples: about 2.1 ms per image for
2048 keypoints. `patches` and `samples` read the channels-last levels directly (vector loads of 16 channels per thread),
upsample the coarse levels at the pixel (`align_corners`), normalize per pixel and write the patches `[N, 128, 3, 3]`
and the bilinearly interpolated samples (zero padding, as `grid_sample`) `[N, M, 128]` in float32: rows, so SDDH's
1 x 1 `sf_conv` and its aggregation are two plain float32 GEMMs.

Plain float32 arithmetic: close to the PyTorch path, not its bits (other summation order).
"""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "aliked_sddh_patch_h": "ppppiiiiiipip",
    "aliked_sddh_patch_f": "ppppiiiiiipip",
    "aliked_sddh_sample_h": "ppppiiiiiippiifp",
    "aliked_sddh_sample_f": "ppppiiiiiippiifp",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
BLOCK = (32, 8, 1)  # 32 points x 8 groups of 16 channels
PATCH = 3  # SDDH kernel_size
_SCALES = (1, 2, 8, 32)  # the levels' strides


def prepare(levels: list[torch.Tensor]) -> list[torch.Tensor]:
    """The four ALIKED feature levels `[B, 32, H / s, W / s]` (s = 1, 2, 8, 32) as the kernels read them.

    Channels last in one dtype (float16, else float32); the model's levels already are, so nothing is copied.
    """
    if len(levels) != len(_SCALES):
        msg = "aliked_sddh: the four ALIKED feature levels"
        raise ValueError(msg)
    b, _, hp, wp = levels[0].shape
    if any(x.shape != (b, 32, hp // s, wp // s) for x, s in zip(levels, _SCALES, strict=True)) or hp % 32 or wp % 32:
        msg = "aliked_sddh: levels [B, 32, H / s, W / s] for s = 1, 2, 8, 32, H and W multiples of 32"
        raise ValueError(msg)
    dtype = torch.float16 if all(x.dtype == torch.float16 for x in levels) else torch.float32
    out = []
    for x in levels:
        y = x.to(dtype)
        if not y.is_contiguous(memory_format=torch.channels_last) or y.data_ptr() % 16:
            y = y.clone(memory_format=torch.channels_last)
        out.append(y)
    return out


def _args(
    levels: list[torch.Tensor], ib: int, offset: tuple[int, int], size: tuple[int, int], kpts_wh: torch.Tensor
) -> tuple[str, tuple]:
    fine = levels[0]
    hp, wp = fine.shape[-2:]
    (top, left), (h, w) = offset, size
    if not (h > PATCH and w > PATCH and 0 <= top <= hp - h and 0 <= left <= wp - w):
        msg = "aliked_sddh: an image of more than 3 x 3 pixels inside the padded levels"
        raise ValueError(msg)
    suffix = "h" if fine.dtype == torch.float16 else "f"
    return suffix, (*(x[ib] for x in levels), hp, wp, top, left, h, w, kpts_wh.float().contiguous())


def patches(
    levels: list[torch.Tensor], ib: int, offset: tuple[int, int], size: tuple[int, int], kpts_wh: torch.Tensor
) -> torch.Tensor:
    """The 3 x 3 patches `[N, 128, 3, 3]` of the normalized map of image `ib` around the keypoints (`get_patches`).

    `levels`: `prepare`'s; `offset`: (top, left) of the `size` (h, w) image in the padded levels; `kpts_wh`: `[N, 2]`
    keypoints in pixels (x, y).
    """
    suffix, args = _args(levels, ib, offset, size, kpts_wh)
    n = len(kpts_wh)
    out = torch.empty(n, 128, PATCH, PATCH, device=kpts_wh.device)
    if n:
        grid = (-(-n * PATCH * PATCH // BLOCK[0]), 1, 1)
        load(kpts_wh.device).launch(f"aliked_sddh_patch_{suffix}", grid, BLOCK, *args, n, out)
    return out


def samples(  # noqa: PLR0913, PLR0917 - the levels, the image's place, the keypoints and their offsets
    levels: list[torch.Tensor],
    ib: int,
    offset: tuple[int, int],
    size: tuple[int, int],
    kpts_wh: torch.Tensor,
    offsets: torch.Tensor,
    max_offset: float,
) -> torch.Tensor:
    """The normalized map of image `ib` sampled at the keypoints plus their offsets: `[N, M, 128]`.

    `offsets`: SDDH's `offset_conv` output `[N, 2 M, ...]` (x offsets first), clamped to +-`max_offset` here; bilinear
    with zero padding outside the image (`grid_sample`, `align_corners`). Other arguments as `patches`.
    """
    suffix, args = _args(levels, ib, offset, size, kpts_wh)
    n = len(kpts_wh)
    off = offsets.reshape(n, -1).float().contiguous()
    m = off.shape[1] // 2
    out = torch.empty(n, m, 128, device=kpts_wh.device)
    if n and m:
        grid = (-(-n * m // BLOCK[0]), 1, 1)
        load(kpts_wh.device).launch(f"aliked_sddh_sample_{suffix}", grid, BLOCK, *args, off, n, m, max_offset, out)
    return out
