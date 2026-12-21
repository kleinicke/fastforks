"""ALIKED-n16's full-resolution stem and score head in float32 kernels (FlexGlue's and LightGlue's keypoint detector).

At 768 x 1024 the float32 ALIKED runs block1 (two 3 x 3 convolutions with BatchNorm and SELU on 16 channels), the
first level's projection and the score head at full resolution; about 6 of its 9.5 ms are cuDNN layout transforms,
BatchNorm, SELU and the upsampled sums. `stem` computes block1 from the unpadded image (replicate padding to the padded
size, zero padding of the convolutions at its border), the 2 x 2 average pool that feeds block2 and the first level's
8-channel term of the score head's first 1 x 1 convolution. `score` adds the coarse levels' terms upsampled bilinearly
(`align_corners`), runs the rest of the score head and the sigmoid and writes the unpadded score map.

`stem_fine` is the same arithmetic for the float16 ALIKED with descriptors (LightGlue, about 2.1 ms in PyTorch at
768 x 1024): it also writes the first level (SELU of the 1 x 1 projection, which SDDH reads) and the pool in float16
channels last, the layout of the autocast network.

Plain float32 FMA arithmetic: close to the float32 module, not its bits (PyTorch runs the convolutions in TF32).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core.kernels import cubin_library

if TYPE_CHECKING:
    from fastforks.shared.aliked.net.aliked import ALIKED

SIGNATURES = {
    "aliked_stem_f32": "piiiiiippp",
    "aliked_stem_fine_f32": "piiiiiipppp",
    "aliked_score_f32": "ppppiiiiiipp",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
TILE = (16, 32)  # rows, columns per block of both kernels; the padded size is a multiple of 32


def _bn(bn: torch.nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    scale = bn.weight * torch.rsqrt(bn.running_var + bn.eps)
    return scale, bn.bias - bn.running_mean * scale


def _taps(weight: torch.Tensor) -> torch.Tensor:
    """`[out, in, 3, 3]` -> `[in][tap][out]`."""
    return weight.permute(1, 2, 3, 0).flatten()


@torch.no_grad()
def pack(aliked: ALIKED) -> tuple[torch.Tensor, torch.Tensor]:
    """The stem's and the score head's float32 parameter buffers (BatchNorm as scale and shift) of an ALIKED-n16."""
    b1, head = aliked.block1, aliked.score_head
    if b1.conv1.weight.shape != (16, 3, 3, 3) or head[0].weight.shape != (8, 128, 1, 1):
        msg = "aliked_stem covers ALIKED-n16 (c1 = 16, dim = 128)"
        raise NotImplementedError(msg)
    first = head[0].weight[:, :32, 0, 0]  # the first level's slice, [8, 32]
    stem = torch.cat(
        [
            _taps(b1.conv1.weight),
            *_bn(b1.bn1),
            _taps(b1.conv2.weight),
            *_bn(b1.bn2),
            aliked.conv1.weight.flatten(),
            first.t().flatten(),
        ]
    )
    score = torch.cat([_taps(head[2].weight), _taps(head[4].weight), head[6].weight.flatten()])
    return stem.float().contiguous(), score.float().contiguous()


def _check(image: torch.Tensor, offset: tuple[int, int], size: tuple[int, int]) -> torch.Tensor:
    (hp, wp), (top, left) = size, offset
    _, c, h, w = image.shape
    if (c, hp % 32, wp % 32) != (3, 0, 0) or not (0 <= top <= hp - h and 0 <= left <= wp - w):
        msg = "aliked_stem.stem: [B, 3, h, w] inside a padded size of multiples of 32"
        raise ValueError(msg)
    return image.float().contiguous()


def stem(
    image: torch.Tensor, params: torch.Tensor, offset: tuple[int, int], size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """block1's 2 x 2 average pool `[B, 16, H / 2, W / 2]` and the first level's score-head term `[B, 8, H, W]`.

    `image`: float32 CUDA `[B, 3, h, w]`; `offset`: (top, left) of the image in the padded `size` (H, W), multiples
    of 32 (replicate padding); `params`: `pack(aliked)[0]`.
    """
    x = _check(image, offset, size)
    (hp, wp), (top, left), (b, _, h, w) = size, offset, x.shape
    pooled = x.new_empty(b, 16, hp // 2, wp // 2)
    score1 = x.new_empty(b, 8, hp, wp)
    if b:
        grid = (wp // TILE[1], hp // TILE[0], b)
        load(x.device).launch("aliked_stem_f32", grid, (128, 1, 1), x, h, w, top, left, hp, wp, params, pooled, score1)
    return pooled, score1


def stem_fine(
    image: torch.Tensor, params: torch.Tensor, offset: tuple[int, int], size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`stem` with the pool in float16 and the first level `[B, 32, H, W]`, both float16 channels last.

    Returns (pool, score term, first level); the score term is `stem`'s float32 `[B, 8, H, W]`, the pool `stem`'s
    rounded to float16. Arguments as `stem`.
    """
    x = _check(image, offset, size)
    (hp, wp), (top, left), (b, _, h, w) = size, offset, x.shape
    half = {"device": x.device, "dtype": torch.float16, "memory_format": torch.channels_last}
    pooled = torch.empty(b, 16, hp // 2, wp // 2, **half)
    score1 = x.new_empty(b, 8, hp, wp)
    fine = torch.empty(b, 32, hp, wp, **half)
    if b:
        grid = (wp // TILE[1], hp // TILE[0], b)
        load(x.device).launch(
            "aliked_stem_fine_f32", grid, (128, 1, 1), x, h, w, top, left, hp, wp, params, pooled, score1, fine
        )
    return pooled, score1, fine


def score(
    score1: torch.Tensor,
    terms: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    params: torch.Tensor,
    offset: tuple[int, int],
    shape: tuple[int, int],
) -> torch.Tensor:
    """The unpadded score map `[B, 1, h, w]`: sigmoid of the score head on the sum of the four levels' terms.

    `score1`: `stem`'s first-level term `[B, 8, H, W]`; `terms`: the coarse levels' `[B, 8, H / s, W / s]` for s = 2, 8,
    32; `offset`: (top, left) of the `shape` (h, w) image in the padded one; `params`: `pack(aliked)[1]`.
    """
    b, _, hp, wp = score1.shape
    (top, left), (h, w) = offset, shape
    t = tuple(x.float().contiguous() for x in terms)
    if any(x.shape != (b, 8, hp // s, wp // s) for x, s in zip(t, (2, 8, 32), strict=True)):
        msg = "aliked_stem.score: coarse terms [B, 8, H / s, W / s] for s = 2, 8, 32"
        raise ValueError(msg)
    out = score1.new_empty(b, 1, h, w)
    if b:
        grid = (wp // TILE[1], hp // TILE[0], b)
        load(score1.device).launch(
            "aliked_score_f32", grid, (128, 1, 1), score1, *t, hp, wp, h, w, top, left, params, out
        )
    return out
