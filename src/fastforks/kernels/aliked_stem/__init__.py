"""ALIKED-n16's full-resolution stem and score head as kernels (FlexGlue's and LightGlue's keypoint detector).

At 768 x 1024 the float32 ALIKED runs block1 (two 3 x 3 convolutions with BatchNorm and SELU on 16 channels), the
first level's projection and the score head at full resolution; about 6 of its 9.5 ms are cuDNN layout transforms,
BatchNorm, SELU and the upsampled sums. `stem` computes block1 from the unpadded image (replicate padding to the padded
size, zero padding of the convolutions at its border), the 2 x 2 average pool that feeds block2 and the first level's
8-channel term of the score head's first 1 x 1 convolution. `score` adds the coarse levels' terms upsampled bilinearly
(`align_corners`), runs the rest of the score head and the sigmoid and writes the unpadded score map.

`stem` and `score` are plain float32 FMA arithmetic: close to the float32 module, not its bits (PyTorch runs the
convolutions in TF32).

`stem_fine` computes the same for the float16 ALIKED with descriptors (LightGlue, about 2.1 ms in PyTorch at
768 x 1024) on tensor cores, in the autocast network's precision: float16 operands where autocast rounds (the image,
the weights, every SELU output), float32 accumulation, BatchNorm, SELU and pool. Its outputs are as close to a
float64 network as the autocast module's. It also writes the first level (SELU of the 1 x 1 projection, which SDDH
reads) and the pool in float16 channels last, the layout of the autocast network.

`nms` is ALIKED's `simple_nms` of the score map (radius 2: five 5 x 5 max pools and the masks between them) in one
kernel: only comparisons and selections, so its bits.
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
    "aliked_stem_fine_f16": "piiiiiipppp",
    "aliked_score_f32": "ppppiiiiiiipp",
    "aliked_nms_f32": "piip",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
TILE = (16, 32)  # rows, columns per block of the stem kernels; the padded size is a multiple of 32
SCORE_STRIP = (96, 58)  # aliked_score_f32: rows, columns per block (it walks down its strip two rows per step)
NMS_RADIUS, NMS_TILE = 2, 32  # aliked_nms_f32: 5 x 5 windows, 32 x 32 output pixels per block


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
    """`stem` for the float16 ALIKED, on tensor cores; also returns the first level `[B, 32, H, W]`.

    Returns (pool, score term, first level): the pool and the first level in float16 channels last, the score term in
    float32 `[B, 8, H, W]`. Arguments as `stem`.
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
            "aliked_stem_fine_f16", grid, (128, 1, 1), x, h, w, top, left, hp, wp, params, pooled, score1, fine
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
    32 (read in place when all are channels last, else made contiguous); `offset`: (top, left) of the `shape` (h, w)
    image in the padded one; `params`: `pack(aliked)[1]`.
    """
    b, _, hp, wp = score1.shape
    (top, left), (h, w) = offset, shape
    t = tuple(x.float() for x in terms)
    nhwc = all(x.is_contiguous(memory_format=torch.channels_last) for x in t)
    if not nhwc:
        t = tuple(x.contiguous() for x in t)
    if any(x.shape != (b, 8, hp // s, wp // s) for x, s in zip(t, (2, 8, 32), strict=True)):
        msg = "aliked_stem.score: coarse terms [B, 8, H / s, W / s] for s = 2, 8, 32"
        raise ValueError(msg)
    out = score1.new_empty(b, 1, h, w)
    if b:
        grid = (-(-wp // SCORE_STRIP[1]), -(-hp // SCORE_STRIP[0]), b)
        load(score1.device).launch(
            "aliked_score_f32", grid, (256, 1, 1), score1, *t, hp, wp, h, w, top, left, int(nhwc), params, out
        )
    return out


def nms(scores: torch.Tensor) -> torch.Tensor:
    """ALIKED's `simple_nms(scores, NMS_RADIUS)` of a float32 CUDA `[B, 1, h, w]` score map, bit for bit, in one kernel.

    Raises:
        ValueError: `scores` is not a contiguous float32 `[B, 1, h, w]` map.
    """
    if scores.dim() != 4 or scores.shape[1] != 1 or scores.dtype != torch.float32 or not scores.is_contiguous():  # noqa: PLR2004
        msg = "aliked_stem.nms: a contiguous float32 [B, 1, h, w] score map"
        raise ValueError(msg)
    b, _, h, w = scores.shape
    out = torch.empty_like(scores)
    if out.numel():
        grid = (-(-w // NMS_TILE), -(-h // NMS_TILE), b)
        load(scores.device).launch("aliked_nms_f32", grid, (256, 1, 1), scores, h, w, out)
    return out
