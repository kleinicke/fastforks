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

`block2` runs the float16 ALIKED's block2 on that pool (two 3 x 3 convolutions with BatchNorm and SELU, the 1 x 1
downsample), the second level's projection and SELU and block3's 4 x 4 average pool in one tensor-core kernel, in the
same precision: about 0.17 instead of 0.49 ms at 768 x 1024. x2 itself is never written.

`nms` is ALIKED's `simple_nms` of the score map (radius 2: five 5 x 5 max pools and the masks between them) in one
kernel: only comparisons and selections, so its bits.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch

from fastforks._core.kernels import cubin_library

if TYPE_CHECKING:
    from fastforks.shared.aliked.net.aliked import ALIKED

SIGNATURES = {
    "aliked_stem_f32": "piiiiiippp",
    "aliked_stem_fine_f16": "piiiiiipppp",
    "aliked_score_f32": "ppppiiiiiiipp",
    "aliked_nms_f32": "piip",
    "aliked_block2_f16": "piippp",
}
_AMD = {  # aliked_stem.hip.cu
    "aliked_score_amd": SIGNATURES["aliked_score_f32"],
    "aliked_stem_fine_amd": SIGNATURES["aliked_stem_fine_f16"],
    "aliked_block2_amd": SIGNATURES["aliked_block2_f16"],
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES | (_AMD if torch.version.hip else {}))
TILE = (16, 32)  # rows, columns per block of the stem kernels; the padded size is a multiple of 32
SCORE_STRIP = (96, 58)  # aliked_score_f32: rows, columns per block (it walks down its strip two rows per step)
BLOCK2_TILE = 16  # aliked_block2_f16: 16 x 16 output pixels per block; the pool's size is a multiple of 16
_C1 = 16  # ALIKED-n16's block1 channels: the pool's
NMS_RADIUS, NMS_TILE = 2, 32  # aliked_nms_f32: 5 x 5 windows, 32 x 32 output pixels per block


def _bn(bn: torch.nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    mean, var = cast("torch.Tensor", bn.running_mean), cast("torch.Tensor", bn.running_var)  # tracked statistics
    scale = bn.weight * torch.rsqrt(var + bn.eps)
    return scale, bn.bias - mean * scale


def _empty_cl(device: torch.device, *shape: int) -> torch.Tensor:
    return torch.empty(shape, device=device, dtype=torch.float16, memory_format=torch.channels_last)


def _taps(weight: torch.Tensor) -> torch.Tensor:
    """`[out, in, 3, 3]` -> `[in][tap][out]`."""
    return weight.permute(1, 2, 3, 0).flatten()


@torch.no_grad()
def pack(aliked: ALIKED) -> tuple[torch.Tensor, torch.Tensor]:
    """The stem's and the score head's float32 parameter buffers (BatchNorm as scale and shift) of an ALIKED-n16."""
    b1, head = cast("Any", aliked.block1), cast("Any", aliked.score_head)  # the vendored module tree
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


def _fragments(weight: torch.Tensor) -> torch.Tensor:
    """A `[K, 32]` GEMM operand B (k = input, n = output channel) as `aliked_block2_f16` reads it, as int32.

    Per k16 step and n8 tile, each lane's two float16 pairs: B[2t, 2t + 1][g] and B[2t + 8, 2t + 9][g] for lane 4 g + t.
    """
    w = weight.half()
    if not torch.isfinite(w).all():
        msg = "aliked_stem: block2's weights overflow float16"
        raise ValueError(msg)
    # k = 8 hi + 2 t + e, n = 8 j + g -> [step][j][g][t][hi][e]
    w = w.reshape(-1, 2, 4, 2, 4, 8).permute(0, 4, 5, 2, 1, 3)
    return w.contiguous().view(torch.int32).flatten()


def _rows(weight: torch.Tensor) -> torch.Tensor:
    """The same operand as `aliked_block2_amd` reads it: `[k16 step, 16 outputs, output, k]` fp16, as int32."""
    w = weight.half()
    if not torch.isfinite(w).all():
        msg = "aliked_stem: block2's weights overflow float16"
        raise ValueError(msg)
    return w.reshape(-1, 16, 2, 16).permute(0, 2, 3, 1).contiguous().view(torch.int32).flatten()


@torch.no_grad()
def pack_block2(aliked: ALIKED) -> torch.Tensor:
    """`block2`'s parameter buffer (int32) for an ALIKED-n16.

    float16 B fragments of conv1, conv2, the downsample and the second level's projection (the weights autocast uses),
    then float32 bn1 scale and shift, bn2 scale and x2's shift (bn2's plus the downsample bias).
    """
    blk = aliked.block2
    ds = cast("torch.nn.Conv2d", blk.downsample)
    if blk.conv1.weight.shape != (32, 16, 3, 3) or aliked.conv2.weight.shape != (32, 32, 1, 1) or ds.bias is None:
        msg = "aliked_stem covers ALIKED-n16 (c1 = 16, c2 = 32)"
        raise NotImplementedError(msg)
    s1, t1 = _bn(blk.bn1)
    s2, t2 = _bn(blk.bn2)
    weights = [
        blk.conv1.weight.permute(2, 3, 1, 0).reshape(144, 32),  # [tap][ci] x oc
        blk.conv2.weight.permute(2, 3, 1, 0).reshape(288, 32),
        ds.weight[:, :, 0, 0].t(),
        aliked.conv2.weight[:, :, 0, 0].t(),
    ]
    shifts = torch.cat([s1, t1, s2, t2 + ds.bias]).float().contiguous().view(torch.int32)
    operand = torch.cat(weights).float()
    return torch.cat([_rows(operand) if torch.version.hip else _fragments(operand), shifts])


def block2(pooled: torch.Tensor, params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The float16 ALIKED's second level and block3's input from `stem_fine`'s pool `[B, 16, H, W]`.

    Returns SELU(conv2(x2)) `[B, 32, H, W]` and the 4 x 4 average pool of x2 `[B, 32, H / 4, W / 4]`, x2 = block2(pool),
    float16 channels last. `pooled`: float16 channels last, H and W multiples of 16; `params`: `pack_block2(aliked)`.
    """
    b, c, h, w = pooled.shape
    if (
        c != _C1
        or pooled.dtype != torch.float16
        or h % BLOCK2_TILE
        or w % BLOCK2_TILE
        or not pooled.is_contiguous(memory_format=torch.channels_last)
    ):
        msg = "aliked_stem.block2: a float16 channels-last [B, 16, H, W] pool, H and W multiples of 16"
        raise ValueError(msg)
    level2 = _empty_cl(pooled.device, b, 32, h, w)
    pool4 = _empty_cl(pooled.device, b, 32, h // 4, w // 4)
    if b:
        grid = (w // BLOCK2_TILE, h // BLOCK2_TILE, b)
        name = "aliked_block2_amd" if torch.version.hip else "aliked_block2_f16"
        load(pooled.device).launch(name, grid, (128, 1, 1), pooled, h, w, params, level2, pool4)
    return level2, pool4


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
    pooled = _empty_cl(x.device, b, 16, hp // 2, wp // 2)
    score1 = x.new_empty(b, 8, hp, wp)
    fine = _empty_cl(x.device, b, 32, hp, wp)
    if b:
        grid = (wp // TILE[1], hp // TILE[0], b)
        name = "aliked_stem_fine_amd" if torch.version.hip else "aliked_stem_fine_f16"
        args = x, h, w, top, left, hp, wp, params, pooled, score1, fine
        load(x.device).launch(name, grid, (128, 1, 1), *args)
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
        name = "aliked_score_amd" if torch.version.hip else "aliked_score_f32"
        load(score1.device).launch(name, grid, (256, 1, 1), score1, *t, hp, wp, h, w, top, left, int(nhwc), params, out)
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
