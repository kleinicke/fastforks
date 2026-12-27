"""Cellpose-SAM kernels: the attention operands of a 32 x 32 token grid in one pass, and two loops of the masks.

`aug_prep` builds the `augmented` SDPA operands of `shared.sam_attention` (head dim 64 + 32 + 32 = 128) straight from
the packed qkv projection: the bias becomes part of the dot product, so cuDNN attention runs without a dense mask.
`diffuse` spreads the heat of the masks' centres (upstream's `remove_bad_flow_masks`),
`follow` moves the pixels along the flows (`steps_interp`).
"""

from pathlib import Path

import torch

from fastforks._core.kernels import CubinModule, cubin_library, linear

SIGNATURES = {"aug_prep": "ppppppi", "diffuse64": "ppppiii", "diffuse32": "ppppiii", "follow": "ppiiii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

SIDE = 32  # token grid side the kernel is built for
HEAD_DIM = 64


def rel_tables(rh: torch.Tensor, rw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`get_rel_pos` tables `[32, 32, 64]` (query, key, channel) -> the kernel's `[32, 64, 32]` order, fp16."""
    if rh.shape != (SIDE, SIDE, HEAD_DIM) or rw.shape != rh.shape:
        msg = f"aug_prep needs [{SIDE}, {SIDE}, {HEAD_DIM}] relative-position tables, not {tuple(rh.shape)}"
        raise ValueError(msg)
    return rh.half().transpose(1, 2).contiguous(), rw.half().transpose(1, 2).contiguous()


def aug_prep(
    lib: CubinModule, qkv: torch.Tensor, heads: int, rht: torch.Tensor, rwt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Packed fp16 qkv `[B, 1024, 3 heads 64]` -> `qa`, `ka` `[B, heads, 1024, 128]` and `v` `[B, heads, 1024, 64]`.

    Attention over them with `scale=1` is upstream's `softmax(q k^T / 8 + rel_h + rel_w) v`.
    """
    b, n, c3 = qkv.shape
    if n != SIDE * SIDE or c3 != 3 * heads * HEAD_DIM or qkv.dtype != torch.float16 or not qkv.is_contiguous():
        msg = f"aug_prep: needs a contiguous fp16 [B, {SIDE**2}, {3 * heads * HEAD_DIM}] qkv, got {tuple(qkv.shape)}"
        raise ValueError(msg)
    qa = qkv.new_empty(b, heads, n, HEAD_DIM + 2 * SIDE)
    ka = torch.empty_like(qa)
    v = qkv.new_empty(b, heads, n, HEAD_DIM)
    lib.launch("aug_prep", (b * n, 1, 1), (32 * min(heads, 16), 1, 1), qkv, rht, rwt, qa, ka, v, heads)
    return qa, ka, v


def diffuse(  # noqa: PLR0913, PLR0917 - the kernel's arguments
    lib: CubinModule, centre: torch.Tensor, near: torch.Tensor, heat: torch.Tensor, width: int, steps: int
) -> torch.Tensor:
    """The heat map after `steps` steps, bit-identical to torch's; `heat` (float32 or 64, 0) is overwritten.

    `centre` `[P]`: the mask pixels' places in the map, `width` pixels a row, no pixel on its border. `near` `[P]`
    int32: bit i for a neighbour of the same mask (up, down, left, right, up left, up right, down left, down right)
    and bit 8 for the pixel that gains 1 before every step.
    """
    name = "diffuse32" if heat.dtype == torch.float32 else "diffuse64"
    heat[centre] = (near >> 8).to(heat.dtype)
    other, n, c = torch.zeros_like(heat), len(centre), centre.int()
    for i in range(steps):
        lib.launch(name, *linear(n), c, near, heat, other, n, width, int(i == steps - 1))
        heat, other = other, heat
    return heat


def follow(lib: CubinModule, im: torch.Tensor, pt: torch.Tensor, steps: int) -> torch.Tensor:
    """`steps` times `pt = clamp(pt + grid_sample(im, pt, align_corners=False), -1, 1)`, bit-identical to torch's.

    `im` float32 `[2, H, W]`, `pt` float32 `[N, 2]` (x, y), overwritten.
    """
    if im.dtype != torch.float32 or pt.dtype != torch.float32 or not (im.is_contiguous() and pt.is_contiguous()):
        msg = "follow: needs contiguous float32 maps and points"
        raise ValueError(msg)
    lib.launch("follow", *linear(len(pt)), im, pt, len(pt), *im.shape[1:], steps)
    return pt
