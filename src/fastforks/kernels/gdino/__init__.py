"""Grounding DINO's encoder layer in fp16: image <-> text attention and the deformable attention (`gdino.cu`)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library, linear

WIDTH = 256  # channels of the tokens
MOST_TEXT = 256  # (padded) text tokens
_ROWS, _SIDE = 64, 4  # rows of a product's block; tokens along a side of `deform`'s
SIGNATURES = {
    "stats": "pppiiii",
    "join": "ppiii",
    "to_image": "ppppppppiii",
    "to_text": "ppppiii",
    "deform": "pppppiiii",
}
# gdino.hip.cu: a wave for 32 image tokens x 128 channels, and for 64 text columns x 64 channels
_AMD = {"to_image_amd": SIGNATURES["to_image"], "to_text_amd": SIGNATURES["to_text"]}
_AMD_WAVES = 768  # of `to_text_amd` at least, if the image has as many parts of 256 tokens: 4 a SIMD
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES | (_AMD if torch.version.hip else {}))


def _need(what: str, t: torch.Tensor, shape: tuple[int, ...]) -> None:
    if t.shape != shape or t.dtype != torch.float16 or not t.is_cuda or not t.is_contiguous() or t.data_ptr() % 16:
        msg = (
            f"gdino: {what} must be packed float16 {shape} at a 16-byte address on CUDA, got {tuple(t.shape)} {t.dtype}"
        )
        raise ValueError(msg)


def fusion(  # noqa: PLR0913, PLR0917 - the image tokens with their positions, the text side's factors
    s: torch.Tensor, x: torch.Tensor, pos: torch.Tensor, values: torch.Tensor, bias: torch.Tensor, heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Both attentions from their logits `s` `[image tokens, heads * T]`, T a multiple of 8.

    Returns y = `x` `[image tokens, 256]` + `bias` + softmax over each head's text tokens @ `values` `[heads * T, 256]`,
    y + `pos`, both float16, and softmax over the image tokens @ `x`, `[heads * T, 256]`, float32. Logits of -65504 mark
    padded text.
    """
    rows, columns = s.shape
    cols = columns // heads
    if columns % (8 * heads) or not 0 < cols <= MOST_TEXT:
        msg = f"gdino: {columns} columns for {heads} heads: need a multiple of 8 up to {MOST_TEXT} each"
        raise ValueError(msg)
    for what, t, shape in (("s", s, (rows, columns)), ("x", x, (rows, WIDTH)), ("pos", pos, (rows, WIDTH)),
                           ("values", values, (columns, WIDTH)), ("bias", bias, (WIDTH,))):  # fmt: skip
        _need(what, t, shape)
    lib = load(x.device)
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    chunk = max(16, -(-rows * heads // (4 * sms)) // 16 * 16)
    blocks = -(-rows // chunk)
    rows_log = x.new_empty((heads, rows), dtype=torch.float32)
    columns_log = x.new_empty((heads, cols), dtype=torch.float32)
    part = x.new_empty((heads, 4 * blocks, cols, 2), dtype=torch.float32)
    lib.launch("stats", (blocks, heads, 1), (128, 1, 1), s, rows_log, part, rows, cols, heads, chunk)
    lib.launch("join", *linear(columns, 128), part, columns_log, 4 * blocks, cols, heads)
    out, moved, block = torch.empty_like(x), torch.empty_like(x), (4 * _ROWS, 1, 1)
    name, grid, amd = "to_image", (-(-rows // _ROWS), 1, 1), torch.version.hip is not None
    if amd:  # the values by channels, rows of whole tiles
        name, grid, block = "to_image_amd", (-(-rows // 32), 2, 1), (32, 1, 1)
        values = F.pad(values.t(), (0, -columns % 16)).contiguous()
    lib.launch(name, grid, block, s, rows_log, values, x, bias, pos, out, moved, rows, cols, heads)
    tiles = -(-columns // _ROWS)
    parts = max(1, min(-(-_AMD_WAVES // (4 * tiles)) if amd else 4 * sms // tiles, rows // 256))
    step = -(-rows // parts)
    parts = -(-rows // step)
    means = x.new_empty((parts, columns, WIDTH), dtype=torch.float32)
    name, grid = ("to_text_amd", (tiles, 4, parts)) if amd else ("to_text", (tiles, parts, 1))
    lib.launch(name, grid, block, s, columns_log, x, means, rows, columns, step)
    return out, moved, means.sum(0)


def deform(
    value: torch.Tensor, offsets: torch.Tensor, logits: torch.Tensor, shapes: list[tuple[int, int]], sizes: torch.Tensor
) -> torch.Tensor:
    """The attention of the tokens of `shapes`' maps to 4 points a level around themselves, `[tokens, heads * 32]`.

    value `[tokens, heads, 32]`, offsets `[tokens, heads * levels * 8]` in pixels, logits `[tokens, heads * levels * 4]`
    (both may be slices of wider rows); sizes: int32 height, width and first token of each level.
    """
    n, heads, _ = value.shape
    levels = len(shapes)
    _need("value", value, (n, heads, 32))
    out = value.new_empty((n, heads * 32))
    tiles = sum(-(-h // _SIDE) * -(-w // _SIDE) for h, w in shapes)
    args = value, offsets, logits, out, sizes, levels, heads, offsets.stride(0), logits.stride(0)
    load(value.device).launch("deform", (tiles, heads, 1), (4 * _SIDE**2, 1, 1), *args)
    return out
