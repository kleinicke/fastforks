"""RT-DETR / D-FINE decoder steps between the matrix products, each in one launch (`detr_decoder.cu`).

Rows are the queries (or encoder tokens) of all images, one after the other. fp16 rows, fp32 math and boxes.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch

from fastforks._core.kernels import cubin_library

if TYPE_CHECKING:
    from collections.abc import Sequence

BINS = 33  # fixed: D-FINE's positions per edge distribution
_LEVELS = 4  # `Levels`
_POINTS = 16  # `deform`'s `g`
STRUCTS = {
    "Norm": "p" * 9 + "l" + "iiii" + "ff",
    "Levels": ("p" + "lll" + "iii") * _LEVELS,
    "Boxes": "p" * 17 + "iiiii" + "f",
}
SIGNATURES = {
    "layer_norm": STRUCTS["Norm"],
    "add_limited": "pppfl",
    "deform": "pppp" + "iiiiiii" + "l" + STRUCTS["Levels"],
    "boxes": STRUCTS["Boxes"],
    "best": "ppiil",
    "pick_rows": "ppppp" + "iii",
    "pick_boxes": "pppppp" + "iiii",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
MAX_PICKS = 512  # fixed: `SLOTS`
_BLOCK = (256, 1, 1)
_PICK_BLOCK = (512, 1, 1)


class Linear(NamedTuple):
    """Weight `[out, in]` and bias `[out]`, float32."""

    weight: torch.Tensor
    bias: torch.Tensor


class Dist(NamedTuple):
    """D-FINE's edge distributions: this layer's logits, their sums over the layers, the bins' positions, the unit."""

    bins: torch.Tensor  # fp16 [rows, >= 4 * 33]
    logits: torch.Tensor  # fp32 [rows, 4 * 33], updated (started by the layer that makes the base boxes)
    project: torch.Tensor  # fp32 [33]
    reg_scale: float


def _check(ok: bool, name: str, *tensors: torch.Tensor) -> None:  # noqa: FBT001
    if not ok:
        what = ", ".join(f"{t.dtype} {tuple(t.shape)} (strides {t.stride()})" for t in tensors)
        msg = f"detr_decoder.{name}: unsupported tensors {what}"
        raise ValueError(msg)


def _rows(t: torch.Tensor | None, dtype: torch.dtype, rows: int, least: int) -> bool:
    """None, or `[rows, at least `least`]` of `dtype` with neighbouring columns, in rows of whole 16-byte words."""
    if t is None:
        return True
    fits = t.is_cuda and t.dtype is dtype and t.ndim == 2 and t.shape[0] == rows and t.shape[1] >= least  # noqa: PLR2004
    return fits and t.stride(1) == 1 and not t.data_ptr() % 16 and not t.stride(0) * t.element_size() % 16


def layer_norm(  # noqa: PLR0913 - what the launch takes along
    x: torch.Tensor,
    ln: Linear,
    eps: float,
    *,
    gate: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    fill: torch.Tensor | None = None,
    plus: torch.Tensor | None = None,
    limit: float = float("inf"),
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer norm of `x` `[rows, d]` (limited to the fp16 range), fp16, and it + `plus` (limited to +-`limit`).

    Without `plus` it twice. `gate` `[rows, 2 d]`: of `gate[:, :d] * x[:, :d] + gate[:, d:] * x[:, d:]`, `x` of `2 d`.
    `valid` (uint8 / bool `[tokens]`): row i is `fill` where `valid[i % tokens]` is 0. `out`: `[rows, d]` to write to,
    any row stride.
    """
    rows, d, half = x.shape[0], ln.weight.shape[0], torch.float16
    out = x.new_empty((rows, d)) if out is None else out
    total = None if plus is None else x.new_empty((rows, d))
    ok = _rows(x, half, rows, d if gate is None else 2 * d) and _rows(gate, half, rows, 2 * d) and not d % 8
    ok = ok and _rows(plus, half, rows, d) and _rows(out, half, rows, d) and (valid is None) == (fill is None)
    _check(ok and d <= 256, "layer_norm", x, out)  # noqa: PLR2004 - a warp
    tokens = 0 if valid is None else valid.numel()
    args = x, gate, valid, fill, *ln, plus, out, total, rows, d, x.stride(0), out.stride(0), tokens, eps, limit
    load(x.device).launch("layer_norm", (-(-rows // 8), 1, 1), _BLOCK, *args)
    return out, out if total is None else total


def add_limited(x: torch.Tensor, y: torch.Tensor, limit: float) -> torch.Tensor:
    """`x + y.clamp(-limit, limit)`, fp16 `[rows, d]`."""
    out = torch.empty_like(x)
    fits = _rows(x, torch.float16, len(x), 8) and _rows(y, torch.float16, len(x), 8) and x.shape == y.shape
    _check(fits and x.is_contiguous() and y.is_contiguous(), "add_limited", x, y)
    pairs = x.numel() // 2
    load(x.device).launch("add_limited", (-(-pairs // 256), 1, 1), _BLOCK, x, y, out, limit, pairs)
    return out


def deform(  # noqa: PLR0913, PLR0917 - the attention's operands
    y: torch.Tensor,
    ref: torch.Tensor,
    scale: torch.Tensor,
    maps: Sequence[torch.Tensor],
    points: Sequence[int],
    heads: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The deformable cross-attention's core `[rows, d]` over channels-last fp16 `maps` `[B, h, w, d]`.

    `y` `[rows, heads * points * 3]`: the offsets, then the weights' logits. `ref`: fp32 boxes `[rows, 4]`. `points`:
    per map, at most 16 in all. `scale`: fp32 per point. `out`: `[rows, d]` to write to, any row stride.
    """
    rows, b, d, n = y.shape[0], maps[0].shape[0], maps[0].shape[3], sum(points)
    out = y.new_empty((rows, d)) if out is None else out
    levels: list[torch.Tensor | int] = []
    fits = (
        len(maps) == len(points) <= _LEVELS and not d % (8 * heads) and scale.numel() == n <= _POINTS and not rows % b
    )
    for m, p in zip(maps, points, strict=True):
        s = m.stride()
        fits = fits and m.dtype is torch.float16 and m.shape[::3] == (b, d) and s[3] == 1
        fits = fits and not (m.data_ptr() % 16 or any(k % 8 for k in s[:3]))
        levels += [m, *s[:3], m.shape[1], m.shape[2], p]
    fits = fits and _rows(y, torch.float16, rows, 3 * heads * n) and _rows(ref, torch.float32, rows, 4)
    _check(fits and _rows(out, torch.float16, rows, d) and ref.is_contiguous(), "deform", y, ref, out, *maps)
    levels += [maps[0], 0, 0, 0, 0, 0, 0] * (_LEVELS - len(maps))
    total = rows * d // 8  # groups of four threads
    args = y, ref, scale, out, y.stride(0), out.stride(0), rows // b, heads, d // heads, n, len(maps), total
    load(y.device).launch("deform", (-(-total // 64), 1, 1), _BLOCK, *args, *levels)
    return out


def boxes(  # noqa: PLR0913 - the parts a layer has
    head: tuple[torch.Tensor, Linear, torch.Tensor] | None,
    base: torch.Tensor | None = None,
    dist: Dist | None = None,
    position: Linear | None = None,
    quality: tuple[Linear, Linear] | None = None,
    *,
    logits: bool = False,
    silu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """The boxes `[rows, 4]` of a decoder layer, the position head's hidden layer of them and D-FINE's box quality.

    `head`: the box head's last hidden layer `[rows, d]`, its output layer and the prior boxes (`logits`: their
    logits): boxes = sigmoid(output + logit(prior)), also written to `base`; None: `base` has them. `dist`: they are
    then moved by the edge distances. `position`: act(position(boxes)), fp16. `quality`: the two layers on the four
    largest probabilities of every edge and their mean.
    """
    h, out, prior = head or (None, (None, None), None)
    like = prior if base is None else base
    if like is None or (dist is None and quality is not None):
        msg = "detr_decoder.boxes: a head or base boxes, and distributions for a quality"
        raise ValueError(msg)
    rows, half, full = like.shape[0], torch.float16, torch.float32
    d = 0 if h is None else h.shape[1]
    bins, sums, project, reg_scale = dist or (None, None, None, 1.0)
    fits = all(_rows(t, full, rows, 4) and (t is None or t.is_contiguous()) for t in (prior, base))
    fits = fits and _rows(h, half, rows, 8) and (h is None or h.is_contiguous()) and _rows(bins, half, rows, 4 * BINS)
    fits = fits and (sums is None or (sums.dtype is full and sums.shape == (rows, 4 * BINS) and sums.is_contiguous()))
    _check(fits, "boxes", *(t for t in (h, prior, base, bins, sums) if t is not None))
    ref = like.new_empty((rows, 4))
    wide = 0 if position is None else position.weight.shape[0]
    hidden = like.new_empty((rows, wide), dtype=half) if wide else None
    score = like.new_empty(rows) if quality else None
    first, second = quality or ((None, None), (None, None))
    args = h, *out, prior, base, bins, sums, project, ref, hidden, *(position or (None, None)), score, *first, *second
    stride = 0 if bins is None else bins.stride(0)
    load(like.device).launch(
        "boxes", (rows, 1, 1), (128, 1, 1), *args, d, stride, wide, int(logits), int(silu), reg_scale
    )
    return ref, hidden, score


def best(scores: torch.Tensor, classes: int) -> torch.Tensor:
    """`scores[:, :classes].amax(1)` of fp16 `[rows, a multiple of 8]`."""
    out = scores.new_empty(len(scores))
    fits = _rows(scores, torch.float16, len(scores), classes) and not scores.shape[1] % 8
    _check(fits, "best", scores)
    grid = (-(-len(scores) // 256), 1, 1)
    load(scores.device).launch("best", grid, _BLOCK, scores, out, classes, scores.stride(0), len(scores))
    return out


def pick_rows(
    scores: torch.Tensor, rows: torch.Tensor, anchors: torch.Tensor, k: int, batch: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per image the rows `[batch * k, d]` with the `k` largest fp16 `scores` (sorted), and their fp32 `anchors`.

    `scores` `[batch * n]`, `rows` `[batch * n, d]`, `anchors` `[n, 4]`. Ties: the lower index first.
    """
    n, d = len(anchors), rows.shape[1]
    fits = scores.dtype is torch.float16 and scores.numel() == batch * n and scores.is_contiguous() and not d % 8
    fits = fits and _rows(rows, torch.float16, batch * n, 8) and rows.is_contiguous() and 1 <= k <= min(n, MAX_PICKS)
    fits = fits and _rows(anchors, torch.float32, n, 4) and anchors.is_contiguous()
    _check(fits, "pick_rows", scores, rows, anchors)
    out, prior = rows.new_empty((batch * k, d)), anchors.new_empty((batch * k, 4))
    load(rows.device).launch("pick_rows", (batch, 1, 1), _PICK_BLOCK, scores, rows, anchors, out, prior, n, k, d)
    return out, prior


def pick_boxes(  # noqa: PLR0913, PLR0917 - a selection's operands
    logits: torch.Tensor, quality: torch.Tensor | None, boxes: torch.Tensor, classes: int, k: int, batch: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per image the `k` best (query, class) pairs: scores `[batch, k]`, classes and boxes (x0, y0, x1, y1).

    Of the fp16 `logits` `[rows, >= classes]` (+ fp32 `quality` `[rows]`), sorted, the lower index first in a tie; the
    scores are their sigmoids. `boxes`: fp32 `[rows, 4]`, centre x / y, width, height.
    """
    rows = len(logits)
    fits = _rows(logits, torch.float16, rows, classes) and _rows(boxes, torch.float32, rows, 4)
    fits = (
        fits
        and boxes.is_contiguous()
        and not logits.stride(0) % 8
        and (quality is None or quality.shape == (rows,))
        and not rows % batch
    )
    _check(fits and 1 <= k <= min(rows // batch * classes, MAX_PICKS), "pick_boxes", logits, boxes)
    scores, out = boxes.new_empty((batch, k)), boxes.new_empty((batch, k, 4))
    labels = torch.empty((batch, k), dtype=torch.int64, device=boxes.device)
    args = logits, quality, boxes, scores, labels, out, rows // batch, classes, logits.stride(0), k
    load(boxes.device).launch("pick_boxes", (batch, 1, 1), _PICK_BLOCK, *args)
    return scores, labels, out
