"""Grounding DINO's torch-free constants and card parameters (shared by the torch and MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import arrays

if TYPE_CHECKING:
    from fastforks.shared.bert_tokenizer import BertTokenizer

MEAN = (0.485, 0.456, 0.406)  # fixed: ImageNet normalisation (the image processor's)
STD = (0.229, 0.224, 0.225)  # fixed: ImageNet normalisation
SHORT, LONG = 800, 1333  # fixed: the image processor's shortest_edge / longest_edge
SEPARATORS = ("[CLS]", "[SEP]", ".", "?")  # fixed: tokens that end a phrase (the model's SPECIAL_TOKENS)
TEXT_CACHE = 8  # fixed: cache policy, query lists whose text features are kept


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` + `[options]`."""

    score_threshold: float
    max_detections: int


def target_size(h: int, w: int) -> tuple[int, int]:
    """The processor's output size (`get_size_with_aspect_ratio(…, 800, 1333)`)."""
    size, raw = SHORT, None
    lo, hi = float(min(h, w)), float(max(h, w))
    if hi / lo * size > LONG:
        raw = LONG * lo / hi
        size = round(raw)
    if (h <= w and h == size) or (w <= h and w == size):
        return h, w
    if w < h:
        return int((raw if raw is not None else size) * h / w), size
    return size, int((raw if raw is not None else size) * w / h)


def phrase_masks(ids: list[int], separators: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """`generate_masks_with_special_tokens_and_transfer_map` for one caption: attention `[T, T]`, position ids `[T]`.

    A separator is the last token of its phrase, as in the authors' code (transformers 5.0 to 5.19 put it at 0).
    """
    t = len(ids)
    idx = np.arange(t)
    special = np.array([i in separators for i in ids], dtype=bool)
    prev = np.maximum.accumulate(np.r_[-1, np.where(special, idx, -1)[:-1]])  # before the token
    nxt = np.minimum.accumulate(np.where(special, idx, t)[::-1])[::-1]
    valid = (nxt != 0) & (nxt != t - 1) & (nxt != t)
    att = ((nxt[:, None] == nxt[None, :]) & valid[None, :]) | np.eye(t, dtype=bool)
    pos = np.maximum(np.where(valid, idx - prev - 1, 0), 0).astype(np.int64)
    return att, pos


def split_names(tokenizer: BertTokenizer, names: tuple[str, ...], limit: int) -> list[tuple[str, ...]]:
    """`names` in order, cut into the lists whose captions fit into `limit` tokens."""
    parts, size = [], limit
    for name in names:
        tokens = len(tokenizer.encode(name)) + 1  # and the separator
        if size + tokens > limit:
            parts.append([])
            size = 2  # [CLS] and [SEP]
        parts[-1].append(name)
        size += tokens
    return [tuple(part) for part in parts]


def join_captions(parts: list[dict[str, Any]], names: list[int], limit: int) -> dict[str, Any]:
    """The detections of several captions of `names[i]` class names each as those of one list: the best `limit`."""
    if len(parts) == 1:
        return parts[0]
    parts = [{**p, "labels": p["labels"] + sum(names[:i])} for i, p in enumerate(parts)]
    out = {k: arrays.cat([p[k] for p in parts]) for k in parts[0]}
    s = out["scores"]
    order = np.argsort(-s, kind="stable") if arrays.is_array(s) else s.argsort(descending=True, stable=True)
    return {k: v[order[:limit]] for k, v in out.items()}
