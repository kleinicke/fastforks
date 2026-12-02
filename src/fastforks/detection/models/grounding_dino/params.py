"""Grounding DINO's torch-free constants and card parameters (shared by the torch and MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MEAN = (0.485, 0.456, 0.406)  # fixed: ImageNet normalisation (the image processor's)
STD = (0.229, 0.224, 0.225)  # fixed: ImageNet normalisation
SHORT, LONG = 800, 1333  # fixed: the image processor's shortest_edge / longest_edge
SEPARATORS = ("[CLS]", "[SEP]", ".", "?")  # fixed: tokens that end a phrase (the model's SPECIAL_TOKENS)
TEXT_CACHE = 8  # fixed: cache policy, query lists whose text features are kept


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params` + `[options]`."""

    arch: str  # transformers class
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
    """`generate_masks_with_special_tokens_and_transfer_map` for one caption: attention `[T, T]`, position ids `[T]`."""
    t = len(ids)
    idx = np.arange(t)
    special = np.array([i in separators for i in ids], dtype=bool)
    prev = np.maximum.accumulate(np.where(special, idx, -1))
    nxt = np.minimum.accumulate(np.where(special, idx, t)[::-1])[::-1]
    valid = (nxt != 0) & (nxt != t - 1) & (nxt != t)
    att = ((nxt[:, None] == nxt[None, :]) & valid[None, :]) | np.eye(t, dtype=bool)
    pos = np.maximum(np.where(valid, idx - prev - 1, 0), 0).astype(np.int64)
    return att, pos
