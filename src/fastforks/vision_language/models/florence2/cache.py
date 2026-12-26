"""Transformers' caches for beam search on one image."""

from __future__ import annotations

from typing import Any

from transformers import DynamicCache, EncoderDecoderCache


class BeamCache(EncoderDecoderCache):
    """Transformers' growing caches. All beams see one image: a reorder leaves its keys and values where they are."""

    def __init__(self, config: Any) -> None:  # noqa: ANN401 - Transformers config
        """No tokens yet."""
        super().__init__(DynamicCache(config=config), DynamicCache(config=config))

    def reorder_cache(self, beam_idx: Any) -> None:  # noqa: ANN401 - Transformers' `LongTensor`
        """Permute the beams' own tokens."""
        self.self_attention_cache.reorder_cache(beam_idx)
