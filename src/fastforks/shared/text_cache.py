"""Bounded text-encoder results shared by prompt-conditioned PyTorch models."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Generic, TypeVar

import torch

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

_Key = TypeVar("_Key", bound="Hashable")
_Value = TypeVar("_Value")


class TextCache(Generic[_Key, _Value]):
    """An LRU per model, with device features reused on their producing CUDA stream."""

    def __init__(self, device: torch.device, size: int) -> None:
        """Keep at most `size` prompt entries across all caller streams."""
        self.device = device
        self.size = size
        self._entries: OrderedDict[tuple[_Key, int], _Value] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, prompt: _Key, encode: Callable[[_Key], _Value]) -> _Value:
        """Return the existing features, or run the text encoder outside the cache lock."""
        stream = 0
        if self.device.type == "cuda":
            if torch.cuda.is_current_stream_capturing():
                return encode(prompt)
            stream = torch.cuda.current_stream(self.device).cuda_stream
        key = (prompt, stream)
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key]
        value = encode(prompt)
        with self._lock:
            value = self._entries.setdefault(key, value)
            self._entries.move_to_end(key)
            if len(self._entries) > self.size:
                self._entries.popitem(last=False)
        return value
