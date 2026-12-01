"""IGEV-Stereo blocks shared by IGEV-Stereo and Selective-IGEV (vendored unchanged, see `net/` and `meta.toml`).

`extractor` and `submodule` (the PyTorch blocks) import lazily, so the MLX blocks load without PyTorch.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["extractor", "submodule"]


def __getattr__(name: str) -> Any:  # noqa: ANN401 - a submodule
    """`igev_blocks.extractor` / `.submodule`: imported on first use (they need PyTorch)."""
    if name in __all__:
        return importlib.import_module(f".net.{name}", __name__)
    raise AttributeError(name)
