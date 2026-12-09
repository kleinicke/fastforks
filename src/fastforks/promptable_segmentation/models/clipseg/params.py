"""CLIPSeg's per-variant parameters and constants (no torch: shared by the torch and the MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["CONTEXT", "SIZE", "TEXT_CACHE", "Params"]

SIZE = 352  # fixed: the processor's square network input
CONTEXT = 77  # fixed: CLIP's text context length
TEXT_CACHE = 16  # fixed: text embeddings kept per loaded model (the latest prompts)


@dataclass(frozen=True)
class Params:
    """Per-variant parameters (card `[params]` / `[variants.params]`).

    Attributes:
        arch: transformers class (`CLIPSegForImageSegmentation`).
        cuda_graphs: Pad the text tokens and mask to CLIP's context and replay graphs where useful.
    """

    arch: str
    cuda_graphs: bool
