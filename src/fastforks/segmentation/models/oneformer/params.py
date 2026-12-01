"""The OneFormer variant parameters, torch-free."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        arch: transformers class, `"OneFormerForUniversalSegmentation"`.
        resize: Test-time resize rule (`fastforks.shared.seginfer.target_size`), e.g. `["short", 640, 2560]`.
        pad: The padded input's sides are multiples of this.
        task_tokens: Token ids of the task text (CLIP tokenizer), zero-padded to the config's `task_seq_len`.
    """

    arch: str
    resize: tuple[str, int, int]
    pad: int
    task_tokens: tuple[int, ...]
