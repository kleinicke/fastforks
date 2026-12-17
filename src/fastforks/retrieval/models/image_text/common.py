"""What the torch (`model.py`) and MLX (`mlx.py`) runners of CLIP / SigLIP 2 share; imports no torch.

The variant parameters and the text side before the network: the checkpoint's tokenizer and the token rows of a batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fastforks.shared.clip_tokenizer import ClipTokenizer

if TYPE_CHECKING:
    from collections.abc import Callable

TEXT_BATCH = 256  # fixed: texts per forward (bounds the activations of a long label list)
_SIGLIP_EOS = 1  # fixed: the SigLIP 2 tokenizer's end-of-sequence id (`tokenizer.json`)


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`.

    Attributes:
        arch: transformers class.
        kind: `"clip"` or `"siglip"` (pre-processing and tokenizer).
        size: Network input side.
        context: Text context length.
        dim: Embedding size.
        open_clip: Use the OpenCLIP file layout, GELU and torchvision centre crop.
    """

    arch: str
    kind: str
    size: int
    context: int
    dim: int
    open_clip: bool


def crop_start(extra: int, *, open_clip: bool) -> int:
    """Centre crop offset. torchvision rounds halves to even, transformers uses the floor."""
    return round(extra / 2) if open_clip else extra // 2


class Texts:
    """Mixin of a runner (`self.ctx`): the checkpoint's tokenizer and the token ids of a batch of texts."""

    ctx: Any

    def _tokenizer(self) -> None:
        """The text encoder of the checkpoint's vocabulary files (`self._encode`, `self.sigmoid`)."""
        ctx = self.ctx
        paths = ctx.weights()
        self.sigmoid = ctx.params.kind == "siglip"
        self._encode: Callable[[str], list[int]]
        if self.sigmoid:
            from tokenizers import Tokenizer  # noqa: PLC0415

            tok = Tokenizer.from_file(str(paths[2]))
            self._encode = lambda s: tok.encode(s.lower()).ids
        else:
            self._encode = ClipTokenizer(paths[2], paths[3], context=ctx.params.context)

    def rows(self, texts: list[str]) -> list[list[int]]:
        """Token ids of `texts`, one padded row each (`tokens`)."""
        n = self.ctx.params.context
        rows = [self._encode(t) for t in texts]
        if self.sigmoid:
            rows = [[*ids[: n - 1], _SIGLIP_EOS] if len(ids) > n else ids for ids in rows]
        else:
            n = max(len(ids) for ids in rows)
        return [ids + [0] * (n - len(ids)) for ids in rows]
