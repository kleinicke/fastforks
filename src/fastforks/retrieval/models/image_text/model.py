"""CLIP and SigLIP 2 runners: the transformers `CLIPModel` / `SiglipModel` towers, image and text in one space.

As the Hugging Face processors + models (transformers 5.19), on `[B, 3, H, W]` float images:

- CLIP image: uint8 pixels, shortest side to 224 (bicubic, antialiased; the long side by truncation), centre crop
  224 x 224, `/ 255`, CLIP mean / std; descriptor = the projected pooled cls token, L2-normalised
- SigLIP 2 image: the whole image to 256 x 256 (bilinear, antialiased; the aspect ratio is not kept), `/ 255`,
  `(x - 0.5) / 0.5`; descriptor = the attention-pooled embedding, L2-normalised
- CLIP text: byte-level BPE (`fastforks.shared.clip_tokenizer`, the checkpoint's vocabulary), `[sot, ..., eot]` of at
  most 77 tokens (padded only to the longest text of a batch: the tower is causal), the embedding at the end token,
  projected, L2-normalised
- SigLIP 2 text: the Gemma SentencePiece tokenizer (the checkpoint's `tokenizer.json`, run by the `tokenizers`
  library) on the lower-cased text, end token 1, padded with 0 to 64 tokens (the checkpoint is trained on padded
  text, there is no attention mask), the embedding of the last position, L2-normalised

`scale` and `bias` are the checkpoint's `logit_scale.exp()` and `logit_bias`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.upload import device_tensor
from fastforks.retrieval._runner import Forward, Runner, scale
from fastforks.shared.clip_tokenizer import ClipTokenizer
from fastforks.shared.seginfer import pretrained

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.retrieval._runner import Context

_TEXT_BATCH = 256  # fixed: texts per forward (bounds the activations of a long label list)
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
    """

    arch: str
    kind: str
    size: int
    context: int
    dim: int


def _tensor(x: Any) -> torch.Tensor:  # noqa: ANN401 - a tensor or a transformers output holding the pooled features
    return x if isinstance(x, torch.Tensor) else x.pooler_output


class Portable(Runner):
    """transformers' network in the compute dtype (SDPA attention)."""

    Params = Params
    dtypes = ("float32", "float16")
    batch = None
    text = True

    def __init__(self, ctx: Context) -> None:
        """Build the network from the pinned config and weights, and the tokenizer from the vocabulary files."""
        super().__init__(ctx)
        p = ctx.params
        paths = ctx.weights()
        self.net: Any = pretrained(ctx, config=0, weights=1).to(ctx.device, ctx.torch_dtype)
        self.sigmoid = p.kind == "siglip"  # ty: ignore[invalid-attribute-access]
        self.scale = float(self.net.logit_scale.exp())
        self.bias = float(self.net.logit_bias) if self.sigmoid else 0.0
        self._encode: Callable[[str], list[int]]
        if self.sigmoid:
            from tokenizers import Tokenizer  # noqa: PLC0415 - a dependency of transformers  # ty: ignore[unresolved-import]

            tok = Tokenizer.from_file(str(paths[2]))
            self._encode = lambda s: tok.encode(s.lower()).ids
        else:
            clip = ClipTokenizer(paths[2], paths[3], context=p.context)
            self._encode = clip

    def pixels(self, image: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` in [0, 1] -> the normalised network input `[B, 3, size, size]` (module docstring)."""
        s = self.ctx.params.size
        h, w = image.shape[-2:]
        if self.sigmoid:
            size, mode = (s, s), "bilinear"
        else:
            short = min(h, w)
            size, mode = (max(s, int(s * h / short)), max(s, int(s * w / short))), "bicubic"
        u = (image.float() * 255).round()
        if image.device.type == "cpu":
            x = F.interpolate(u.to(torch.uint8), size, mode=mode, antialias=True, align_corners=False)
        else:
            x = F.interpolate(u, size, mode=mode, antialias=True, align_corners=False).round()
        if not self.sigmoid:  # centre crop
            top, left = (size[0] - s) // 2, (size[1] - s) // 2
            x = x[..., top : top + s, left : left + s]
        return scale(x.float().clamp(0, 255) / 255, self.ctx.io)

    def _features(self, image: torch.Tensor) -> torch.Tensor:
        x = self.pixels(image).to(self.ctx.torch_dtype)
        return F.normalize(_tensor(self.net.get_image_features(pixel_values=x)).float(), dim=-1)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Descriptors `[B, dim]` float32 of `[B, 3, H, W]` RGB in `[0, 1]`."""
        return {"descriptor": self._features(image)}

    def tokens(self, texts: list[str]) -> torch.Tensor:
        """Token ids `[N, L]` int64 on the device (module docstring).

        SigLIP 2 pads every text to the context. CLIP's text tower is causal, so the end-token embedding does not depend
        on what follows it: the batch is padded only to its longest text (the same embeddings, far fewer tokens).
        """
        n = self.ctx.params.context
        rows = [self._encode(t) for t in texts]
        if self.sigmoid:
            rows = [[*ids[: n - 1], _SIGLIP_EOS] if len(ids) > n else ids for ids in rows]
        else:
            n = max(len(ids) for ids in rows)
        rows = [ids + [0] * (n - len(ids)) for ids in rows]
        return device_tensor(rows, device=self.ctx.device)

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Unit text embeddings `[N, dim]` float32 of `texts`."""
        out = [
            F.normalize(
                _tensor(self.net.get_text_features(input_ids=self.tokens(texts[i : i + _TEXT_BATCH]))).float(), dim=-1
            )
            for i in range(0, len(texts), _TEXT_BATCH)
        ]
        return torch.cat(out)

    def module(self) -> torch.nn.Module:
        """The image tower with its pre-processing: `[B, 3, H, W]` in `[0, 1]` -> descriptors `[B, dim]`."""
        return Forward(self.net, lambda _net, image: self._features(image))


RUNNERS = {"portable": Portable}
