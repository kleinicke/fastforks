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

from fastforks._core.runner import host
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
    compiled_methods = ("__call__", "_text_features")

    def __init__(self, ctx: Context) -> None:
        """Build the network from the pinned config and weights, and the tokenizer from the vocabulary files."""
        super().__init__(ctx)
        self.net: Any = pretrained(ctx, config=0, weights=1).to(ctx.device, ctx.torch_dtype)
        self._tokenizer()
        self.scale = float(self.net.logit_scale.exp())
        self.bias = float(self.net.logit_bias) if self.sigmoid else 0.0

    def _tokenizer(self) -> None:
        """The text encoder of the checkpoint's vocabulary files (`self._encode`, `self.sigmoid`)."""
        ctx = self.ctx
        paths = ctx.weights()
        self.sigmoid = ctx.params.kind == "siglip"  # ty: ignore[invalid-attribute-access]
        self._encode: Callable[[str], list[int]]
        if self.sigmoid:
            from tokenizers import Tokenizer  # noqa: PLC0415 - a dependency of transformers  # ty: ignore[unresolved-import]

            tok = Tokenizer.from_file(str(paths[2]))
            self._encode = lambda s: tok.encode(s.lower()).ids
        else:
            self._encode = ClipTokenizer(paths[2], paths[3], context=ctx.params.context)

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

    def rows(self, texts: list[str]) -> list[list[int]]:
        """Token ids of `texts`, one padded row each (`tokens`)."""
        n = self.ctx.params.context
        rows = [self._encode(t) for t in texts]
        if self.sigmoid:
            rows = [[*ids[: n - 1], _SIGLIP_EOS] if len(ids) > n else ids for ids in rows]
        else:
            n = max(len(ids) for ids in rows)
        return [ids + [0] * (n - len(ids)) for ids in rows]

    def tokens(self, texts: list[str]) -> torch.Tensor:
        """Token ids `[N, L]` int64 on the device (module docstring).

        SigLIP 2 pads every text to the context. CLIP's text tower is causal, so the end-token embedding does not depend
        on what follows it: the batch is padded only to its longest text (the same embeddings, far fewer tokens).
        """
        return device_tensor(self.rows(texts), device=self.ctx.device)

    def _text_features(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(_tensor(self.net.get_text_features(input_ids=ids)).float(), dim=-1)

    @host  # tokenizer and a loop over text batches; the network call `_text_features` is compiled
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Unit text embeddings `[N, dim]` float32 of `texts`."""
        return torch.cat(
            [self._text_features(self.tokens(texts[i : i + _TEXT_BATCH])) for i in range(0, len(texts), _TEXT_BATCH)]
        )

    def module(self) -> torch.nn.Module:
        """The image tower with its pre-processing: `[B, 3, H, W]` in `[0, 1]` -> descriptors `[B, dim]`."""
        return Forward(self.net, lambda _net, image: self._features(image))


class _MlxPortable(Portable):
    """Apple MLX (`device="mlx"`): both towers in MLX array operations (`mlx_net`), float32 or fp16.

    CPU torch tensors in and out (the retrieval API's `zero_shot` / `search` are torch operations). The resize, crop and
    normalisation run on the GPU as two matrix products (`fastforks.shared.mlx_resize.antialias`, torch's
    `F.interpolate(..., antialias=True)` to about 1e-6); the text tower reads its weights at the first `encode_text`.
    """

    compiled_methods = ()
    module = Runner.module  # the MLX networks are not exportable

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights; no PyTorch network is built."""
        Runner.__init__(self, ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - needs the mlx extra
        from fastforks._core.preprocess import mean_std  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        self._tokenizer()
        self.engine = mlx_net.Engine(ctx)
        self.scale, self.bias = self.engine.scale, self.engine.bias
        norm = mean_std(ctx.io)
        if norm is None:
            msg = "image_text: the MLX runner normalises with a mean / std, the card has input = " + repr(ctx.io.input)
            raise ValueError(msg)
        self.norm = norm
        request_cache(self, 64)

    def _mlx_pixels(self, image: torch.Tensor) -> Any:  # noqa: ANN401 - an mx.array
        from fastforks._core.mlx import mx, to_mx  # noqa: PLC0415
        from fastforks.shared import mlx_resize  # noqa: PLC0415

        s = self.ctx.params.size
        h, w = image.shape[-2:]
        if self.sigmoid:
            size, mode = (s, s), "bilinear"
        else:
            short = min(h, w)
            size, mode = (max(s, int(s * h / short)), max(s, int(s * w / short))), "bicubic"
        u = (to_mx(image.float()) * 255).round()
        x = mlx_resize.antialias(u, size, mode).round()
        if not self.sigmoid:  # centre crop
            top, left = (size[0] - s) // 2, (size[1] - s) // 2
            x = x[..., top : top + s, left : left + s]
        mean = mx.array(self.norm[0]).reshape(1, -1, 1, 1)
        std = mx.array(self.norm[1]).reshape(1, -1, 1, 1)
        return (mx.clip(x, 0, 255) / 255 - mean) / std

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Descriptors `[B, dim]` float32 of `[B, 3, H, W]` RGB in `[0, 1]`."""
        from fastforks._core.mlx import to_torch  # noqa: PLC0415

        return {"descriptor": to_torch(self.engine.image(self._mlx_pixels(image)))}

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Unit text embeddings `[N, dim]` float32 of `texts`."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import to_torch  # noqa: PLC0415

        out = [
            to_torch(self.engine.text(np.asarray(self.rows(texts[i : i + _TEXT_BATCH]), dtype=np.int64)))
            for i in range(0, len(texts), _TEXT_BATCH)
        ]
        return torch.cat(out)


RUNNERS = {"portable": Portable, "portable_mlx": _MlxPortable}


class _Graph(Portable):
    """The image tower behind one tensor method (the exported-graph port runs it on MLX; the text tower stays torch)."""

    def _descriptor(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(_tensor(self.net.get_image_features(pixel_values=x)).float(), dim=-1)

    def _features(self, image: torch.Tensor) -> torch.Tensor:
        return self._descriptor(self.pixels(image).to(self.ctx.torch_dtype))


def __getattr__(name: str) -> object:
    """`GRAPH_RUNNERS` (FASTFORKS_MLX_GRAPH=1, tools/mlx_core_ab.py): the exported-graph port of the image tower.

    Built on demand: `mlx_wrap` imports torch, which an MLX run does not need (the retrieval API does, however).
    """
    if name == "GRAPH_RUNNERS":
        from fastforks.shared import mlx_wrap  # noqa: PLC0415

        return {"portable_mlx": mlx_wrap.port(_Graph, attrs=(), methods=("_descriptor",))}
    raise AttributeError(name)
