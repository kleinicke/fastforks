"""Grounding DINO runners: the network of `net.py` with cached text features.

As the Hugging Face `GroundingDinoImageProcessor` (transformers 5.19, torchvision backend): resize so the short side is
800 px and the long side at most 1333 (bilinear with antialiasing on uint8 values: torch's integer kernel on the CPU,
elsewhere in float and rounded, as torchvision does), ImageNet mean / std; one image, so no padding and an all-valid
pixel mask.

The queries are class names (`text`, else the card's label set) joined into one caption `"a . b . c ."` as in the
authors' COCO evaluation (`" . ".join(names) + " ."`), tokenized with BERT WordPiece (uncased); the model reads 256
tokens, so a longer list becomes several captions, which share the image features up to the fusion encoder, and the
best detections of all of them are kept. The text tower (BERT + projection) only depends on the caption, so it
runs once per query list (the last `_TEXT_CACHE` lists are kept). The image side runs every call: Swin backbone, the
fusion encoder and the decoder in the compute dtype, the last layer's class / box heads in float32. As the authors' COCO
post-processing (`PostProcessCocoGrounding`), a class score is the mean of the sigmoid token scores over the class
name's tokens; the best `max_detections` (query, class) pairs are kept if their score is above the threshold (strictly),
each a box in image pixels.
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.errors import InputError
from fastforks._core.labels import label_set
from fastforks._core.mlx_cast import to_float32
from fastforks._core.preprocess import resize_levels
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks.detection._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.bert_tokenizer import BertTokenizer
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.hf_net import build
from fastforks.shared.text_cache import TextCache

from . import kernels
from .net import GroundingDino, Vision
from .params import (  # noqa: F401
    LONG,
    MEAN,
    SEPARATORS,
    SHORT,
    STD,
    Params,
    join_captions,
    phrase_masks,
    split_names,
    target_size,
)
from .params import TEXT_CACHE as _TEXT_CACHE

if TYPE_CHECKING:
    from fastforks.detection._runner import Context


@dataclass(frozen=True)
class Text:
    """Text features of one query list (batch 1)."""

    features: torch.Tensor  # [1, T, 256] compute dtype: the projected BERT output
    mask: torch.Tensor  # [1, T] bool, all true (no padding)
    attention: torch.Tensor  # [1, T, T] bool: tokens attend within their phrase (+ themselves)
    positions: torch.Tensor  # [1, T] int64: position ids restarting after each separator
    classes: torch.Tensor  # [C, T] float32: each class's tokens, rows sum to 1


class Portable(Runner):
    """The network in the compute dtype (the text tower once per query list), heads float32."""

    dtypes = ("float32", "float16")
    Params = Params
    uint8_input = True
    open_vocabulary = True
    compiled_methods = ("_visual_features", "_condition")  # shared backbone and text-conditioned transformer

    def __init__(self, ctx: Context) -> None:
        """Build the network from the variant's config and weights; the tokenizer; the default (label set) queries."""
        super().__init__(ctx)
        paths = ctx.weights()
        net: Any = build(ctx, GroundingDino)
        self.dt = ctx.torch_dtype
        self.head = copy.deepcopy(net.model.decoder.bbox_embed[-1]).to(ctx.device)  # float32
        biases = net.model.decoder.class_embed  # MM-Grounding-DINO: logits / sqrt(d) + a learned bias
        self.logit_affine = (math.sqrt(net.config.d_model), float(biases[-1].bias)) if len(biases) else None
        for part in net.model.children():  # cast on the way: the float32 weights would be the peak of small inputs
            part.to(ctx.device, self.dt)
        self.net = net.to(ctx.device, self.dt)
        self.mean = torch.tensor(MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=ctx.device).view(1, 3, 1, 1)
        self.tokenizer = BertTokenizer(paths[2])
        self.separators = {self.tokenizer.vocab[s] for s in SEPARATORS}
        self.max_len = net.config.max_text_len
        self.default = tuple(label_set(ctx.variant.output_info["label_set"]))
        self._text = TextCache[tuple[str, ...], tuple[Text, ...]](ctx.device, _TEXT_CACHE)

        self.graphs: SmallShapeGraphs[tuple[torch.Tensor, torch.Tensor]] | None = None
        if sys.platform == "linux" and ctx.device.type == "cuda":
            # Use explicit inputs for all caption tensors. Equal-length prompts
            # can share a recording even after eviction from the text cache.
            self.graphs = SmallShapeGraphs(self.image, pixels=LONG**2, one_shape=True, capture_warmup=False)

    def caption(self, names: tuple[str, ...]) -> tuple[list[int], torch.Tensor]:
        """Token ids of `" . ".join(names) + " ."` and each name's token map `[C, T]` (rows sum to 1)."""
        tok = self.tokenizer
        dot = tok.vocab["."]
        ids, spans = [tok.cls], []
        for n in names:
            p = tok.encode(n)
            if not p or all(i == dot for i in p):
                msg = f"class name {n!r} has no tokens besides separators"
                raise InputError(msg)
            spans.append((len(ids), len(ids) + len(p)))
            ids += [*p, dot]
        ids.append(tok.sep)
        if len(ids) > self.max_len:
            msg = f"the caption of {len(names)} class names has {len(ids)} tokens, the model reads {self.max_len}"
            raise InputError(msg)
        classes = torch.zeros(len(names), len(ids))
        for c, (a, b) in enumerate(spans):
            classes[c, a:b] = 1 / (b - a)
        return ids, classes

    def queries(self, names: tuple[str, ...]) -> tuple[Text, ...]:
        """Text features of the captions of `names` (cached for the `_TEXT_CACHE` latest lists)."""
        return self._text.get(
            names, lambda names: tuple(map(self._encode_text, split_names(self.tokenizer, names, self.max_len)))
        )

    def _encode_text(self, names: tuple[str, ...]) -> Text:
        ids, classes = self.caption(names)
        att_np, pos_np = phrase_masks(ids, self.separators)
        dev = self.ctx.device
        m = self.net.model
        i = device_tensor([ids], device=dev)
        att, pos = torch.from_numpy(att_np)[None].to(dev), torch.from_numpy(pos_np)[None].to(dev)
        with torch.no_grad():
            feat = m.text_projection(m.text_backbone(i, att, pos))
        return Text(feat, torch.ones_like(i, dtype=torch.bool), att, pos, classes.to(dev))

    def pixels(self, image: torch.Tensor) -> torch.Tensor:
        """`[1, 3, H, W]` in [0, 1] -> the normalised network input (module docstring), float32."""
        size = target_size(*image.shape[-2:])
        return (resize_levels(image, size) / 255 - self.mean) / self.std

    def image(
        self, x: torch.Tensor, feat: torch.Tensor, att: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised input `[B, 3, H, W]` + text (batch 1) -> float32 logits `[B, Q, T]` and boxes `[B, Q, 4]`."""
        return self._condition(self._visual_features(x), feat, att, pos)

    def _visual_features(self, x: torch.Tensor) -> Vision:
        """Encode and project the image pyramid before the first text-dependent attention."""
        return self.net.model.visual(x.to(self.dt))

    def _condition(
        self, vision: Vision, feat: torch.Tensor, att: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = len(vision.tokens)
        out = self.net.model.condition(vision, feat.expand(b, -1, -1), att.expand(b, -1, -1), pos.expand(b, -1))
        return self._heads(*out)

    def _heads(self, hid: torch.Tensor, ref: torch.Tensor, text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Token logits and boxes, float32, of the last decoder layer's queries, their boxes and the text tokens."""
        hid = to_float32(hid)
        logits = hid @ to_float32(text).transpose(-1, -2)
        if self.logit_affine is not None:
            logits = logits / self.logit_affine[0] + self.logit_affine[1]
        boxes = (self.head(hid) + torch.special.logit(to_float32(ref), eps=1e-5)).sigmoid()
        return logits, boxes

    def _image(self, x: torch.Tensor, text: Text) -> tuple[torch.Tensor, torch.Tensor]:
        run = self.graphs if self.graphs is not None and not torch.compiler.is_compiling() else self.image
        return run(x, text.features, text.attention, text.positions)

    def module(self) -> torch.nn.Module:
        """The network for the card's label set, the text features as constants.

        Normalised RGB `[B, 3, H, W]` -> class scores `[B, 900, 80]` (0..1: the mean token probability of each class
        name) and boxes `[B, 900, 4]` (centre x / y, width, height, 0..1 of the image).
        """
        (t,) = self.queries(self.default)
        feat, att, pos, classes = (v.clone() for v in (t.features, t.attention, t.positions, t.classes))

        def fn(net: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401, ARG001 - Forward's call
            logits, boxes = self.image(x, feat, att, pos)
            return logits.sigmoid() @ classes.T, boxes

        return Forward(self.net, fn, output_names=("scores", "boxes"), query_scores=lambda s: s.amax(-1))

    @host
    def __call__(
        self, image: torch.Tensor, score_threshold: float, text: tuple[str, ...] | None = None
    ) -> dict[str, torch.Tensor]:
        """Detections of `text` (default: the card's label set) in one image."""
        texts = self.queries(self.default if text is None else text)
        x, size = self.pixels(image), (image.shape[-2], image.shape[-1])
        if len(texts) > 1:
            return self._captions(self._visual_features(x), texts, size, score_threshold)
        logits, boxes = self._image(x, texts[0])
        return self._detections(logits, boxes, texts[0], size, score_threshold)

    @host
    def detect_queries(
        self, image: torch.Tensor, score_threshold: float, groups: list[tuple[str, ...]]
    ) -> list[dict[str, torch.Tensor]]:
        """Share the Swin pyramid while preserving the joint image-text transformer for each caption."""
        vision = self._visual_features(self.pixels(image))
        size = (image.shape[-2], image.shape[-1])
        return [self._captions(vision, self.queries(names), size, score_threshold) for names in groups]

    def _captions(
        self, vision: Vision, texts: tuple[Text, ...], size: tuple[int, int], score_threshold: float
    ) -> dict[str, torch.Tensor]:
        """The detections of one list of names, whose captions run one after the other."""
        parts = []
        for t in texts:
            logits, boxes = self._condition(vision, t.features, t.attention, t.positions)
            parts.append(self._detections(logits, boxes, t, size, score_threshold))
        return join_captions(parts, [len(t.classes) for t in texts], self.ctx.params.max_detections)

    def _detections(
        self, logits: torch.Tensor, boxes: torch.Tensor, t: Text, size: tuple[int, int], score_threshold: float
    ) -> dict[str, torch.Tensor]:
        prob = logits[0].sigmoid() @ t.classes.T  # [Q, C]
        n = prob.shape[1]
        k = min(self.ctx.params.max_detections, prob.numel())
        scores, flat = prob.flatten().topk(k)
        keep = scores > score_threshold
        scores, flat = scores[keep], flat[keep]
        cx, cy, bw, bh = boxes[0][flat // n].unbind(-1)
        h, w = size
        out = torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * device_tensor(
            [w, h, w, h], device=boxes.device, dtype=boxes.dtype
        )
        return {"boxes": out, "scores": scores, "labels": flat % n}


class Kernels(Portable):
    """The network of `kernels.py`: fused passes, one matrix of logits for both directions of the fusion."""

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the portable network."""
        super().__init__(ctx)
        kernels.prepare(self.net, ctx.device)

    def _visual_features(self, x: torch.Tensor) -> Vision:
        return kernels.visual_features(self.net.model, x)

    def _condition(
        self, vision: Vision, feat: torch.Tensor, att: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._heads(*kernels.condition(self.net.model, vision, feat, att, pos))


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}


class _Graph(Portable):
    """The exported MLX graph wraps the complete image and text network for a single query group."""

    detect_queries = Runner.detect_queries


# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_Graph, attrs=(), methods=("image",))}
