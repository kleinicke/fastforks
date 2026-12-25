"""Grounding DINO on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network (`mlx_net`) is read from the conversion cache
(`mlx_port.recorded`; the first load of a variant converts the checkpoint, which imports torch). The resize runs in MLX
(`mlx_net.Network.pixels`, torchvision's uint8 path bit-exact), the BERT tokenizer, the phrase masks and the
thresholding in NumPy. The text features of the latest `TEXT_CACHE` query lists are kept. `model.py` keeps the torch
runners.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.labels import label_set
from fastforks._core.runner import host
from fastforks.detection._runner import Runner
from fastforks.shared.bert_tokenizer import BertTokenizer

from .params import SEPARATORS, TEXT_CACHE, Params, join_captions, phrase_masks, split_names, target_size

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`), pre / post-processing in MLX / NumPy.

    The network is built from the checkpoint's tensors, not transformers' module (a dict of meta tensors of the
    safetensors header on a conversion-cache hit). The text features of the latest `TEXT_CACHE` query lists are kept.
    """

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    open_vocabulary = True
    # 1080 x 1920 e2e float16 tiny: 402 / 397 / 388 / 385 / 362 ms at a 0 / 128 / 256 / 512 / 1024 MB cache
    # (base 582 / 580 / 569 / 573 / 543, float32 tiny 494 / 496 / 482 / 468 / 458); 1024 holds a GB for 6 %
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 512}

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415

        paths = ctx.weights()
        config = json.loads(Path(paths[0]).read_text())
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.network(sd, config, ctx.dtype),
            real=lambda: ctx.state_dict(1, strip=""),
            skeleton=lambda: mlx_port.header_skeleton(paths[1]),
            sources=mlx_net.SOURCES,
        )
        self.tokenizer = BertTokenizer(paths[2])
        self.separators = {self.tokenizer.vocab[s] for s in SEPARATORS}
        self.max_len = int(config.get("max_text_len", 256))
        self.default = tuple(label_set(ctx.variant.output_info["label_set"]))
        self._text: OrderedDict[tuple[str, ...], Any] = OrderedDict()
        self._lock = threading.Lock()
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def caption(self, names: tuple[str, ...]) -> tuple[list[int], np.ndarray]:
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
        classes = np.zeros((len(names), len(ids)), np.float32)
        for c, (a, b) in enumerate(spans):
            classes[c, a:b] = 1 / (b - a)
        return ids, classes

    def queries(self, names: tuple[str, ...]) -> Any:  # noqa: ANN401 - mlx_net.Text and a numpy map
        """Per caption of `names` `(mlx_net.Text, classes [C, T] float32 numpy)`; the `TEXT_CACHE` latest lists stay."""
        with self._lock:
            hit = self._text.get(names)
            if hit is not None:
                self._text.move_to_end(names)
                return hit
        q = []
        for part in split_names(self.tokenizer, names, self.max_len):
            ids, classes = self.caption(part)
            att, pos = phrase_masks(ids, self.separators)
            q.append((self.mlx.text(np.asarray(ids, np.int64), att, pos), classes))
        with self._lock:
            q = self._text.setdefault(names, q)
            self._text.move_to_end(names)
            while len(self._text) > TEXT_CACHE:
                self._text.popitem(last=False)
        return q

    @host
    def __call__(
        self, image: np.ndarray, score_threshold: float, text: tuple[str, ...] | None = None
    ) -> dict[str, np.ndarray]:
        """Detections of `text` (default: the card's label set) in one image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        texts = self.queries(self.default if text is None else text)
        h, w = image.shape[-2:]
        x = self.mlx.pixels(mx.array(np.ascontiguousarray(image, np.float32)), target_size(h, w))
        parts = [self._detections(*self.mlx.image(x, t), classes, (h, w), score_threshold) for t, classes in texts]
        return join_captions(parts, [len(classes) for _, classes in texts], self.ctx.params.max_detections)

    def _detections(
        self,
        logits: Any,  # noqa: ANN401 - mx.array
        boxes: Any,  # noqa: ANN401 - mx.array
        classes: np.ndarray,
        size: tuple[int, int],
        score_threshold: float,
    ) -> dict[str, np.ndarray]:
        """The best `max_detections` (query, class) pairs of one caption."""
        (h, w), lg, bx = size, np.array(logits), np.array(boxes)
        prob = (1 / (1 + np.exp(-lg))) @ classes.T  # [Q, C]
        n = prob.shape[1]
        k = min(self.ctx.params.max_detections, prob.size)
        flat = np.argsort(-prob.reshape(-1), kind="stable")[:k]
        scores = prob.reshape(-1)[flat]
        keep = scores > score_threshold
        scores, flat = scores[keep], flat[keep]
        cx, cy, bw, bh = bx[flat // n].T
        xyxy = np.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * np.array([w, h, w, h], np.float32)
        return {
            "boxes": xyxy.astype(np.float32).reshape(-1, 4),
            "scores": scores.astype(np.float32),
            "labels": (flat % n).astype(np.int64),
        }


RUNNERS = {"portable_mlx": MlxPortable}
