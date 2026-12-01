"""OWLv2 on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): both towers and the heads (`mlx_net`) are read from the conversion cache
(`mlx_port.recorded`; the first load of a variant converts the checkpoint, which imports torch). The pad, blur and
resize run in MLX (`mlx_net.Network.pixels`), the tokenizer and the thresholding in NumPy, as `model.Portable` does in
torch. The text embeddings of the latest `TEXT_CACHE` query lists are kept. `model.py` keeps the torch runners.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks._core.labels import label_set
from fastforks._core.runner import host
from fastforks.detection._runner import Runner
from fastforks.shared.clip_tokenizer import ClipTokenizer

from .params import CONTEXT, TEXT_CACHE, Params

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


class MlxPortable(Runner):
    """Apple MLX: both towers and the heads written in MLX operations (`mlx_net`), one image per call.

    The network is built from the checkpoint's tensors, not transformers' module (a dict of meta tensors of the
    safetensors header on a conversion-cache hit).
    """

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    open_vocabulary = True
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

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
        self.tokenizer = ClipTokenizer(paths[2], paths[3], context=CONTEXT)
        self.default = tuple(label_set(ctx.variant.output_info["label_set"]))
        self._text: OrderedDict[tuple[str, ...], Any] = OrderedDict()
        self._lock = threading.Lock()
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def queries(self, names: tuple[str, ...]) -> Any:  # noqa: ANN401 - an mx.array
        """Normalised text embeddings `[Q, D]` float32 (MLX) of `names` (cached for the `TEXT_CACHE` latest lists)."""
        with self._lock:
            hit = self._text.get(names)
            if hit is not None:
                self._text.move_to_end(names)
                return hit
        ids = np.zeros((len(names), CONTEXT), np.int64)  # padding: "!" (id 0), after eot (causal mask)
        for i, n in enumerate(names):
            t = self.tokenizer(n)
            ids[i, : len(t)] = t
        q = self.mlx.text(ids)
        with self._lock:
            q = self._text.setdefault(names, q)
            self._text.move_to_end(names)
            while len(self._text) > TEXT_CACHE:
                self._text.popitem(last=False)
        return q

    @host
    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, score_threshold: float, text: tuple[str, ...] | None = None
    ) -> dict[str, np.ndarray]:
        """Detections of `text` (default: the card's label set) in one image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        q = self.queries(self.default if text is None else text)
        x = self.mlx.pixels(mx.array(np.ascontiguousarray(image, np.float32)))
        emb, shift, scale, boxes = self.mlx.image(x)
        logits = (emb[0] @ q.T + shift[0]) * scale[0]
        best, labels = mx.max(logits, -1), mx.argmax(logits, -1)
        out = mx.concatenate([mx.sigmoid(best)[:, None], labels[:, None].astype(mx.float32), boxes[0]], -1)
        a = np.array(out.astype(mx.float32))
        keep = np.flatnonzero(a[:, 0] > score_threshold)
        order = keep[np.argsort(-a[keep, 0], kind="stable")][: self.ctx.params.max_detections]
        cx, cy, bw, bh = a[order, 2:].T
        s = np.float32(max(image.shape[-2:]))
        xyxy = np.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * s
        return {
            "boxes": xyxy.astype(np.float32),
            "scores": a[order, 0].copy(),
            "labels": a[order, 1].astype(np.int64),
        }


RUNNERS = {"portable_mlx": MlxPortable}
