"""Object detection API: `list_models`, `model_card`, `load`, and the model / result types."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import arrays
from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, is_batch, to_rgb_batch
from fastforks._core.instances import Instances
from fastforks._core.labels import label_set
from fastforks._core.lazy import lazy
from fastforks._core.model import Backend
from fastforks._core.outputs import short_repr
from fastforks.detection._video import names_list

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    import torch

    from fastforks.detection._runner import Runner
else:
    torch = lazy("torch")


__all__ = ["Backend", "DetectionModel", "DetectionResult", "list_models", "load", "model_card"]

TASK = "detection"


@dataclass(frozen=True)
class DetectionResult(Instances):
    """Detections of one image, sorted by descending score, on the model's device.

    The fields are those of `fastforks._core.instances.Instances`; their names are the keys of the Hugging Face
    transformers `post_process_object_detection` dicts (`scores`, `labels`, `boxes`; mask models add `masks`).
    `len(result)` is the number of detections; `result.to_list()` gives one plain dict per detection.

    Attributes:
        label_map: Cell models (Cellpose-SAM): `[H, W]` int32, `i + 1` in the pixels of instance `i`, 0 elsewhere; else
            `None`. `masks` (N x H x W bytes) is then built from it when it is first read. A selection (`result[...]`)
            has the `masks` of its instances and no `label_map`.
    """

    label_map: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Leave `masks` out until it is read, if there is a label map to build it from (`__getattr__`)."""
        if self.masks is None and self.label_map is not None:
            object.__delattr__(self, "masks")

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401 - only called for an attribute that is not set
        """`masks`, built from `label_map` and kept."""
        if name != "masks" or self.__dict__.get("label_map") is None:
            msg = f"{type(self).__name__!r} object has no attribute {name!r}"
            raise AttributeError(msg)
        object.__setattr__(self, "masks", self.label_map[None] == self._ids()[:, None, None])  # ty: ignore[not-subscriptable]
        return self.masks

    def _ids(self) -> Any:  # noqa: ANN401 - a tensor or an array
        """The value of each instance in `label_map`."""
        m, n = self.label_map, len(self) + 1
        if arrays.is_array(m):
            return np.arange(1, n, dtype=np.int32)
        return torch.arange(1, n, dtype=torch.int32, device=m.device)  # ty: ignore[unresolved-attribute]

    def _unbuilt(self) -> DetectionResult:
        """This result, with `masks` None if they are not built."""
        if "masks" in self.__dict__:
            return self
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__, masks=None)
        return new

    def __getitem__(self, index: int | slice | torch.Tensor) -> DetectionResult:
        """`Instances.__getitem__`; of a label map only the selected masks are built."""
        m, built = self.label_map, "masks" in self.__dict__
        if m is None:
            return super().__getitem__(index)
        whole = replace(self, masks=self.masks if built else self._ids(), label_map=None)
        part = super(DetectionResult, whole).__getitem__(index)
        ids: Any = part.masks
        return part if built else replace(part, masks=m[None] == ids[:, None, None])

    def __repr__(self) -> str:
        """The shapes of the tensors (`masks` left out until it is built)."""
        return short_repr(self._unbuilt())

    def _moved(self, move: Callable[[Any], Any]) -> DetectionResult:
        return super(DetectionResult, self._unbuilt())._moved(move)

    def save(self, path: str | Path) -> None:
        """`Instances.save`: a `.json` file without the masks."""
        super(DetectionResult, self._unbuilt()).save(path)


class DetectionModel(core.Model):
    """A loaded object detector. Call it with an image (or a batch).

    `module()` (portable) is the dense part of the network (backbone + feature pyramid): an RGB image `[B, 3, h, w]` in
    `[0, 1]` already at the network size (normalised and padded inside) -> the pyramid levels; the resize, proposal
    selection, NMS and mask pasting are data-dependent and not part of it.

    Besides the attributes of `fastforks.Model`:

    Attributes:
        class_names: Name of every class (index = `labels` value).
    """

    _list_images = 1

    _runner: Runner

    def __init__(self, runner: Runner, backend: Backend, options: Mapping[str, Any]) -> None:
        """Wrap a runner (built by `load`)."""
        super().__init__(runner, backend, options)
        self.class_names = label_set(self.variant.output_info["label_set"])

    def __call__(
        self, image: ImageLike, *, score_threshold: float | None = None, text: str | Sequence[str] | None = None
    ) -> DetectionResult | list[DetectionResult]:
        """Detect the instances in an image (resized as the model was evaluated; see the card's `[params]`).

        Args:
            image: Image (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`).
            score_threshold: Minimum class score for this call (default: the load option `score_threshold`). It
                applies where the original post-processing applies it (R-CNN: before the per-class NMS).
            text: Open-vocabulary models only (`model.open_vocabulary`): the class names to detect, e.g.
                `["cat", "remote control"]`; `labels` then index into it and `class_names` is it. Default: the
                card's label set (e.g. the 80 COCO class names).

        Returns:
            One `DetectionResult` (its `options` include a call-time `score_threshold`); a batch (BHWC / BCHW)
            gives a list with one per image.

        Raises:
            InputError: Unsupported or too small image, a `score_threshold` that is not a finite number >= 0, or
                `text` that is empty, not a list of non-empty strings, or given to a closed-vocabulary model.
        """
        threshold = self._threshold(score_threshold)
        names = self._queries(text)
        x = to_rgb_batch(image, self._device, keep_uint8=self._runner.uint8_input)
        self._check_size(x)
        changed = score_threshold is not None
        options = core.ReadOnlyDict(self.options, score_threshold=threshold) if changed else self.options
        if self._runner.batch == 1 or names is not None or x.shape[0] == 1:
            results = [self._detect(x[i : i + 1], threshold, options, names) for i in range(x.shape[0])]
        else:
            with self._session():
                parts = self._steps(
                    lambda part: self._runner.detect_batch(x[part], threshold), x.shape, self._runner.batch
                )
            results = [self._result(out, x, options, None) for part in parts for out in part]
        return results if is_batch(image) else results[0]

    @core._typo_checked  # noqa: SLF001 - preserve the standard outputs and device guards
    def detect_tiled(  # noqa: PLR0913 - tiling and the normal detection keywords
        self,
        image: ImageLike,
        *,
        tile_size: int | None = None,
        overlap: float | None = None,
        iou_threshold: float | None = None,
        score_threshold: float | None = None,
        text: str | Sequence[str] | None = None,
    ) -> DetectionResult:
        """Detect small objects across a large image, using overlapping tiles.

        Each tile uses the normal resize and detection limit. A class-wise NMS combines the results in full-image
        pixel coordinates. A box that a tile border cuts is dropped if most of it lies in a box of its class from
        another tile that has a better score or is whole. An object larger than the overlap can still come out in
        parts: use larger tiles or more overlap for those. DeepForest keeps the settings and the plain NMS of its
        survey tool.
        A single tile gives the same result as a normal call. Files are decoded once in host memory.

        Args:
            image: A single image, in any input format accepted by the detector.
            tile_size: Window side in pixels. Shorter image sides are used as they are. Default: the side (or the
                shorter side) of the network input, so that tiles are not scaled (DeepForest: 400). Smaller tiles are
                enlarged, which finds more tiny objects and cuts more of the large ones.
            overlap: Fraction shared between adjacent windows, from 0 up to but excluding 1 (default 0.2; DeepForest:
                0.05). The last window on each axis aligns with the image edge and may overlap more.
            iou_threshold: Suppress boxes of the same class above this intersection over union. Default: the
                threshold of the model's own NMS, 0.6 for models without one (DeepForest: 0.15).
            score_threshold: Minimum class score applied to each tile.
            text: Class names for an open-vocabulary detector: a list, or one string split at its commas.

        Returns:
            Detections sorted by score. The number of results may exceed the per-tile limit.

        Raises:
            InputError: The model predicts masks, a window is too small, or the input is invalid.
        """
        from fastforks.detection._tiles import merge, windows  # noqa: PLC0415 - tiled detection only

        if "masks" in self.variant.outputs:
            msg = "detect_tiled supports box detectors only"
            raise InputError(msg)
        threshold = self._threshold(score_threshold)
        names = self._queries(text)
        options = (
            self.options if score_threshold is None else core.ReadOnlyDict(self.options, score_threshold=threshold)
        )
        p, tile = self._runner.ctx.params, None

        def default(names: tuple[str, ...], other: Any) -> Any:  # noqa: ANN401 - a card parameter
            return next((getattr(p, k) for k in names if hasattr(p, k)), other)

        if tile_size is None:
            tile_size = default(("tile_size", "size", "resolution", "min_size", "resize_max"), 800)
        if overlap is None:
            overlap = default(("tile_overlap",), 0.2)
        if iou_threshold is None:
            iou_threshold = default(("tile_iou", "nms_iou", "box_nms"), 0.6)
        parts = []
        for left, top, crop in windows(image, tile_size, overlap, iou_threshold):
            x = to_rgb_batch(crop, self._device, keep_uint8=self._runner.uint8_input)
            self._check_size(x)
            result = self._detect(x, threshold, options, names)
            parts.append((left, top, result))
            tile = None if hasattr(p, "tile_iou") else (x.shape[-1], x.shape[-2])
        return merge(parts, float(iou_threshold), tile)

    @core._typo_checked  # noqa: SLF001 - the same output conversion and device guards as a model call
    def detect_queries(
        self, image: ImageLike, queries: Sequence[Sequence[str]], *, score_threshold: float | None = None
    ) -> list[DetectionResult]:
        """Detect each independent list of class names in one image, sharing query-independent visual features.

        Args:
            image: A single input image.
            queries: Non-empty groups of class names. Each result's labels index its own group.
            score_threshold: Minimum class score, as in a single detection call.

        Returns:
            One detection result per query group, in the supplied order.

        Raises:
            InputError: The model has a fixed vocabulary, the input contains several images, or a query is invalid.
        """
        if (
            not self.open_vocabulary
            or not isinstance(queries, Sequence)
            or isinstance(queries, (str, bytes))
            or not queries
        ):
            msg = "detect_queries requires an open-vocabulary detector and a non-empty sequence of query groups"
            raise InputError(msg)
        groups = []
        for query in queries:
            if (
                not isinstance(query, Sequence)
                or isinstance(query, (str, bytes))
                or (names := self._queries(query)) is None
            ):
                msg = "each query group must be a non-empty sequence of class names"
                raise InputError(msg)
            groups.append(names)
        threshold = self._threshold(score_threshold)
        x = to_rgb_batch(image, self._device, keep_uint8=self._runner.uint8_input)
        self._check_size(x)
        if x.shape[0] != 1:
            msg = "detect_queries takes one image"
            raise InputError(msg)
        options = (
            self.options if score_threshold is None else core.ReadOnlyDict(self.options, score_threshold=threshold)
        )
        with self._session():
            outputs = self._runner.detect_queries(x, threshold, groups)
        return [self._result(out, x, options, names) for out, names in zip(outputs, groups, strict=True)]

    @property
    def open_vocabulary(self) -> bool:
        """True if the model takes `text` class names at call time (OWLv2, Grounding DINO)."""
        return self._runner.open_vocabulary

    def _queries(self, text: str | Sequence[str] | None) -> tuple[str, ...] | None:
        if text is None:
            return None
        if not self.open_vocabulary:
            msg = f"{self.variant.ref} has a fixed label set and takes no text (open-vocabulary models do)"
            raise InputError(msg)
        names = tuple(names_list(text) or ()) if isinstance(text, str) else tuple(text)
        if not names or not all(isinstance(s, str) and s.strip() for s in names):
            msg = f"text must be a non-empty list of non-empty strings, got {text!r}"
            raise InputError(msg)
        return names

    def _threshold(self, value: float | None) -> float:
        if value is None:
            return getattr(self._runner.ctx.params, "score_threshold", 0.0)
        low = self.card.option_min.get("score_threshold", 0.0)
        high = self.card.option_max.get("score_threshold", 1.0)
        if (
            not isinstance(value, numbers.Real)
            or isinstance(value, bool)
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            msg = f"score_threshold must be a finite number from {low} to {high}, got {value!r}"
            raise InputError(msg)
        return float(value)

    def _detect(
        self,
        x: torch.Tensor,
        threshold: float,
        options: Mapping[str, Any],
        names: tuple[str, ...] | None,
    ) -> DetectionResult:
        with self._session():
            out = self._runner(x, threshold) if names is None else self._runner(x, threshold, text=names)  # ty: ignore[unknown-argument]
        return self._result(out, x, options, names)

    def _result(
        self, out: dict[str, torch.Tensor], x: torch.Tensor, options: Mapping[str, Any], names: tuple[str, ...] | None
    ) -> DetectionResult:
        label_map = out.pop("label_map", None)
        n = out["boxes"].shape[0] if "boxes" in out else 0
        shapes = {"boxes": (n, 4), "scores": (n,), "labels": (n,), "masks": (n, *x.shape[-2:])}
        self._check_outputs(out, shapes)
        masks = out.get("masks")
        return DetectionResult(
            boxes=arrays.float32(out["boxes"]),
            scores=arrays.float32(out["scores"]),
            labels=arrays.int64(out["labels"]),
            masks=None if masks is None else arrays.bool_(masks),
            class_names=self.class_names if names is None else names,
            model=self.variant.ref,
            backend=self.backend,
            options=options,
            label_map=label_map,
        )


def bench_inputs(model: DetectionModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: one synthetic uint8 image `[3, H, W]` (a photo's type; resized by the model as usual)."""
    image = (synthetic_image(size.height, size.width, input_device(model))[0] * 255).round().to(torch.uint8)
    return (image,), {}


list_models, model_card, load = task_api(
    TASK, DetectionModel, note="Load options (card `[options]`) include the post-processing, e.g. `score_threshold`."
)
