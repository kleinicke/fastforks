"""Promptable segmentation API: `list_models`, `model_card`, `load`, and the model / embedding / result types."""

from __future__ import annotations

import functools
import itertools
import numbers
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, cast, overload

import numpy as np

from fastforks._core import arrays, registry
from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.arguments import typo_checked_load
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.errors import InputError, ModelNotFoundError
from fastforks._core.image import ImageLike, VideoLike, is_batch, read_ahead, to_rgb_batch, video_frames
from fastforks._core.instances import Instances
from fastforks._core.lazy import lazy
from fastforks._core.model import Backend, Dtype, ModeArg
from fastforks._core.outputs import MapOutputs, NumpyOutputs
from fastforks._core.upload import device_tensor
from fastforks.promptable_segmentation._runner import StoredVideoFrames
from fastforks.shared.frame_prefetch import Arriving, stepped

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Mapping, Sequence

    import torch

    from fastforks.promptable_segmentation._runner import Runner
else:
    torch = lazy("torch")


__all__ = [
    "Backend",
    "ConceptModelId",
    "ConceptSegmentationModel",
    "ConceptSegmentationResult",
    "ConceptVideoFrame",
    "ImageEmbeddings",
    "InContextModelId",
    "InContextSegmentationModel",
    "InContextSegmentationResult",
    "MaskGenerationResult",
    "PromptLike",
    "PromptableSegmentationModel",
    "PromptableSegmentationResult",
    "VideoEmbeddings",
    "VideoSegmentationResult",
    "list_models",
    "load",
    "model_card",
]

TASK = "promptable_segmentation"
PromptLike: TypeAlias = "torch.Tensor | np.ndarray | list[Any] | tuple[Any, ...]"
"""A prompt array: torch tensor, numpy array or nested lists / tuples of numbers."""
ConceptModelId = Literal["clipseg", "clipseg@1", "sam3", "sam3@1", "sam3.1", "sam3.1@1"]
"""Ids of the concept models (text / exemplar prompts): `load` returns a `ConceptSegmentationModel` for them."""
InContextModelId = Literal["insid3-vitl16", "insid3-vitl16@1"]
"""Ids of the in-context models (reference images + masks): `load` returns an `InContextSegmentationModel` for them."""
_LONG_VIDEO = 16  # frames from which the trackers do not depend on the length of a video (their pointer window)
_MULTIMASK = 3  # candidate masks per prompt of SAM / SAM 2 with multimask_output (num_multimask_outputs)
MAX_EXEMPLARS = 256  # fixed: exemplar boxes per call (the box tokens, ROI pooling and attention grow with N)


CONCEPT_THRESHOLD = 0.5  # fixed: SAM 3's default instance score threshold (scores are in [0, 1])


def _threshold(value: object, name: str = "score_threshold") -> float:
    """A score threshold: a number in [0, 1] (the score range; as detection's `score_threshold`)."""
    if not isinstance(value, numbers.Real) or isinstance(value, bool) or not 0 <= float(value) <= 1:
        msg = f"{name} must be a number in [0, 1] (the range of the scores), got {value!r}"
        raise InputError(msg)
    return float(value)


def _boxes_tensor(t: Any) -> Any:  # noqa: ANN401 - tensor or array
    """Box prompts: no boxes (`[]` from a detector that found nothing) become `[0, 4]`; flipped boxes raise."""
    if _numel(t) == 0:
        return t.reshape(0, 4)
    host = isinstance(t, np.ndarray) or t.device.type == "cpu"  # no device sync for a prompt already on the GPU
    if host and t.shape[-1] == 4:  # noqa: PLR2004 - (x0, y0, x1, y1)
        _check_flipped(t.reshape(-1, 4))
    return t


def _numel(t: Any) -> int:  # noqa: ANN401 - tensor or array
    """The number of elements of a tensor or array."""
    return t.size if isinstance(t, np.ndarray) else t.numel()


def _check_flipped(boxes: Any) -> None:  # noqa: ANN401 - tensor or array
    """Raise `InputError` for a box `(x0, y0, x1, y1)` with `x1 < x0` or `y1 < y0` (a flipped box)."""
    flipped = (boxes[:, 2] < boxes[:, 0]) | (boxes[:, 3] < boxes[:, 1])
    if bool(flipped.any()):
        bad = flipped.tolist().index(True)
        msg = f"input_boxes are (x0, y0, x1, y1) with x1 >= x0 and y1 >= y0; box {bad} is {boxes[bad].tolist()}"
        raise InputError(msg)


_PROMPTS = {  # argument -> (prompt kind, dims with the prompt batch P, torch dtype name)
    "input_points": ("points", 3, "float32"),
    "input_labels": ("points", 2, "int64"),
    "input_boxes": ("boxes", 2, "float32"),
    "input_masks": ("masks", 4, "float32"),
}


@dataclass(frozen=True)
class ImageEmbeddings:
    """Image features (HF: `get_image_embeddings`), reusable across prompt calls of the same loaded model.

    `torch.load` of a saved one needs `torch.serialization.safe_globals([ImageEmbeddings])` (or `weights_only=False`
    for your own file); results load once their task module is imported.

    One object per `get_image_embeddings` call; for a batch it holds every image (`len(emb)`), and `emb[i]` is the
    embedding of image `i`. A prompt call takes a single-image embedding.

    Attributes:
        features: The backend's opaque feature tensors, image batch first. MLX keeps these on the CPU for the next
            prompt call. The layout differs per family.
        image_size: `(H, W)` of the embedded image(s).
        model: Versioned model id that computed them.
        backend: The backend that computed them.
        options: Load options that differ from the validated defaults (prompt calls must use the same).
    """

    features: Mapping[str, torch.Tensor]
    image_size: tuple[int, int]
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of images."""
        return int(next(iter(self.features.values())).shape[0])

    def __getitem__(self, i: int) -> ImageEmbeddings:
        """The embedding of image `i`."""
        n = len(self)
        if not -n <= i < n:
            msg = f"image index {i} out of range for {n} embedded image(s)"
            raise IndexError(msg)
        i %= n
        return replace(self, features={k: v[i : i + 1] for k, v in self.features.items()})


@dataclass(frozen=True)
class VideoEmbeddings:
    """Host-backed visual features reusable for a clip's spatial or text prompts on the same backend."""

    features: tuple[torch.Tensor, ...]
    image_size: tuple[int, int]
    model: str
    backend: Backend
    prompts: Literal["spatial", "text"]
    options: Mapping[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        """Number of encoded video frames."""
        return len(self.features)


@dataclass(frozen=True)
class PromptableSegmentationResult(MapOutputs):
    """Masks for a set of prompts on one image, on the model's device.

    `save(path)` writes the mask of a one-prompt, one-mask result (`MapOutputs.save`; `.png` is a 1-bit black / white
    image); for several masks select one: `fastforks.save("m.png", result.masks[p, m])`.

    `P` (prompt batch) is present if the prompts had it (`input_points [P, N, 2]`, `input_boxes [P, 4]`, ...), `M` is
    3 for `multimask_output=True` (SAM / SAM 2: three candidate masks per prompt), else 1.

    Attributes:
        masks: `[P, M, H, W]` bool masks at the input size (logits upsampled and thresholded at 0, as the original
            `postprocess_masks` + `mask_threshold`; HF `post_process_masks`).
        iou_scores: `[P, M]` float32 predicted mask IoU (HF: `iou_scores`).
        pred_masks: `[P, M, h, w]` float32 low-resolution mask logits (HF `pred_masks`, without the image batch);
            pass one as `input_masks` (`[P, 1, h, w]`) to refine.
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
    """

    masks: torch.Tensor
    iou_scores: torch.Tensor
    pred_masks: torch.Tensor
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)

    _save_fields = ("masks",)


@dataclass(frozen=True)
class ConceptVideoFrame(NumpyOutputs):
    """Text-prompted instances in one video frame, in ascending track ID order.

    ids are stable zero-based track IDs. scores are the detector probabilities at first observation.
    boxes_xywh are normalized to the frame size and enclose each mask before overlap resolution.
    masks are disjoint boolean arrays of shape [objects, height, width]. All fields reside on the CPU.
    """

    ids: torch.Tensor
    scores: torch.Tensor
    boxes_xywh: torch.Tensor
    masks: torch.Tensor


@dataclass(frozen=True)
class VideoSegmentationResult(NumpyOutputs):
    """Masks of the objects prompted on frame 0, for every frame of a video, on the CPU.

    The CPU, not the model's device: the result grows with the video length, the device memory does not.

    `P` (objects) is present if the prompts had it (`input_points [P, N, 2]`, `input_boxes [P, 4]`,
    `input_masks [P, H, W]`).

    Attributes:
        masks: `[T, P, H, W]` bool masks at the video size (the original `propagate_in_video` masks `> 0`).
        pred_masks: `[T, P, h, w]` float32 low-resolution mask logits (after the original small-hole filling).
        object_score_logits: `[T, P]` float32 object presence logits (`> 0`: the object is visible).
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
    """

    masks: torch.Tensor
    pred_masks: torch.Tensor
    object_score_logits: torch.Tensor
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConceptSegmentationResult(Instances):
    """Every instance of a concept prompt in one image (SAM 3), sorted by descending score, on the model's device.

    The fields are those of `fastforks._core.instances.Instances`; the names are the keys of the Hugging Face
    transformers SAM 3 `post_process_instance_segmentation` dicts. `labels` is `None` and `class_names` empty, except
    for a list of texts: these are then the `class_names`, and `labels` index them. `masks` are `[N, H, W]` bool at
    the input size.

    Attributes:
        pred_masks: `[N, h, w]` float32 mask logits at the network's size (`masks`: resized to the input size, `> 0`).
            Their sigmoid is CLIPSeg's heat map.
    """

    pred_masks: torch.Tensor | None = None

    _per_instance = (*Instances._per_instance, "pred_masks")  # noqa: SLF001 - the parent's class attribute


@dataclass(frozen=True)
class MaskGenerationResult(Instances):
    """The objects `generate_masks` finds without a prompt, best first, on the model's device.

    `scores` are the predicted IoU, `labels` is `None`, `class_names` is empty. Masks can lie within each other (a
    wheel and its car). `save("masks.json")` writes COCO run lengths.

    Attributes:
        stability_scores: `[N]` float32 share of the mask that stays if its logit threshold rises from -1 to 1
            (upstream `stability_score`; measured on at most 1024 pixels along the longer side).
    """

    stability_scores: torch.Tensor | None = None

    _per_instance = (*Instances._per_instance, "stability_scores")  # noqa: SLF001 - the parent's class attribute


@dataclass(frozen=True)
class InContextSegmentationResult(MapOutputs):
    """The target-image mask of an in-context call (INSID3), on the model's device.

    Attributes:
        masks: `[H, W]` bool mask at the target image size.
        similarity: `[h, w]` float32 cosine similarity of each target patch to the reference prototype (after the
            positional debiasing; `> 0` is the forward match), at the backbone's patch grid.
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
    """

    masks: torch.Tensor
    similarity: torch.Tensor
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)

    _save_fields = ("masks",)


class PromptableSegmentationModel(core.Model):
    """A loaded promptable segmentation model: embed an image once, then segment it with prompts.

    SAM / SAM 2 take point / box / mask prompts and return masks per prompt; SAM 3 takes a concept prompt (`text=`
    and / or exemplar boxes `input_boxes=`, positive or negative) and returns every instance of it, or points / a mask
    as SAM 2. `generate_masks` finds the objects of an image without a prompt.

    Besides the attributes of `fastforks.Model`:

    Attributes:
        prompts: Prompt kinds the model takes (`"points"`, `"boxes"`, `"masks"`; `"text"`: a concept model, whose
            `"boxes"` are exemplar boxes).
    """

    _list_images = 1
    _per_input = ("input_points", "input_labels", "input_boxes", "input_masks")

    _runner: Runner

    def __init__(self, runner: Runner, backend: Backend, options: Mapping[str, Any]) -> None:
        """Wrap a runner (built by `load`)."""
        super().__init__(runner, backend, options)
        self.prompts = runner.prompts

    def get_image_embeddings(self, image: ImageLike) -> ImageEmbeddings:
        """Compute the image features once (the expensive part); prompt calls on them are cheap.

        Args:
            image: Image (path, PIL, numpy HWC, torch CHW; see `fastforks._core.image`). A batch (`BHWC` / `BCHW`)
                gives one object holding every image; index it (`emb[i]`) for the prompt calls. The encoder runs
                in chunks of the runner's batch size (one image at a time for SAM / SAM 2).

        Raises:
            InputError: Unsupported or too small image.
        """
        emb = self._embed_tensor(self._to_batch(image), reusable=True)
        if self._device is arrays.HOST and arrays.get_outputs() == "torch":  # an array runner: tensors as before
            return replace(emb, features=arrays.convert(dict(emb.features), "torch"))
        return emb

    def _to_batch(self, image: ImageLike) -> torch.Tensor:
        """`image` as a checked `[B, 3, H, W]` batch on the device."""
        x = to_rgb_batch(image, self._device, keep_uint8=self._runner.uint8_input)
        self._check_size(x)
        return x

    def _embed_tensor(self, x: torch.Tensor, *, reusable: bool = False) -> ImageEmbeddings:
        """The image encoder on a batch from `_to_batch`."""
        size = (int(x.shape[-2]), int(x.shape[-1]))
        with self._session():
            embed = self._runner.embed_for_prompts if reusable else self._runner.embed
            parts = self._steps(lambda part: embed(x[part]), x.shape, self._runner.batch)
        features = parts[0] if len(parts) == 1 else {k: arrays.cat([p[k] for p in parts]) for k in parts[0]}
        return ImageEmbeddings(features, size, self.variant.ref, self.backend, self.options)

    @overload
    def __call__(
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        input_points: PromptLike | None = None,
        input_labels: PromptLike | None = None,
        input_boxes: PromptLike | None = None,
        input_masks: PromptLike | None = None,
        multimask_output: bool = True,
        text: None = None,
    ) -> PromptableSegmentationResult: ...

    @overload
    def __call__(
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        text: str | Sequence[str],
        input_boxes: PromptLike | None = None,
        input_boxes_labels: PromptLike | None = None,
        score_threshold: float | None = None,
    ) -> ConceptSegmentationResult: ...

    @overload
    def __call__(
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        input_boxes: PromptLike,
        input_boxes_labels: PromptLike,
        score_threshold: float | None = None,
    ) -> ConceptSegmentationResult: ...

    def __call__(  # noqa: PLR0913 - one argument per prompt kind (HF names)
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        input_points: PromptLike | None = None,
        input_labels: PromptLike | None = None,
        input_boxes: PromptLike | None = None,
        input_masks: PromptLike | None = None,
        multimask_output: bool = True,
        text: str | Sequence[str] | None = None,
        input_boxes_labels: PromptLike | None = None,
        score_threshold: float | None = None,
    ) -> PromptableSegmentationResult | ConceptSegmentationResult:
        """Segment one image with prompts (HF `SamModel` / `Sam3Model` argument names, one image).

        Concept models (`"text"` in `prompts`, SAM 3) take `text` and / or exemplar `input_boxes` (+
        `input_boxes_labels`) and return every instance of the concept; the other models take point / box / mask
        prompts and return masks per prompt. SAM 3 also takes points and / or a mask, without text or boxes, and
        then returns masks per prompt as SAM 2.

        Args:
            image: One image, or its `get_image_embeddings` (reuse it for many prompt calls).
            input_points: `[P, N, 2]` (or `[N, 2]`) point `(x, y)` in pixels of the input image.
            input_labels: `[P, N]` (or `[N]`) point labels: 1 foreground, 0 background, -1 padding.
            input_boxes: `[P, 4]` (or `[4]`) box `(x0, y0, x1, y1)` in pixels of the input image. Concept models:
                exemplar boxes `[N, 4]` (or `[4]`), alone (the original text "visual") or with `text`: the call
                finds every object like the one in the box, never only the object in it.
            input_masks: `[P, 1, h, w]` (or `[1, h, w]`) low-resolution mask logits, e.g. a previous `pred_masks`.
            multimask_output: Three candidate masks per prompt (best for a single ambiguous point) instead of one.
            text: Concept prompt (SAM 3, the original `set_text_prompt`), e.g. `"yellow school bus"`. Several, e.g.
                `["car", "person"]`: one result with `labels` and `class_names`; the image is encoded once, and each
                concept is found by itself, so two of them may claim the same object.
            input_boxes_labels: Concept models: `[N]` (or a scalar) exemplar labels, 1 positive, 0 negative
                (default: all positive).
            score_threshold: Concept models: keep instances scoring above this, in [0, 1] (default 0.5, as the
                original `confidence_threshold`); `result.options["score_threshold"]` records the one used.

        Returns:
            The masks; `P` is dropped if no prompt had it, and an empty prompt batch (`P = 0`, e.g. boxes `[0, 4]`)
            gives an empty result. Concept models: the instances.

        Raises:
            InputError: Unsupported image, missing / inconsistent / unsupported prompts, or embeddings of another
                model.
        """
        given = {
            "input_points": input_points,
            "input_labels": input_labels,
            "input_boxes": input_boxes,
            "input_masks": input_masks,
        }
        given = {k: v for k, v in given.items() if v is not None}
        concept = {"text": text, "input_boxes_labels": input_boxes_labels, "score_threshold": score_threshold}
        if text is not None:
            msg = f"{self.variant.ref} takes no text prompts (takes: {sorted(self.prompts)})"
            raise InputError(msg)
        if extra := sorted(k for k, v in concept.items() if v is not None):
            msg = f"{self.variant.ref} is not a concept model: {extra} apply to text / exemplar prompts only"
            raise InputError(msg)
        return self._masks(image, given, multimask=multimask_output)

    def _masks(
        self, image: ImageLike | ImageEmbeddings, given: dict[str, PromptLike], *, multimask: bool
    ) -> PromptableSegmentationResult:
        """The masks of point / box / mask prompts."""
        prompts, batched = self._prompts(given)
        # the point check reads the caller's (host) arrays: on the device copies it waited for the image encoder
        # (six host syncs), so the prompt decoder could not be launched while the encoder ran
        numeric = self._numeric
        host = {k: numeric(k, given[k], _PROMPTS[k][2]) for k in ("input_points", "input_labels") if k in prompts}
        emb = self._embedding(image)
        _check_points_in_image(host, emb.image_size, stacklevel=5)
        p = next(iter(prompts.values())).shape[0]
        if p == 0:  # an empty prompt batch (e.g. a detector found nothing): an empty result, no model run
            return self._no_masks(emb, multimask)
        with self._session():
            out = self._predict(self._features(emb), emb.image_size, prompts, multimask=multimask)
            m = out["iou_scores"].shape[-1] if "iou_scores" in out and multimask else 1
            self._check_outputs(out, {"pred_masks": (p, m, *self._runner.mask_size), "iou_scores": (p, m)})
            low = arrays.float32(out["pred_masks"])
            masks = self._runner.binary_masks(low, emb.image_size)
            if (c := self._runner.low_res_clamp) is not None:
                low = low.clip(-c, c)
        maps = {"masks": masks, "iou_scores": arrays.float32(out["iou_scores"]), "pred_masks": low}
        if not batched:
            maps = {k: v[0] for k, v in maps.items()}
        return PromptableSegmentationResult(
            maps["masks"], maps["iou_scores"], maps["pred_masks"], self.variant.ref, self.backend, self.options
        )

    def _predict(
        self, features: dict[str, Any], size: tuple[int, int], prompts: Mapping[str, Any], *, multimask: bool
    ) -> dict[str, Any]:
        """`Runner.predict` on even groups of at most `prompt_batch` prompts."""

        def decode(part: slice) -> dict[str, Any]:
            points, labels, boxes, masks = (None if (t := prompts.get(k)) is None else t[part] for k in _PROMPTS)
            return self._runner.predict(
                features, size, points=points, labels=labels, boxes=boxes, masks=masks, multimask=multimask
            )

        p = len(next(iter(prompts.values())))
        groups = -(-p // self._runner.prompt_batch)
        outs = self._steps(decode, (p, *size), -(-p // groups))
        return outs[0] if len(outs) == 1 else {k: arrays.cat([o[k] for o in outs]) for k in outs[0]}

    def generate_masks(
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        points_per_side: int = 32,
        pred_iou_thresh: float | None = None,
        stability_score_thresh: float | None = None,
    ) -> MaskGenerationResult:
        """Find the objects of an image without a prompt (the original `SamAutomaticMaskGenerator`, without crops).

        ```python
        r = model.generate_masks("street.jpg")
        r.masks  # [N, H, W] bool, best first; r.boxes [N, 4], r.scores [N]
        ```

        A grid of points gives three masks each; those with a high predicted IoU and a stable outline are kept, and of
        two whose boxes overlap by more than 0.7 the better one. The points run in groups, so the memory does not grow
        with their number. The result holds `N * H * W` bytes: shrink very large photos first.

        Args:
            image: One image, or its `get_image_embeddings`.
            points_per_side: The grid has this many points along each side. More find smaller objects; the time grows
                with the square.
            pred_iou_thresh: Keep masks with a predicted IoU above this (default: the original's, 0.88;
                EfficientViT-SAM, SAM 2, EdgeTAM and SAM 3: 0.8).
            stability_score_thresh: Keep masks at least this stable, see `MaskGenerationResult` (default: the
                original's, 0.95; EfficientViT-SAM: 0.85).

        Raises:
            InputError: A model without point prompts or on MLX, an unsupported image, or an option out of range.
        """
        if "points" not in self.prompts:
            msg = f"{self.variant.ref} cannot generate masks: it takes no point prompts (takes: {sorted(self.prompts)})"
            raise InputError(msg)
        if self._device is arrays.HOST:
            msg = "generate_masks does not run on MLX: load the model with device='mps' or device='cpu'"
            raise InputError(msg)
        if not isinstance(points_per_side, int) or isinstance(points_per_side, bool) or points_per_side < 1:
            msg = f"points_per_side must be a positive integer, got {points_per_side!r}"
            raise InputError(msg)
        runner = self._runner
        min_iou = runner.min_iou if pred_iou_thresh is None else _threshold(pred_iou_thresh, "pred_iou_thresh")
        stable = runner.min_stability
        if stability_score_thresh is not None:
            stable = _threshold(stability_score_thresh, "stability_score_thresh")
        emb = self._embedding(image)
        from fastforks.promptable_segmentation import _generate  # noqa: PLC0415 - it imports torch

        size = emb.image_size
        with self._session():
            features = self._features(emb)
            points = _generate.point_grid(points_per_side, size, self._device)[:, None]
            labels = torch.ones(points.shape[:2], dtype=torch.int64, device=self._device)

            def find(part: slice) -> dict[str, torch.Tensor]:
                out = runner.predict(
                    features, size, points=points[part], labels=labels[part], boxes=None, masks=None, multimask=True
                )
                low, scores = out["pred_masks"], out["iou_scores"]
                return _generate.candidates(low, scores, size, runner.upsample, min_score=min_iou, min_stability=stable)

            parts = self._steps(find, (len(points), *size), runner.prompt_batch)
            found = {k: torch.cat([p.pop(k) for p in parts]) for k in ("boxes", "scores", "stability", "logits")}
            keep = _generate.distinct(found["boxes"], found["scores"])
            low = found.pop("logits")[keep].float()
            if len(keep):
                masks = runner.binary_masks(low[:, None], size)[:, 0]
            else:  # nothing found: no zero-batch interpolation
                masks = torch.zeros((0, *size), dtype=torch.bool, device=self._device)
            boxes = _generate.mask_boxes(masks)
        result = MaskGenerationResult(
            boxes,
            found["scores"][keep],
            None,
            masks,
            (),
            self.variant.ref,
            self.backend,
            self.options,
            stability_scores=found["stability"][keep],
        )
        return self._finish(result, arrays.get_outputs())

    def get_video_embeddings(
        self,
        frames: VideoLike,
        *,
        prompts: Literal["spatial", "text"] = "spatial",
    ) -> VideoEmbeddings:
        """Encode a SAM 2, SAM 3 or SAM 3.1 clip once for repeated video prompts.

        Use spatial features for `video`, or SAM 3.1 text features for `concept_video`.
        These modes follow the respective predictor's frame preprocessing. Features live in host memory for the
        lifetime of the returned object. Budget 16 MiB per frame for SAM 2 or about 10 MiB for SAM 3 and
        SAM 3.1 with the float16 CUDA backend.
        """
        if not self._runner.video_embeddings:
            msg = f"{self.variant.ref} on {self.backend} does not support reusable video embeddings"
            raise InputError(msg)
        if prompts not in ("spatial", "text"):
            msg = "video embedding prompts must be 'spatial' or 'text'"
            raise InputError(msg)
        if prompts == "text" and not self._runner.text_video:
            msg = f"{self.variant.ref} does not support text video prompts"
            raise InputError(msg)
        if isinstance(frames, VideoEmbeddings):
            msg = "get_video_embeddings expects raw frames"
            raise InputError(msg)
        frame, count, size = self._video_frames(frames)
        with self._session():
            features = self._runner.embed_video(frame, count, text=prompts == "text")
        return VideoEmbeddings(features, size, self.variant.ref, self.backend, prompts, self.options)

    def _video_frames(
        self, frames: VideoLike | VideoEmbeddings, *, text: bool = False
    ) -> tuple[Callable[[int], torch.Tensor], int, tuple[int, int]]:
        if isinstance(frames, VideoEmbeddings):
            if (
                not self._runner.video_embeddings
                or frames.model != self.variant.ref
                or frames.backend != self.backend
                or dict(frames.options) != dict(self.options)
            ):
                msg = "video embeddings must come from the same model, backend and load options"
                raise InputError(msg)
            if frames.prompts != ("text" if text else "spatial"):
                msg = "video embeddings use different prompt preprocessing"
                raise InputError(msg)
            if not len(frames):
                msg = "video embeddings contain no frames"
                raise InputError(msg)
            return StoredVideoFrames(frames.features, self._runner.ctx.device), len(frames), frames.image_size
        frames = read_ahead(video_frames(frames))
        n = len(frames)
        first = self._frame(frames, 0, keep_uint8=self._runner.uint8_input)
        size = (int(first.shape[-2]), int(first.shape[-1]))

        def frame(t: int) -> torch.Tensor:
            x = first if t == 0 else self._frame(frames, t, keep_uint8=self._runner.uint8_input)
            if tuple(x.shape[-2:]) != size:
                msg = f"video frames must have one size: frame 0 is {size}, frame {t} is {tuple(x.shape[-2:])}"
                raise InputError(msg)
            return x

        return frame, n, size

    def video(
        self,
        frames: VideoLike | VideoEmbeddings,
        *,
        input_points: PromptLike | None = None,
        input_labels: PromptLike | None = None,
        input_boxes: PromptLike | None = None,
        input_masks: PromptLike | None = None,
    ) -> VideoSegmentationResult:
        """Track objects prompted on the first frame through a video.

        SAM 2 and SAM 3 initialize one object per prompt on frame 0 and propagate forward, encoding each
        frame once. SAM 3.1 on PyTorch packs simultaneously supplied masks into groups of up to 16 objects.

        Args:
            frames: The frames in order: a sequence of images (paths, PIL, numpy HWC, torch CHW; one size), or a
                `[T, H, W, 3]` numpy / `[T, 3, H, W]` torch batch, or a folder of images.
            input_points: `[P, N, 2]` (or `[N, 2]`) point `(x, y)` in pixels of frame 0.
            input_labels: `[P, N]` (or `[N]`) point labels: 1 foreground, 0 background, -1 padding.
            input_boxes: `[P, 4]` (or `[4]`) box `(x0, y0, x1, y1)` in pixels of frame 0.
            input_masks: `[P, H, W]` (or `[H, W]`) binary masks of frame 0 (nonzero = object), instead of points /
                boxes.

        Returns:
            The masks per frame and object; `P` is dropped if no prompt had it.

        Raises:
            InputError: The model does not track video, an empty or mixed-size video, or missing / inconsistent
                prompts.
        """
        (frame, n, size), prompts, batched = self._video_call(
            frames, points=input_points, labels=input_labels, boxes=input_boxes, masks=input_masks
        )
        with self._session():
            out = self._runner.track(frame, n, size, **prompts)
        return self._video_result(out if batched else {k: v[:, 0] for k, v in out.items()})

    def iter_video(
        self,
        frames: VideoLike | VideoEmbeddings | Iterator[ImageLike],
        *,
        input_points: PromptLike | None = None,
        input_labels: PromptLike | None = None,
        input_boxes: PromptLike | None = None,
        input_masks: PromptLike | None = None,
    ) -> Iterator[VideoSegmentationResult]:
        """`video`, one result per frame while it runs: for long videos and live input.

        ```python
        for r in model.iter_video(camera(), input_boxes=[[425, 600, 700, 875]]):
            show(r.masks)  # [P, H, W] of the next frame
        ```

        Args:
            frames: As `video`, or an iterator of images: read one ahead, in a worker thread, until it ends.
            input_points: As `video`, on the first frame.
            input_labels: As `video`.
            input_boxes: As `video`.
            input_masks: As `video`.

        Returns:
            An iterator of each frame's `VideoSegmentationResult`, whose fields have no `T`. On CUDA a result comes
            two frames after its frame. The model can be used for other calls in between.

        Raises:
            InputError: As `video`.
        """
        if isinstance(frames, Iterator):
            first = list(itertools.islice(frames, _LONG_VIDEO))
            known = len(first) < _LONG_VIDEO or not self._runner.streams_video
            frames = [*first, *frames] if known else cast("Any", Arriving(itertools.chain(first, frames)))
        (frame, n, size), prompts, batched = self._video_call(
            frames, points=input_points, labels=input_labels, boxes=input_boxes, masks=input_masks
        )
        rows = self._runner.track_frames(frame, n, size, **prompts)
        if self._runner.streams_video:
            from fastforks.shared.host_copies import host_frames  # noqa: PLC0415 - it imports torch

            rows = host_frames(rows)
        return (
            self._video_result(row if batched else {k: v[0] for k, v in row.items()})
            for row in stepped(rows, self._session)
        )

    def _video_result(self, out: dict[str, Any]) -> VideoSegmentationResult:
        result = VideoSegmentationResult(
            out["masks"], out["pred_masks"], out["object_score_logits"], self.variant.ref, self.backend, self.options
        )
        return self._finish(result, arrays.get_outputs())

    def _video_call(
        self,
        frames: VideoLike | VideoEmbeddings,
        *,
        points: PromptLike | None,
        labels: PromptLike | None,
        boxes: PromptLike | None,
        masks: PromptLike | None,
    ) -> tuple[tuple[Callable[[int], torch.Tensor], int, tuple[int, int]], dict[str, Any], bool]:
        """The checked arguments of `Runner.track`: the video, its prompts, and whether they have a `P`."""
        if not self._runner.video:
            msg = f"{self.variant.ref} does not track video"
            raise InputError(msg)
        video = self._video_frames(frames)
        size = video[2]
        given: dict[str, Any] = {}
        if masks is not None:
            if any(v is not None for v in (points, labels, boxes)):
                msg = "video takes input_masks or input_points / input_boxes, not both"
                raise InputError(msg)
            m = self._numeric("input_masks", masks, "float32", keep_bytes=True)
            batched = m.ndim == 3  # noqa: PLR2004 - [P, H, W]
            if m.ndim not in {2, 3} or tuple(m.shape[-2:]) != size:
                msg = f"input_masks must be [P, H, W] (or [H, W]) at the frame size {size}, got {tuple(m.shape)}"
                raise InputError(msg)
            m = m if batched else m[None]
            if self._device is arrays.HOST:
                binary = m.astype(np.bool_, copy=False)
                given["input_masks"] = binary if self._runner.compact_video_masks else binary.astype(np.float32)
            else:
                given["input_masks"] = m.to(self._device).ne(0)
        else:
            prompts = {"input_points": points, "input_labels": labels, "input_boxes": boxes}
            kinds = self._runner.video_prompts or self.prompts
            given, batched = self._prompts({k: v for k, v in prompts.items() if v is not None}, kinds)
            _check_points_in_image(given, size)
        if next(iter(given.values())).shape[0] == 0:
            msg = "video needs at least one object prompt"
            raise InputError(msg)
        return video, {k: given.get(f"input_{k}") for k in ("points", "labels", "boxes", "masks")}, batched

    def _concept(
        self,
        image: ImageLike | ImageEmbeddings,
        text: str | Sequence[str] | None,
        given: dict[str, PromptLike],
        labels: PromptLike | None,
        score_threshold: float | None,
    ) -> ConceptSegmentationResult:
        if text is not None and not isinstance(text, str):
            return self._concepts(image, text, given, labels, score_threshold)
        boxes = self._concept_prompt(text, given, labels)
        threshold = CONCEPT_THRESHOLD if score_threshold is None else _threshold(score_threshold)
        options = core.ReadOnlyDict(self.options, score_threshold=threshold)  # the one used, also the default
        ex_boxes, ex_labels = self._check_exemplars(boxes, labels, text)  # before the (expensive) image encoder
        x = None
        if isinstance(image, ImageEmbeddings):
            size = image.image_size
        else:  # the image size is known before the encoder runs
            if is_batch(image):
                msg = "prompt calls take one image; use get_image_embeddings() for a batch and call once per emb[i]"
                raise InputError(msg)
            x = self._to_batch(image)
            size = (int(x.shape[-2]), int(x.shape[-1]))
        ex_boxes = _normalised(ex_boxes, size)
        direct = x is not None and self._runner.direct_concepts and threshold > 0
        emb = None if direct else self._embedding(image if x is None else self._embed_tensor(x))
        h, w = size
        host = self._device is arrays.HOST  # an array runner: NumPy in and out
        with self._session():
            if emb is None:
                assert x is not None  # noqa: S101 - only a fresh image can skip embedding
                out: dict[str, Any] = self._runner.image_concepts(x, text, ex_boxes, ex_labels, threshold=threshold)
            else:
                out = self._runner.selected_concepts(
                    self._features(emb), text, ex_boxes, ex_labels, threshold=threshold
                )
            del emb, x
            if host:
                boxes: Any = out["boxes"] * np.array([w, h, w, h], np.float32)
            else:
                boxes = out["boxes"] * device_tensor([w, h, w, h], device=self._device, dtype=torch.float32)
            if len(boxes):
                masks = self._runner.binary_masks(out["pred_masks"][:, None], (h, w))[:, 0]
            elif host:  # nothing found: no zero-batch interpolation
                masks = cast("Any", np.zeros((0, h, w), np.bool_))
            else:
                masks = torch.zeros((0, h, w), dtype=torch.bool, device=self._device)
        return ConceptSegmentationResult(
            boxes, out["scores"], None, masks, (), self.variant.ref, self.backend, options, pred_masks=out["pred_masks"]
        )

    def _concepts(
        self,
        image: ImageLike | ImageEmbeddings,
        texts: Sequence[str],
        given: dict[str, PromptLike],
        labels: PromptLike | None,
        score_threshold: float | None,
    ) -> ConceptSegmentationResult:
        """Every text on one embedding, as one result."""
        texts = tuple(texts)
        if not texts:
            msg = "text is an empty list: pass at least one concept"
            raise InputError(msg)
        if "input_boxes" in given:
            msg = "exemplar input_boxes belong to one concept: pass them with one text, not with a list"
            raise InputError(msg)
        for text in texts:  # before the (expensive) image encoder
            self._concept_prompt(text, given, labels)
        emb = self._embedding(image)
        found = [self._concept(emb, text, given, labels, score_threshold) for text in texts]
        counts = np.repeat(np.arange(len(texts)), [len(r) for r in found])
        host = self._device is arrays.HOST
        whole = replace(
            found[0],
            labels=counts if host else device_tensor(counts, device=self._device),
            class_names=texts,
            **{k: arrays.cat([getattr(r, k) for r in found]) for k in ("boxes", "scores", "masks", "pred_masks")},
        )
        order = np.argsort(-whole.scores, kind="stable") if host else whole.scores.argsort(descending=True, stable=True)
        return whole[cast("Any", order)]

    def _concept_prompt(
        self, text: str | None, given: dict[str, PromptLike], labels: PromptLike | None
    ) -> PromptLike | None:
        """Check the prompt before converting an image or running the encoder."""
        if other := sorted(set(given) - {"input_boxes"}):
            msg = f"{self.variant.ref} takes text and / or exemplar input_boxes, not {other}"
            if self._runner.video_prompts:  # SAM 3 on MLX
                msg += "; clicks on images do not run on MLX: load the model with device='mps' or device='cpu'"
            raise InputError(msg)
        boxes = given.get("input_boxes")
        if text is None and boxes is None:
            msg = "no prompt given: pass text and / or exemplar input_boxes"
            raise InputError(msg)
        if text is not None and (not isinstance(text, str) or not text.strip()):
            msg = f"text must be a non-empty string, got {text!r}"
            raise InputError(msg)
        if boxes is None and labels is not None:
            msg = "input_boxes_labels needs input_boxes"
            raise InputError(msg)
        return boxes

    def _check_exemplars(
        self, boxes: PromptLike | None, labels: PromptLike | None, text: str | None
    ) -> tuple[Any, Any]:
        """Checked exemplar boxes `[N, 4]` in pixels and labels `[N]` (int64) on the host; `None` for no boxes.

        CPU tensors, or NumPy arrays for an array runner.

        Raises:
            InputError: Not a `boxes` model, bad shape / labels, more than `MAX_EXEMPLARS` boxes, a box with
                `x1 <= x0` or `y1 <= y0`, or an empty box set without text.
        """
        if boxes is None:
            return None, None
        if "boxes" not in self.prompts:
            msg = f"{self.variant.ref} takes no boxes prompts (takes: {sorted(self.prompts)})"
            raise InputError(msg)
        host = self._device is arrays.HOST
        b = self._numeric("input_boxes", boxes, "float32")
        b = b if host else b.cpu()
        if _numel(b) == 0:  # an empty exemplar set (e.g. a detector found nothing)
            b = b.reshape(0, 4)
        elif b.ndim == 1:
            b = b[None]
        if b.ndim != 2 or b.shape[-1] != 4:  # noqa: PLR2004 - (x0, y0, x1, y1)
            msg = f"input_boxes (exemplars of one image) must be [N, 4] or [4], got shape {tuple(b.shape)}"
            raise InputError(msg)
        n = b.shape[0]
        if n > MAX_EXEMPLARS:
            msg = f"at most {MAX_EXEMPLARS} exemplar boxes per call, got {n}"
            raise InputError(msg)
        lab = None if labels is None else _exemplar_labels(labels, n, self._numeric)
        bad = ((b[:, 2] <= b[:, 0]) | (b[:, 3] <= b[:, 1])).tolist()
        if True in bad:
            i = bad.index(True)
            msg = f"input_boxes need x1 > x0 and y1 > y0; box {i} is {b[i].tolist()}"
            raise InputError(msg)
        if n == 0:
            if text is None:
                msg = "input_boxes is empty and no text given: pass at least one exemplar box or text"
                raise InputError(msg)
            return None, None
        return b, lab

    def _embedding(self, image: ImageLike | ImageEmbeddings) -> ImageEmbeddings:
        """The single-image embedding of a prompt call (computed if `image` is an image)."""
        emb = image if isinstance(image, ImageEmbeddings) else self._embed_one(image)
        if emb.model != self.variant.ref or emb.backend != self.backend or dict(emb.options) != dict(self.options):
            msg = (
                f"embeddings of {emb.model} ({emb.backend.mode}, options {dict(emb.options)}, checkpoint "
                f"{list(emb.backend.checkpoint) or 'recorded'}) used with {self.variant.ref} ({self.backend.mode}, "
                f"options {dict(self.options)}, checkpoint {list(self.backend.checkpoint) or 'recorded'}); "
                "embed with this model"
            )
            raise InputError(msg)
        if len(emb) != 1:
            msg = f"prompt calls take one image; these embeddings hold {len(emb)}: pass emb[i]"
            raise InputError(msg)
        return emb

    def _embed_one(self, image: ImageLike) -> ImageEmbeddings:
        if is_batch(image):
            msg = "prompt calls take one image; use get_image_embeddings() for a batch and call once per emb[i]"
            raise InputError(msg)
        return self._embed_tensor(self._to_batch(image))

    def _features(self, emb: ImageEmbeddings) -> dict[str, Any]:
        """The feature maps of `emb` as the runner takes them (an array runner: NumPy, also from torch embeddings)."""
        if self._device is arrays.HOST:
            return {k: arrays.to_numpy(v) for k, v in emb.features.items()}
        return dict(emb.features)

    def _no_masks(self, emb: ImageEmbeddings, multimask: bool) -> PromptableSegmentationResult:  # noqa: FBT001
        """The result of an empty prompt batch (`P = 0`): `[0, M, H, W]` masks, `[0, M]` scores."""
        m, (h, w), (mh, mw) = _MULTIMASK if multimask else 1, emb.image_size, self._runner.mask_size
        shapes = ((0, m, h, w), (0, m), (0, m, mh, mw))
        empty: list[Any]
        if self._device is arrays.HOST:  # an array runner
            empty = [np.zeros(s, t) for s, t in zip(shapes, (np.bool_, np.float32, np.float32), strict=True)]
        else:
            empty = [torch.zeros(shapes[0], dtype=torch.bool, device=self._device)]
            empty += [torch.zeros(s, device=self._device) for s in shapes[1:]]
        return PromptableSegmentationResult(*empty, self.variant.ref, self.backend, self.options)

    def _prompts(
        self, given: dict[str, PromptLike], kinds: frozenset[str] | None = None
    ) -> tuple[dict[str, torch.Tensor], bool]:
        """Prompt arrays as tensors on the device with a leading `P`, and whether the caller passed `P`.

        `kinds`: the prompt kinds allowed (default: the model's `prompts`).

        An empty prompt batch (`P = 0`, e.g. `input_boxes` `[0, 4]`) is kept (the call returns an empty result);
        points with no point per prompt (`[P, 0, 2]`) are dropped, and raise if they were the only prompt.
        """
        if not given:
            msg = "no prompt given: pass input_points + input_labels, input_boxes and / or input_masks (or text)"
            raise InputError(msg)
        if ("input_points" in given) != ("input_labels" in given):
            msg = "input_points and input_labels go together"
            raise InputError(msg)
        kinds = kinds or self.prompts
        out, batched, caller = {}, set(), {}
        for name, value in given.items():
            kind, dims, dtype = _PROMPTS[name]
            if kind not in kinds:
                msg = f"{self.variant.ref} takes no {kind} prompts (takes: {sorted(kinds)})"
                raise InputError(msg)
            t = self._numeric(name, value, dtype)
            if name == "input_boxes":
                t = _boxes_tensor(t)
            caller[name] = tuple(t.shape)
            if name == "input_labels":
                _check_point_labels(value, self._device)
            if t.ndim not in {dims, dims - 1}:
                msg = f"{name} must have {dims} (or {dims - 1}, without P) dims, got shape {tuple(t.shape)}"
                raise InputError(msg)
            batched.add(t.ndim == dims)
            out[name] = _upload(t if t.ndim == dims else t[None], self._device)
        self._check_prompt_shapes(out, caller)
        points = out.get("input_points")
        if points is not None and points.shape[0] and not points.shape[1]:  # P prompts with no point each
            del out["input_points"], out["input_labels"]
            if not out:
                msg = f"no prompt given: input_points has no points (shape {caller['input_points']})"
                raise InputError(msg)
        return out, True in batched

    def _numeric(self, name: str, value: PromptLike, dtype: str, *, keep_bytes: bool = False) -> Any:  # noqa: ANN401 - tensor or array
        """`_numeric` as the runner takes it: a tensor, or a NumPy array for an array runner (without torch)."""
        return (_host_numeric if self._device is arrays.HOST else _numeric)(name, value, dtype, keep_bytes=keep_bytes)

    def _check_prompt_shapes(self, p: dict[str, torch.Tensor], caller: dict[str, tuple[int, ...]]) -> None:
        """Check the batched prompts `p`; errors name the shapes the caller passed (`caller`)."""
        shapes = {k: tuple(v.shape) for k, v in p.items()}
        if len({s[0] for s in shapes.values()}) != 1:
            msg = f"prompts disagree on the prompt batch P: {caller}"
            raise InputError(msg)
        want = {"input_points": (2,), "input_boxes": (4,), "input_masks": (1, *self._runner.mask_size)}
        for k, tail in want.items():
            if k in shapes and shapes[k][-len(tail) :] != tail:
                msg = f"{k} must end in {tail}, got shape {caller[k]}"
                raise InputError(msg)
        if "input_points" in shapes and shapes["input_labels"] != shapes["input_points"][:2]:
            msg = f"input_labels {caller['input_labels']} must be input_points {caller['input_points']} without the 2"
            raise InputError(msg)


class ConceptSegmentationModel(PromptableSegmentationModel):
    """A loaded concept model (SAM 3, CLIPSeg; `load` of a `ConceptModelId`): text and / or exemplar boxes -> instances.

    The same model as `PromptableSegmentationModel` with calls typed as `ConceptSegmentationResult`, or, for the points
    and masks SAM 3 also takes, as `PromptableSegmentationResult`.
    """

    def concept_video(
        self,
        frames: VideoLike | VideoEmbeddings,
        *,
        text: str,
        max_objects: int = 16,
    ) -> tuple[ConceptVideoFrame, ...]:
        """Track instances of a text concept throughout a clip, including objects appearing after frame zero.

        SAM 3.1 on PyTorch supports this operation. Each frame has its own set of confirmed IDs.
        max_objects limits the number of simultaneous tracks and defaults to the released predictor's capacity.

        The masks of all frames stay in memory; `iter_concept_video` returns them frame by frame.
        """
        rows = self._concept_rows(frames, text, max_objects)
        kind = arrays.get_outputs()
        with self._session():
            return tuple(arrays.convert(ConceptVideoFrame(**row), kind) for row in rows)

    def iter_concept_video(
        self,
        frames: VideoLike | VideoEmbeddings,
        *,
        text: str,
        max_objects: int = 16,
    ) -> Iterator[ConceptVideoFrame]:
        """`concept_video`, each frame's instances as soon as they are confirmed (15 frames later), for long clips.

        The model can be used for other calls while the iterator is open.
        """
        rows = stepped(self._concept_rows(frames, text, max_objects), self._session)
        return (arrays.convert(ConceptVideoFrame(**row), arrays.get_outputs()) for row in rows)

    def _concept_rows(
        self, frames: VideoLike | VideoEmbeddings, text: str, max_objects: int
    ) -> Iterator[dict[str, torch.Tensor]]:
        if not self._runner.text_video:
            msg = f"{self.variant.ref} on {self.backend} does not support text-prompted video"
            raise InputError(msg)
        if not isinstance(text, str) or not text.strip():
            msg = "text must be a nonempty concept prompt"
            raise InputError(msg)
        if not isinstance(max_objects, int) or isinstance(max_objects, bool) or max_objects < 1:
            msg = "max_objects must be a positive integer"
            raise InputError(msg)
        frame, n, size = self._video_frames(frames, text=True)
        return self._runner.track_concept(frame, n, size, text, max_objects)

    def example_inputs(
        self, height: int | None = None, width: int | None = None, *, batch: int = 1
    ) -> tuple[torch.Tensor, ...]:
        """Example inputs for the module, including CLIPSeg's projected text condition."""
        images = super().example_inputs(height, width, batch=batch)
        if self.card.family != "clipseg":
            return images
        if images[0].shape[-2:] != (352, 352):
            msg = "CLIPSeg's exported image input is the normalized 352x352 network input; export at 352x352"
            raise InputError(msg)
        runner = cast("Any", self._runner)  # CLIPSeg's runner supplies image preprocessing and text projection.
        return runner.pixels(images[0]), runner.condition("object").expand(batch, -1).contiguous()

    @overload
    def __call__(
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        input_points: PromptLike,
        input_labels: PromptLike,
        input_masks: PromptLike | None = None,
        multimask_output: bool = True,
    ) -> PromptableSegmentationResult: ...

    @overload
    def __call__(
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        input_masks: PromptLike,
        multimask_output: bool = True,
    ) -> PromptableSegmentationResult: ...

    @overload
    def __call__(
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        text: str | Sequence[str],
        input_boxes: PromptLike | None = None,
        input_boxes_labels: PromptLike | None = None,
        score_threshold: float | None = None,
    ) -> ConceptSegmentationResult: ...

    @overload
    def __call__(
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        input_boxes: PromptLike,
        input_boxes_labels: PromptLike | None = None,
        score_threshold: float | None = None,
    ) -> ConceptSegmentationResult: ...

    def __call__(  # noqa: PLR0913  # ty: ignore[invalid-method-override] - typed for concept prompts only
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        input_points: PromptLike | None = None,
        input_labels: PromptLike | None = None,
        input_boxes: PromptLike | None = None,
        input_masks: PromptLike | None = None,
        multimask_output: bool = True,
        text: str | Sequence[str] | None = None,
        input_boxes_labels: PromptLike | None = None,
        score_threshold: float | None = None,
    ) -> ConceptSegmentationResult | PromptableSegmentationResult:
        """Segment every instance of a concept: `text` and / or exemplar `input_boxes` (+ `input_boxes_labels`).

        SAM 3 also takes `input_points` + `input_labels` and / or `input_masks` instead, and returns the clicked object
        as SAM 2 does (`PromptableSegmentationResult`, `multimask_output` candidates). A call takes one or the other.
        See `PromptableSegmentationModel.__call__` for the arguments.

        Raises:
            InputError: Unsupported image, missing / inconsistent / unsupported prompts, or embeddings of another
                model.
        """
        given = {"input_points": input_points, "input_labels": input_labels, "input_boxes": input_boxes}
        given = {k: v for k, v in (given | {"input_masks": input_masks}).items() if v is not None}
        if "points" in self.prompts and given.keys() - {"input_boxes"}:
            concept = {"text": text, "input_boxes_labels": input_boxes_labels, "score_threshold": score_threshold}
            concept["input_boxes"] = given.get("input_boxes")
            if both := sorted(k for k, v in concept.items() if v is not None):
                msg = (
                    f"{self.variant.ref} finds either a concept (text and / or exemplar input_boxes: every match) or a"
                    f" clicked object (input_points, input_masks); {both} cannot go with {sorted(given.keys() - both)}"
                )
                raise InputError(msg)
            return self._masks(image, given, multimask=multimask_output)
        return self._concept(image, text, given, input_boxes_labels, score_threshold)


class InContextSegmentationModel(PromptableSegmentationModel):
    """A loaded in-context model (INSID3, `load` of an `InContextModelId`): reference images + masks -> target mask.

    The model segments in a target image whatever the reference masks mark in the reference images (one or more
    shots); no point / box / text prompts.
    """

    _per_input = ()  # the references are shared by the images

    def __call__(  # ty: ignore[invalid-method-override] - in-context prompts only
        self,
        image: ImageLike | ImageEmbeddings,
        *,
        reference_images: ImageLike | ImageEmbeddings | Sequence[ImageLike],
        reference_masks: PromptLike | Sequence[PromptLike],
    ) -> InContextSegmentationResult:
        """Segment the target `image` like the references.

        Args:
            image: The target image, or its `get_image_embeddings`.
            reference_images: One reference image, a list of them, an image batch, or their `get_image_embeddings`.
            reference_masks: One binary mask per reference (nonzero = the concept), each at its reference's size:
                `[H, W]` for one reference, else `[S, H, W]` (references of one size) or a list.

        Returns:
            The target mask.

        Raises:
            InputError: Unsupported image, no references, a mask count or size that does not fit the references, or
                embeddings of another model.
        """
        emb = self._embedding(image)
        refs, sizes = self._references(reference_images)
        masks = _reference_masks(reference_masks, sizes, self._device)
        with self._session():
            out = self._runner.segment_reference(self._features(emb)["features"], refs, masks)
            h, w = out["similarity"].shape
            self._check_outputs(out, {"masks": (h, w), "similarity": (h, w)})
            mask = self._runner.upsample(out["masks"], emb.image_size)
        return InContextSegmentationResult(
            mask, arrays.float32(out["similarity"]), self.variant.ref, self.backend, self.options
        )

    def _references(
        self, images: ImageLike | ImageEmbeddings | Sequence[ImageLike]
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Reference features `[S, ...]` and the size of each reference image."""
        if isinstance(images, ImageEmbeddings):
            embs = [self._checked(images)]
        elif isinstance(images, list | tuple):
            if not images:
                msg = "reference_images is empty: pass at least one reference image"
                raise InputError(msg)
            embs = [
                self._checked(i) if isinstance(i, ImageEmbeddings) else self._embed_tensor(self._to_batch(i))
                for i in images
            ]
        else:
            embs = [self._embed_tensor(self._to_batch(cast("ImageLike", images)))]
        sizes = [e.image_size for e in embs for _ in range(len(e))]
        return arrays.cat([self._features(e)["features"] for e in embs]), sizes

    def _checked(self, emb: ImageEmbeddings) -> ImageEmbeddings:
        """Embeddings of this model (any count)."""
        if emb.model != self.variant.ref or emb.backend != self.backend or dict(emb.options) != dict(self.options):
            msg = f"reference embeddings of {emb.model} ({emb.backend.mode}) used with {self.variant.ref}; embed here"
            raise InputError(msg)
        return emb


def _reference_masks(
    masks: PromptLike | Sequence[PromptLike], sizes: list[tuple[int, int]], device: torch.device
) -> list[torch.Tensor]:
    """One `[H, W]` bool mask per reference on `device` (an array runner: NumPy).

    Raises:
        InputError: Not one mask per reference, or a mask not at its reference's size.
    """
    numeric: Any = functools.partial(_host_numeric if device is arrays.HOST else _numeric, dtype="float32")
    if isinstance(masks, list | tuple) and len(masks) == len(sizes) and not all(np.isscalar(m) for m in masks):
        items = [numeric("reference_masks", m) for m in masks]
    else:
        t = numeric("reference_masks", cast("PromptLike", masks))
        items = [t] if t.ndim == 2 else list(t)  # noqa: PLR2004 - [H, W]
    if len(items) != len(sizes):
        msg = f"reference_masks: {len(items)} mask(s) for {len(sizes)} reference image(s)"
        raise InputError(msg)
    for i, (m, size) in enumerate(zip(items, sizes, strict=True)):
        if tuple(m.shape) != size:
            msg = f"reference_masks[{i}] must be [H, W] at its reference's size {size}, got {tuple(m.shape)}"
            raise InputError(msg)
    if device is arrays.HOST:
        return [np.asarray(m) != 0 for m in items]
    return [m.to(device).ne(0) for m in items]


def _host_numeric(name: str, value: PromptLike, dtype: str, *, keep_bytes: bool = False) -> np.ndarray:
    """`_numeric(name, value, dtype)` as NumPy, without torch (a tensor is copied to the host).

    Raises:
        InputError: Not numeric, complex, or not finite.
    """
    try:
        a = arrays.to_numpy(value) if arrays.is_tensor(value) else np.asarray(value)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"{name}: not a numeric array ({e})"
        raise InputError(msg) from e
    if keep_bytes and a.dtype in (np.uint8, np.bool_):
        return a
    if a.dtype.kind == "c":
        msg = f"{name} must be real, got {a.dtype}"
        raise InputError(msg)
    if a.dtype.kind not in "biuf":
        msg = f"{name}: not a numeric array (dtype {a.dtype})"
        raise InputError(msg)
    with np.errstate(over="ignore", invalid="ignore"):  # a float64 beyond float32, NaN as int: reported below
        a = a.astype(dtype, copy=False)
    if not np.isfinite(a).all():
        msg = f"{name} has non-finite values"
        raise InputError(msg)
    return a


def _model_class(model: str) -> type[PromptableSegmentationModel]:
    """`ConceptSegmentationModel` / `InContextSegmentationModel` by the runner's prompts, else the point / box model."""
    try:
        card = core.model_card(TASK, model)
    except ModelNotFoundError:
        return PromptableSegmentationModel  # `load_model` raises the error
    # the MLX runner of a family with an `mlx.py` (the same prompts): reading it imports no torch
    rcls = getattr(registry.import_mlx(card), "RUNNERS", {}).get(f"{card.modes[0]}_mlx")
    prompts = cast("type[Runner]", rcls or core.runner_class(card, card.modes[0])).prompts
    if "reference" in prompts:
        return InContextSegmentationModel
    return ConceptSegmentationModel if "text" in prompts else PromptableSegmentationModel


def _exemplar_labels(labels: PromptLike, n: int, numeric: Callable[[str, PromptLike, str], Any]) -> Any:  # noqa: ANN401
    """Exemplar labels `[n]` (int64, on the host) of `n` boxes, converted by `numeric` (`Model._numeric`).

    Raises:
        InputError: Not `n` labels, or a label other than 1 / 0.
    """
    lab = numeric("input_boxes_labels", labels, "float32")
    host = isinstance(lab, np.ndarray)
    lab = (lab if host else lab.cpu()).reshape(-1)
    if lab.shape[0] != n:
        msg = f"input_boxes_labels has {lab.shape[0]} labels for {n} boxes"
        raise InputError(msg)
    if not bool(((lab == 0) | (lab == 1)).all()):
        msg = "input_boxes_labels must be 1 (positive) or 0 (negative); pass only real boxes (no padding)"
        raise InputError(msg)
    return lab.astype(np.int64) if host else lab.long()


def _upload(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """`t` on `device`; a host tensor goes to a GPU through a fresh pinned copy, which does not wait for the stream.

    A pageable copy (`t.to("cuda")`) is a host sync per prompt array; the pinned staging block is ours (the caller may
    change `t` right away) and is reused only after the copy has run.
    """
    if device is arrays.HOST:  # a NumPy array of an array runner
        return t
    if device.type != "cuda" or t.device.type != "cpu":
        return t.to(device)
    return torch.empty(t.shape, dtype=t.dtype, pin_memory=True).copy_(t).to(device, non_blocking=True)


def _check_points_in_image(prompts: Mapping[str, Any], size: tuple[int, int], *, stacklevel: int = 4) -> None:
    """Point prompts are (x, y) pixels of the image: raise for a point outside it, warn for normalised 0..1 points.

    Raises:
        InputError: A real point (label other than -1) outside the `H x W` image, e.g. x and y swapped.
    """
    pts, labels = prompts.get("input_points"), prompts.get("input_labels")
    if pts is None or labels is None or not _numel(pts):
        return
    h, w = size
    real = pts[labels != -1]
    if not _numel(real):
        return
    x, y = real[:, 0], real[:, 1]
    outside = (x < 0) | (x > w) | (y < 0) | (y > h)
    if bool(outside.any()):
        i = outside.tolist().index(True)
        msg = (
            f"input_points are (x, y) in pixels of the {w} x {h} image (x right, y down); point "
            f"{real[i].tolist()} is outside it (x and y swapped?)"
        )
        raise InputError(msg)
    if min(h, w) >= 32 and bool((real <= 1).all()):  # noqa: PLR2004 - normalised coordinates
        warnings.warn(
            "all input_points are <= 1: they are pixels of the image, not fractions (multiply by the width / height)",
            stacklevel=stacklevel,
        )


def _check_point_labels(value: PromptLike, device: torch.device | None = None) -> None:
    """Point labels must be 1 (foreground), 0 (background) or -1 (padding): `.to(int64)` would truncate 0.7 and pass 2.

    Raises:
        InputError: Any other value.
    """
    lab = (_host_numeric if device is arrays.HOST else _numeric)("input_labels", value, "float32")
    if not bool(((lab == 1) | (lab == 0) | (lab == -1)).all()):
        msg = "input_labels must be 1 (foreground), 0 (background) or -1 (padding)"
        raise InputError(msg)


def _normalised(boxes: Any, size: tuple[int, int]) -> Any:  # noqa: ANN401 - tensor or array
    """Exemplar boxes in pixels -> normalised by the image size (as `Sam3Processor`: x / W, y / H).

    Raises:
        InputError: A box reaches further than one image size outside the image.
    """
    if boxes is None:
        return None
    h, w = size
    x, y = boxes[:, 0::2], boxes[:, 1::2]
    if bool((x < -w).any() or (x > 2 * w).any() or (y < -h).any() or (y > 2 * h).any()):
        msg = f"exemplar boxes must lie within one image size of the {w} x {h} image (x in [-W, 2W], y in [-H, 2H])"
        raise InputError(msg)
    if isinstance(boxes, np.ndarray):
        return boxes / np.array([w, h, w, h], np.float32)
    return boxes / torch.tensor([w, h, w, h], dtype=torch.float32)


def _numeric(name: str, value: PromptLike, dtype: str, *, keep_bytes: bool = False) -> torch.Tensor:
    """A prompt array as a finite real tensor of `dtype` (a torch dtype name; numpy / lists on the CPU).

    Raises:
        InputError: Not numeric, complex, or not finite.
    """
    try:
        t = torch.as_tensor(np.asarray(value) if isinstance(value, list | tuple) else value)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"{name}: not a numeric array ({e})"
        raise InputError(msg) from e
    # Binary video prompts can cross the device boundary in one byte per pixel.
    if keep_bytes and t.dtype in (torch.uint8, torch.bool):
        return t
    if t.is_complex():
        msg = f"{name} must be real, got {t.dtype}"
        raise InputError(msg)
    t = t.to(dtype=getattr(torch, dtype))
    if not bool(torch.isfinite(t).all()):
        msg = f"{name} has non-finite values"
        raise InputError(msg)
    return t


def bench_inputs(model: PromptableSegmentationModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: one synthetic image `[3, H, W]` and a foreground point at its centre.

    Text models get the text prompt "object" instead of the point; in-context models the image itself as the reference
    with its centre quarter as the mask. Times the full call (image encoder + one prompt,
    three candidate masks); `get_image_embeddings` alone is the encoder.
    """
    h, w = size.height, size.width
    image = synthetic_image(h, w, input_device(model))[0]
    if "text" in model.prompts:
        return (image,), {"text": "object"}
    if "reference" in model.prompts:
        mask = torch.zeros(h, w, dtype=torch.bool)
        mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
        return (image,), {"reference_images": image, "reference_masks": mask}
    return (image,), {"input_points": [[(w - 1) / 2, (h - 1) / 2]], "input_labels": [1]}


list_models, model_card, _ = task_api(TASK, _model_class)


@overload
def load(
    model: ConceptModelId,
    *,
    mode: ModeArg = "auto",
    device: str | torch.device | None = None,
    dtype: Dtype | torch.dtype | None = None,
    weights: str | os.PathLike[str] | None = None,
    **options: object,
) -> ConceptSegmentationModel: ...


@overload
def load(
    model: InContextModelId,
    *,
    mode: ModeArg = "auto",
    device: str | torch.device | None = None,
    dtype: Dtype | torch.dtype | None = None,
    weights: str | os.PathLike[str] | None = None,
    **options: object,
) -> InContextSegmentationModel: ...


@overload
def load(
    model: str,
    *,
    mode: ModeArg = "auto",
    device: str | torch.device | None = None,
    dtype: Dtype | torch.dtype | None = None,
    weights: str | os.PathLike[str] | None = None,
    **options: object,
) -> PromptableSegmentationModel: ...


@typo_checked_load
def load(
    model: str,
    *,
    mode: ModeArg = "auto",
    device: str | torch.device | None = None,
    dtype: Dtype | torch.dtype | None = None,
    weights: str | os.PathLike[str] | None = None,
    **options: object,
) -> PromptableSegmentationModel:
    """Load a promptable segmentation model; the arguments and errors are those of `fastforks.stereo.load`.

    Args:
        model: Model id, optionally pinned to a revision.
        mode: `"auto"`, `"portable"` or `"kernels"`.
        device: Default: `"cuda"` if available, else `"mps"` for a family validated on it, else `"cpu"`.
        dtype: `None` (the validated one), `"float32"` (portable only), `"float16"` or `"bfloat16"`; see
            `fastforks.stereo.load`.
        weights: Your own weights file (or directory) instead of the recorded ones, e.g. a fine-tune; not
            hash-checked, loaded strictly (see `fastforks.stereo.load`).
        **options: Overrides of the model's load options (card `[options]`, e.g. `samurai=True`).

    Raises:
        ModelNotFoundError: Unknown id or revision.
        OptionsError: Invalid option, mode, dtype or device.
        BackendUnavailableError: `mode="kernels"` cannot run here. Never raised for `"auto"`.
        WeightsError: Weights cannot be found, downloaded or verified, or `weights` does not fit.
    """
    return core.load_model(
        TASK,
        model,
        _model_class(model),
        mode=mode,
        device=device,
        dtype=dtype,
        options=options,
        weights=weights,
    )
