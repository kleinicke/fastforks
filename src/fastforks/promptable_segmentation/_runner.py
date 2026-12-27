"""The interface a promptable segmentation family implements: one `Runner` per backend, in `model.py` as `RUNNERS`.

```python
class Portable(Runner):
    dtypes = ("float32", "float16")
    Params = Params
    prompts = frozenset({"points", "boxes", "masks"})

    def embed(self, image):  # [1, 3, H, W] RGB in [0, 1]
        return {"image_embeddings": self.encoder(resize_and_pad(image))}

    def predict(self, features, size, *, points, labels, boxes, masks, multimask):  # prompts in input pixels
        return {"pred_masks": ..., "iou_scores": ...}  # [P, M, h, w] logits, [P, M]

    def upsample(self, pred_masks, size):  # -> [P, M, H, W] logits at the input size
        ...
```

Families differ in how they resize the image (SAM: longest side 1024 + pad; SAM 2: square 1024) and so in how prompt
coordinates and low-resolution masks map back to the input, so the runner owns both directions. The core converts
images and prompts, checks shapes, thresholds the upsampled logits at 0 (upstream `mask_threshold`), locks the model
and guards the device.

Portable runners also implement `module()`: the image encoder with its input handling, `[1, 3, H, W]` in `[0, 1]` ->
the image embedding(s), named by the `Forward`'s `output_names` (`image_embeddings`; SAM 3: `fpn0` .. `fpn2`).
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks._core import runner as core
from fastforks._core.instances import bounded_binary_masks
from fastforks._core.lazy import lazy
from fastforks._core.preprocess import scale
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import torch

    from fastforks._core.runner import Forward
else:
    torch = lazy("torch")  # an array runner (`Runner.arrays`) never uses it

__all__ = ["Context", "Forward", "NoParams", "Runner", "bounded_binary_masks", "scale"]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


_MASK_RESIZE_PIXELS = 64 << 20  # target at most 256 MiB of live FP32 resize output per prompt group


@dataclass(frozen=True)
class StoredVideoFrames:
    """Load one host-backed feature tensor on the caller's prefetch stream."""

    features: tuple[torch.Tensor, ...]
    device: torch.device

    def __call__(self, index: int) -> torch.Tensor:
        """Return frame-indexed features on the model device."""
        return self.features[index].to(self.device, non_blocking=True)


class FilteredConcepts(dict[str, "torch.Tensor"]):
    """Fresh float32 query tensors already gathered above a strict score threshold."""

    def __init__(self, values: dict[str, torch.Tensor], threshold: float) -> None:
        """Retain the detector cutoff so postprocessing can skip a second synchronizing nonzero."""
        super().__init__(values)
        self.threshold = threshold


class Runner(core.Runner):
    """One backend of a promptable segmentation family.

    Class attributes (besides those of `fastforks._core.runner.Runner`):
        prompts: Prompt kinds the model takes: `"points"`, `"boxes"`, `"masks"` (low-resolution mask logits), or
            `"text"` (concept models: `segment_concept`; with `"boxes"`: exemplar boxes too), or `"reference"`
            (in-context models: `segment_reference`).
        mask_size: `(h, w)` of the low-resolution masks (`predict` output and `masks` prompt).
        prompt_batch: Most prompts per `predict` call (the core splits larger sets: the decoder's memory grows with it).
        min_iou: The predicted IoU above which `generate_masks` keeps a mask (upstream `pred_iou_thresh`).
        min_stability: The stability from which it does (upstream `stability_score_thresh`).
        low_res_clamp: If set, the returned `pred_masks` are clamped to `[-c, c]` after `upsample` has seen the
            unclamped logits (SAM 2: 32).
        video: The runner implements `track` (the model's `video`: video object tracking from frame-0 prompts).
        video_prompts: Prompt kinds `track` (`video`) takes (`None`: those of `prompts`; SAM 3: points and boxes, as its
            tracker, while its image prompts are concepts).
    """

    # Families declare how mask logits map to image coordinates.
    mask_resize_pixels: ClassVar[int] = _MASK_RESIZE_PIXELS
    prompts: ClassVar[frozenset[str]] = frozenset({"points", "boxes", "masks"})
    mask_size: ClassVar[tuple[int, int]] = (256, 256)
    prompt_batch: ClassVar[int] = 32
    min_iou: ClassVar[float] = 0.88
    min_stability: ClassVar[float] = 0.95
    low_res_clamp: ClassVar[float | None] = None
    compiled_methods: ClassVar[tuple[str, ...]] = ("embed", "predict")
    text_video: bool = False
    video_embeddings: bool = False
    video: bool = False
    streams_video: ClassVar[bool] = False  # `track_frames` computes one frame at a time
    compact_video_masks: ClassVar[bool] = False  # host array runner accepts boolean frame-zero masks
    video_prompts: ClassVar[frozenset[str] | None] = None

    @property
    def owned_video_frames(self) -> bool:
        """Whether nothing writes to `track_frames`' tensors later: they are copied beside the next frame's work."""
        return False

    @classmethod
    def input_use(cls, params: Any) -> dict[str, Any]:  # noqa: ANN401, ARG003 - the family's `Params`
        """`{"prompts": sorted prompt kinds}`.

        Args:
            params: The variant's `Params`.
        """
        return {"prompts": tuple(sorted(cls.prompts))}

    @abc.abstractmethod
    def embed(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Image features for `predict`.

        Args:
            image: `[1, 3, H, W]` float32 RGB in `[0, 1]` on `ctx.device`.

        Returns:
            Named feature tensors (opaque to the core; handed back to `predict` unchanged).
        """

    def embed_for_prompts(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Prepare features for repeated prompts on the same image."""
        return self.embed(image)

    @abc.abstractmethod
    def predict(  # noqa: PLR0913 - one argument per prompt kind
        self,
        features: dict[str, torch.Tensor],
        size: tuple[int, int],
        *,
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
        masks: torch.Tensor | None,
        multimask: bool,
    ) -> dict[str, torch.Tensor]:
        """Masks for `P` prompts on one image.

        Args:
            features: What `embed` returned.
            size: `(H, W)` of the input image.
            points: `[P, N, 2]` float32 `(x, y)` in input pixels, or `None`.
            labels: `[P, N]` int64 point labels (1 foreground, 0 background, -1 padding), with `points`.
            boxes: `[P, 4]` float32 `(x0, y0, x1, y1)` in input pixels, or `None`.
            masks: `[P, 1, h, w]` float32 low-resolution mask logits (a previous `pred_masks`), or `None`.
            multimask: Return the model's multiple-mask output (`M > 1`) instead of the single mask (`M = 1`).

        Returns:
            `{"pred_masks": [P, M, h, w], "iou_scores": [P, M]}` (any float dtype).
        """

    def embed_video(
        self, frames: Callable[[int], torch.Tensor], n_frames: int, *, text: bool
    ) -> tuple[torch.Tensor, ...]:
        """Encode a clip into host-backed visual features under the requested prompt preprocessing."""
        raise NotImplementedError

    def track_concept(
        self, frames: Callable[[int], torch.Tensor], n_frames: int, size: tuple[int, int], text: str, max_objects: int
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Yield confirmed text-prompted instances per frame in presentation order."""
        raise NotImplementedError

    def segment_concept(
        self,
        features: dict[str, torch.Tensor],
        text: str | None,
        boxes: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Every query's prediction for a concept prompt on one image (models with the `"text"` prompt kind).

        Args:
            features: What `embed` returned.
            text: The text prompt; `None`: exemplar boxes only.
            boxes: Exemplar boxes `[N, 4]` `(x0, y0, x1, y1)` normalised by the input size (CPU float32), or `None`
                (concept models with the `"boxes"` prompt kind).
            labels: `[N]` int64, 1 for a positive and 0 for a negative exemplar; `None`: all positive.

        Returns:
            `{"scores": [Q], "boxes": [Q, 4], "pred_masks": [Q, h, w]}`: probabilities, boxes `(x0, y0, x1, y1)`
            normalised by the input size, low-resolution mask logits. The core thresholds, sorts, scales and
            upsamples (`upsample`).

        Raises:
            NotImplementedError: The model takes no text prompts.
        """
        msg = f"{type(self).__name__} takes no text prompts"
        raise NotImplementedError(msg)

    @property
    def direct_concepts(self) -> bool:
        """Whether a fresh image can omit mask features if no queries survive."""
        return False

    def image_concepts(
        self,
        image: torch.Tensor,
        text: str | None,
        boxes: torch.Tensor | None,
        labels: torch.Tensor | None,
        *,
        threshold: float,
    ) -> dict[str, torch.Tensor]:
        """Like selected_concepts for a single fresh image, without retaining its embedding."""
        raise NotImplementedError

    def selected_concepts(
        self,
        features: dict[str, torch.Tensor],
        text: str | None,
        boxes: torch.Tensor | None,
        labels: torch.Tensor | None,
        *,
        threshold: float,
    ) -> dict[str, torch.Tensor]:
        """Return the queries meeting the public score threshold, in descending score order."""
        return self.select_concepts(self.segment_concept(features, text, boxes, labels), threshold)

    def select_concepts(self, out: dict[str, torch.Tensor], threshold: float) -> dict[str, torch.Tensor]:
        """Validate the raw runner output and gather fresh tensors (or arrays) for the matching queries."""
        q = out["scores"].shape[0]
        shapes = {"scores": (q,), "boxes": (q, 4), "pred_masks": (q, *self.mask_size)}
        if (got := {k: tuple(v.shape) for k, v in out.items()}) != shapes:
            msg = f"{self.ctx.variant.ref}: runner returned {got}, expected {shapes}"
            raise RuntimeError(msg)
        host: Any = out
        if isinstance(host["scores"], np.ndarray):
            s = host["scores"].astype(np.float32, copy=False)
            keep = np.flatnonzero(s > threshold)
            keep = keep[np.argsort(-s[keep], kind="stable")]
            return {k: v[keep].astype(np.float32) for k, v in host.items()}
        scores = out["scores"].float()
        if isinstance(out, FilteredConcepts) and out.threshold == threshold:
            if q <= 1:
                return out
            idx = torch.argsort(scores, descending=True)
        else:
            idx = torch.nonzero(scores > threshold)[:, 0]
            idx = idx[torch.argsort(scores[idx], descending=True)]
        return {k: v[idx].float() for k, v in out.items()}

    def segment_reference(
        self, target: torch.Tensor, references: torch.Tensor, masks: list[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """The target mask from reference images and masks (models with the `"reference"` prompt kind).

        Args:
            target: `embed` features of the target `[1, ...]`.
            references: `embed` features of the references `[S, ...]`.
            masks: Per reference `[H_s, W_s]` bool at its image size.

        Returns:
            `{"masks": [h, w], "similarity": [h, w]}`: low-resolution mask logits or bool, and each patch's
            similarity to the reference prototype. The core upsamples (`upsample`).

        Raises:
            NotImplementedError: The model takes no reference prompts.
        """
        msg = f"{type(self).__name__} takes no reference prompts"
        raise NotImplementedError(msg)

    def track(  # noqa: PLR0913 - one argument per prompt kind
        self,
        frames: Callable[[int], torch.Tensor],
        n_frames: int,
        size: tuple[int, int],
        *,
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
        masks: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Track `P` objects prompted on frame 0 through a video (models with `video = True`).

        Args:
            frames: Frame `t` as `[1, 3, H, W]` float32 RGB in `[0, 1]` on `ctx.device` (called once per frame, in
                order).
            n_frames: Number of frames `T`.
            size: `(H, W)` of the frames.
            points: As `predict`, on frame 0.
            labels: As `predict`.
            boxes: As `predict`.
            masks: `[P, H, W]` binary masks on frame 0, or `None`. Tensor runners receive bool, host runners
                receive float32 unless they enable `compact_video_masks`.

        Returns:
            `{"masks": [T, P, H, W] bool, "pred_masks": [T, P, h, w], "object_score_logits": [T, P]}` on the CPU,
            filled per frame (device memory must not grow with `T`).

        Raises:
            NotImplementedError: The model does not track video.
        """
        if not self.streams_video:
            msg = f"{type(self).__name__} does not track video"
            raise NotImplementedError(msg)
        from fastforks.shared.host_copies import collect  # noqa: PLC0415 - it imports torch

        rows = self.track_frames(frames, n_frames, size, points=points, labels=labels, boxes=boxes, masks=masks)
        return collect(rows, n_frames, owned=self.owned_video_frames)

    def track_frames(  # noqa: PLR0913 - one argument per prompt kind
        self,
        frames: Callable[[int], torch.Tensor],
        n_frames: int,
        size: tuple[int, int],
        *,
        points: torch.Tensor | None,
        labels: torch.Tensor | None,
        boxes: torch.Tensor | None,
        masks: torch.Tensor | None,
    ) -> Iterator[dict[str, torch.Tensor]]:
        """`track`, one frame at a time (`{"masks": [P, H, W], ...}`, on the device).

        Runners with `streams_video` implement this and get `track` from it; they also take an `Arriving` video, whose
        `n_frames` is only a bound. The others compute the whole video first.
        """
        out = self.track(frames, n_frames, size, points=points, labels=labels, boxes=boxes, masks=masks)
        for t in range(n_frames):
            yield {k: v[t] for k, v in out.items()}

    @abc.abstractmethod
    def upsample(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Low-resolution mask logits `[P, M, h, w]` -> logits `[P, M, H, W]` at the input size `size`."""

    def binary_masks(self, pred_masks: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Upsample in the family's coordinate system and apply its zero foreground threshold."""
        # SAM resizes through a 1024 x 1024 map, whatever `size`: also no more prompts at once than the decoder takes
        batch = self.prompt_batch * pred_masks.shape[1] * size[0] * size[1]
        return bounded_binary_masks(pred_masks, size, self.upsample, min(self.mask_resize_pixels, batch))
