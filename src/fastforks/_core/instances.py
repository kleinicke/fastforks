"""`Instances`: the detections of one image (boxes, scores, labels, masks), shared by the instance-level tasks.

`fastforks.detection` returns one per image; `fastforks.promptable_segmentation` returns one for concept prompts
(text / exemplar boxes). The attribute names are the keys of the Hugging Face transformers post-processing dicts
(`post_process_object_detection`: `scores` / `labels` / `boxes`; SAM 3 `post_process_instance_segmentation`: + `masks`).
"""

from __future__ import annotations

import dataclasses
import json
import numbers
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.io import atomic_write
from fastforks._core.lazy import lazy
from fastforks._core.outputs import NumpyOutputs
from fastforks._core.upload import to_host

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import torch

    from fastforks._core.compat import Self
    from fastforks._core.model import Backend
else:
    torch = lazy("torch")


def bounded_binary_masks(
    logits: torch.Tensor,
    size: tuple[int, int],
    upsample: Callable[[torch.Tensor, tuple[int, int]], torch.Tensor],
    max_pixels: int,
    *,
    chunk_cpu: bool = False,
) -> torch.Tensor:
    """Resize groups of instance masks and threshold directly into the boolean output."""
    pixels = max(1, logits.shape[1] * size[0] * size[1])
    group = max(1, max_pixels // pixels)
    chunk = logits.is_cuda or (chunk_cpu and logits.device.type == "cpu")
    if not chunk or logits.shape[0] <= group or torch.compiler.is_compiling():
        return upsample(logits, size) > 0
    masks = torch.empty((*logits.shape[:2], *size), dtype=torch.bool, device=logits.device)
    for start in range(0, len(masks), group):
        stop = start + group
        torch.gt(upsample(logits[start:stop], size), 0, out=masks[start:stop])
    return masks


def _rle(mask: np.ndarray) -> dict[str, list[int]]:
    """COCO's uncompressed run lengths of a `[H, W]` bool mask: down the columns, the first run is background."""
    flat = mask.T.reshape(-1)
    ends = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(ends, prepend=0, append=flat.size).tolist()
    return {"size": list(mask.shape), "counts": [0, *counts] if flat[0] else counts}


@dataclass(frozen=True)
class Instances(NumpyOutputs):
    """Instances found in one image, sorted by descending score, on the model's device.

    Attributes:
        boxes: `[N, 4]` float32 boxes `(x0, y0, x1, y1)` in pixels of the input image.
        scores: `[N]` float32 confidence.
        labels: `[N]` int64 class indices into `class_names`, or `None` (class-agnostic, e.g. a text prompt).
        masks: `[N, H, W]` bool instance masks at the input size, or `None` (box-only models).
        class_names: Name of every class (the card's label set); empty for class-agnostic results.
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
    """

    boxes: torch.Tensor
    scores: torch.Tensor
    labels: torch.Tensor | None
    masks: torch.Tensor | None
    class_names: tuple[str, ...]
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)

    _per_instance: ClassVar[tuple[str, ...]] = ("boxes", "scores", "labels", "masks")  # what `[...]` selects

    def __len__(self) -> int:
        """Number of instances."""
        return int(self.scores.shape[0])

    def __getitem__(self, index: int | slice | torch.Tensor) -> Self:
        """The selected instances (same type), e.g. `result[result.scores > 0.5]` or `result[:10]`.

        An int selects one instance (as a result of length 1); out-of-range ints raise `IndexError`, negative ones count
        from the end.
        """
        if arrays.is_tensor(index):  # (never imports torch: an index that is a tensor means it is loaded)
            if index.ndim == 0 and not index.dtype.is_floating_point and index.dtype != torch.bool:
                index = int(index.item())  # a 0-d integer tensor selects like an int (keeps the instance dimension)
        elif isinstance(index, numbers.Integral):  # numpy integer scalars (bool is an Integral too: like Python, 0 / 1)
            index = int(index)
        if isinstance(index, int):
            n = len(self)
            if not -n <= index < n:
                msg = f"instance index {index} out of range for {n} instances"
                raise IndexError(msg)
            index %= n
            index = slice(index, index + 1)

        def pick(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t[index]

        return dataclasses.replace(self, **{k: pick(getattr(self, k)) for k in self._per_instance})

    def __iter__(self) -> Iterator[Self]:
        """One result of length 1 per instance, in score order (`for det in result: ...`)."""
        for i in range(len(self)):
            yield self[i]

    def cpu(self) -> Self:
        """The instances on the host (same type); device tensors go through pinned staging buffers, NumPy outputs stay.

        Faster than `.cpu()` on each field: pageable copies of full-image masks cost about 1 ms each. The returned
        tensors live in page-locked memory (released when they are freed).
        """
        return self._moved(lambda t: t if isinstance(t, np.ndarray) else to_host(t)[0])

    def to_list(self) -> list[dict[str, Any]]:
        """One dict per instance: `box` (list), `score`, `label` + `class_name`, `mask` ([H, W] tensor)."""
        boxes, scores = self.boxes.tolist(), self.scores.tolist()
        labels = self.labels.tolist() if self.labels is not None else [None] * len(scores)
        out: list[dict[str, Any]] = []
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels, strict=True)):
            d: dict[str, Any] = {"box": box, "score": score}
            if label is not None:
                d |= {"label": label, "class_name": self.class_names[label] if self.class_names else None}
            if self.masks is not None:
                d["mask"] = self.masks[i]
            out.append(d)
        return out

    def save(self, path: str | Path) -> None:
        """Write `to_list()` as a `.json` file: a list with one object per instance.

        A mask becomes COCO's uncompressed run-length code `segmentation: {size: [H, W], counts: [...]}`, which
        `pycocotools.mask.frPyObjects` reads. `fastforks.save(path, result.masks[i])` writes one as a 1-bit PNG.

        Raises:
            InputError: The suffix is not `.json`.
        """
        if Path(path).suffix.lower() != ".json":
            msg = (
                f"{type(self).__name__}.save writes .json (to_list()); write the arrays with np.save, e.g."
                " np.save(path, result.numpy()['boxes'])"
            )
            raise InputError(msg)
        rows = [{k: v for k, v in d.items() if k != "mask"} for d in self.to_list()]
        if self.masks is not None:
            masks = self.masks if arrays.is_array(self.masks) else to_host(self.masks)[0].numpy()
            for row, mask in zip(rows, masks, strict=True):
                row["segmentation"] = _rle(mask)
        text = json.dumps(rows) + "\n"

        def write(tmp: Path) -> None:
            tmp.write_text(text, encoding="utf-8")

        atomic_write(path, write)
