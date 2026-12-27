"""The interface a pose estimation family implements: one `Runner` per backend, in `model.py` as `RUNNERS`.

```python
class Portable(Runner):
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...

    def __call__(self, image, boxes):  # [1, 3, H, W] RGB in [0, 1]; [P, 4] person boxes (x0, y0, x1, y1)
        return {"keypoints": ..., "keypoint_scores": ..., "scores": ...}  # P people, K keypoints
```

Top-down families (`needs_boxes = True`) crop each person box themselves (each family has its own crop rule, e.g.
ViTPose's 1.25x padded box at 256x192) and map the keypoints back to the input. A `TopDown` runner states that as
three methods (`regions`, `crops`, `people`); it then runs the people of a whole batch of images as one network call
(`estimate_batch`). A one-stage runner with `batch` other than 1 gets `batch` images per `estimate_batch` call. The
core converts images, checks the boxes, runs a batch (one image at a time for other runners), checks shapes, locks
the model and guards the device.

Portable runners also implement `module()`: the network on person crops (`[B, 3, h, w]` RGB in `[0, 1]` at the
network size) -> heatmaps; cropping and decoding stay outside.
"""

from __future__ import annotations

import abc
import platform
import sys
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks._core import runner as core
from fastforks._core.lazy import lazy
from fastforks._core.runner import Context, NoParams
from fastforks.shared.cuda_graphs import TunableImageStage

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import torch

    from fastforks._core.runner import Forward
    from fastforks.pose._render import MeshLook
else:
    torch = lazy("torch")


__all__ = [
    "BUCKETS",
    "Context",
    "Forward",
    "HostTopDown",
    "MeshRunner",
    "NoParams",
    "Pose3DRunner",
    "Runner",
    "TopDown",
    "TunableTopDown",
    "direct_capture",
    "in_buckets",
    "in_buckets_host",
]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


BUCKETS = (1, 2, 4, 8, 16, 32)  # fixed: graph cache policy (people per network call), not architecture
PEOPLE = BUCKETS[-1]  # fixed: people per `estimate_batch` call the core gathers from several images (memory bound)


def direct_capture(ctx: Context) -> bool:
    """Skip a redundant warmup where the first eager crop batch has done the set-up."""
    # HRNet W48 at 384 already uses direct capture on all Linux CUDA devices.
    if sys.platform != "linux" or (platform.machine() != "x86_64" and ctx.variant.ref != "hrnet-w48-384@1"):
        return False

    return ctx.official and not getattr(ctx.params, "flip_test", False)


def in_buckets(forward: Callable[[torch.Tensor], torch.Tensor], crops: torch.Tensor) -> torch.Tensor:
    """Run at most `PEOPLE` crops per call, preserving crop order and memory layout.

    Linux x86-64 CUDA graph admission already keys on the exact number of boxes. Keep the
    same batch size for eager, capture and replay. Elsewhere pad the final chunk to
    a shared bucket so different crowd sizes can reuse a graph.
    """
    if crops.is_cuda and sys.platform == "linux" and platform.machine() == "x86_64":
        if crops.shape[0] <= PEOPLE:
            return forward(crops)
        return torch.cat([forward(chunk) for chunk in crops.split(PEOPLE)])
    outs = []
    for chunk in crops.split(BUCKETS[-1]):
        p = chunk.shape[0]
        bucket = next(n for n in BUCKETS if n >= p)
        padded = chunk
        if bucket != p:  # in the crops' memory layout (channels-last crops stay channels-last)
            last = chunk.dim() == 4 and not chunk.is_contiguous()  # noqa: PLR2004 - image crops
            layout = torch.channels_last if last else torch.contiguous_format
            padded = torch.empty(
                (bucket, *chunk.shape[1:]), dtype=chunk.dtype, device=chunk.device, memory_format=layout
            )
            padded[:p] = chunk
            padded[p:] = 0
        outs.append(forward(padded)[:p])
    return outs[0] if len(outs) == 1 else torch.cat(outs)


def in_buckets_host(forward: Callable[[np.ndarray], Any], crops: np.ndarray) -> Any:  # noqa: ANN401 - arrays
    """`in_buckets` on NumPy crops: `forward` over batches of a `BUCKETS` size, zero crops padding up (rows dropped).

    `forward` returns an array or a tuple of arrays (each `[bucket, ...]`); the result has `P` rows in crop order.
    """
    outs = []
    for s in range(0, crops.shape[0], BUCKETS[-1]):
        chunk = crops[s : s + BUCKETS[-1]]
        p = chunk.shape[0]
        bucket = next(n for n in BUCKETS if n >= p)
        if bucket != p:
            chunk = np.concatenate([chunk, np.zeros((bucket - p, *chunk.shape[1:]), chunk.dtype)])
        out = forward(chunk)
        outs.append(tuple(o[:p] for o in out) if isinstance(out, tuple) else out[:p])
    if len(outs) == 1:
        return outs[0]
    if isinstance(outs[0], tuple):
        return tuple(np.concatenate(parts) for parts in zip(*outs, strict=True))
    return np.concatenate(outs)


class Runner(core.Runner):
    """One backend of a pose estimation family."""

    batch = 1
    needs_boxes: ClassVar[bool] = True
    """Top-down: the call needs one box per person (one-stage families find the people themselves)."""
    locates: ClassVar[bool] = False
    """Top-down, with a `locate(image)` that finds one face or person `[0 or 1, 4]` where the caller gives no boxes."""
    group: ClassVar[int] = PEOPLE
    """People of several images the core gathers into one `estimate_batch` call (one image is never split)."""
    takes_intrinsics: ClassVar[bool] = False
    """`__call__` also takes `intrinsics` `[3, 3]` (float32 pixels, on `ctx.device`): the image's camera.

    With `batch` other than 1, `estimate_batch` takes `[B, 3, 3]`, one per image.
    """
    extra_shapes: Mapping[str, tuple[int, ...]] = MappingProxyType({})
    """Per-person shape of every output of `__call__` besides the keypoint ones, `[P, *shape]`."""

    @abc.abstractmethod
    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Estimate the keypoints of the people in one image.

        Args:
            image: `[1, 3, H, W]` RGB float32 in `[0, 1]` on `ctx.device`.
            boxes: `[P, 4]` float32 person boxes `(x0, y0, x1, y1)` in input pixels on `ctx.device` (top-down), or
                `None` (one-stage families).

        Returns:
            `keypoints` `[P, K, 2]` (x, y in input pixels), `keypoint_scores` `[P, K]`, `scores` `[P]` (person
            confidence) and, for one-stage families, `boxes` `[P, 4]`.
        """

    def estimate_batch(self, images: torch.Tensor, boxes: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        """`__call__` on each image of `[B, 3, H, W]` with its boxes (`TopDown` or batching one-stage: one call)."""
        return [self(images[i : i + 1], b) for i, b in enumerate(boxes)]


class Pose3DRunner(Runner):
    """A top-down runner that also places each person in 3D.

    `extra_shapes` names its 3D outputs (every such runner has some).
    """


class MeshRunner(Pose3DRunner):
    """A `Pose3DRunner` that also recovers a body mesh per person (`vertices` among `extra_shapes`).

    Attributes:
        faces: `[F, 3]` int64 vertex indices of the body model's mesh, counter-clockwise seen from outside.
        look: How `PoseMeshResult.render` draws it (`None`: plain).
    """

    faces: torch.Tensor
    look: MeshLook | None = None


class TopDown(Runner):
    """A top-down runner as three steps: `__call__` and `estimate_batch` (every person of a batch at once) from them.

    The core calls `estimate_batch` with images that have at least one box each, at most `PEOPLE` boxes in all (or
    one image); the network sees the crops of all of them as one batch.
    """

    batch = None
    compiled_methods = ("__call__", "estimate_batch")

    @abc.abstractmethod
    def regions(self, boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The crop centres `[P, 2]` and sizes `[P, 2]` (w, h in input pixels) of float32 boxes `[P, 4]`."""

    @abc.abstractmethod
    def crops(self, image: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """The network crops `[P, 3, h, w]` of one image `[1, 3, H, W]`."""

    @abc.abstractmethod
    def people(self, crops: torch.Tensor, centre: torch.Tensor, size: torch.Tensor) -> dict[str, torch.Tensor]:
        """`keypoints` (input pixels), `keypoint_scores`, `scores` of crops `[P, ...]` at `regions` centre and size."""

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Keypoints of the people in `boxes`."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        centre, size = self.regions(boxes.float())
        return self.people(self.crops(image, centre, size), centre, size)

    def estimate_batch(
        self, images: torch.Tensor, boxes: list[torch.Tensor], *, indices: list[int] | None = None
    ) -> list[dict[str, torch.Tensor]]:
        """Crop selected images, run one network call and split the results in box-list order."""
        counts = [b.shape[0] for b in boxes]
        centre, size = self.regions(torch.cat(boxes).float())
        rows = range(len(counts)) if indices is None else indices
        parts = zip(rows, centre.split(counts), size.split(counts), strict=True)
        crops = torch.cat([self.crops(images[i : i + 1], c, s) for i, c, s in parts])
        out = {k: v.split(counts) for k, v in self.people(crops, centre, size).items()}
        return [{k: v[i] for k, v in out.items()} for i in range(len(counts))]


class TunableTopDown(TunableImageStage[tuple["torch.Tensor", "torch.Tensor"]], TopDown):
    """The portable crop network and decoder, replayed from a CUDA graph on Linux where that saves time.

    Keep the exact crop count. Padding to a larger batch can change the heatmap or SimCC peak.
    Boxes, crop sampling and mapping back to image coordinates stay outside the graph.
    """

    def __init__(self, ctx: Context) -> None:
        """Bound the single retained graph to a regular batch of crops."""
        super().__init__(ctx)
        self._max_graph_pixels = PEOPLE * ctx.params.height * ctx.params.width


class HostTopDown(TopDown):
    """`TopDown` on NumPy arrays (`arrays = "numpy"`: MLX ports, no torch): the same three steps, array in and out."""

    arrays = "numpy"

    def estimate_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, boxes: list[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """Keypoints of the people of every image: crops per image, one network call, split back per image."""
        counts = [b.shape[0] for b in boxes]
        centre, size = self.regions(np.concatenate(boxes).astype(np.float32))  # ty: ignore[invalid-argument-type] - an array runner: NumPy where the base is torch-typed
        cuts = np.cumsum(counts)[:-1]
        parts = zip(np.split(centre, cuts), np.split(size, cuts), strict=True)
        crops = self.join([self.crops(images[i : i + 1], c, s) for i, (c, s) in enumerate(parts)])  # ty: ignore[invalid-argument-type] - an array runner: NumPy where the base is torch-typed
        out = {k: np.split(v, cuts) for k, v in self.people(crops, centre, size).items()}
        return [{k: v[i] for k, v in out.items()} for i in range(len(counts))]  # ty: ignore[invalid-return-type] - an array runner: NumPy where the base is torch-typed

    def join(self, crops: list[Any]) -> Any:  # noqa: ANN401 - the runner's crop arrays
        """The crops of several images as one batch (a runner whose crops stay on its device overrides this)."""
        return np.concatenate(crops)

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, boxes: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Keypoints of the people in `boxes`."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        centre, size = self.regions(boxes.astype(np.float32))  # ty: ignore[invalid-argument-type] - an array runner: NumPy where the base is torch-typed
        return self.people(self.crops(image, centre, size), centre, size)  # ty: ignore[invalid-argument-type, invalid-return-type] - an array runner: NumPy where the base is torch-typed
