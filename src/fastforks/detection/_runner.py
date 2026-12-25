"""The interface an object detection family implements: one `Runner` per backend, in `model.py` as `RUNNERS`.

```python
class Portable(Runner):
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...

    def __call__(self, image, score_threshold):  # [1, 3, H, W] RGB in [0, 1], the input size
        return {"boxes": ..., "scores": ..., "labels": ..., "masks": ...}  # N instances, best first
```

Detectors resize, normalise and pad the image themselves (each family has its own resize rule, e.g. shortest edge
800), and map boxes and masks back to the input size. The core converts images, checks shapes, locks the model and
guards the device. A batch runs one image at a time, unless the runner sets `batch` to `None` (or a chunk size) and
implements `detect_batch`, which detects in several images of the same size with one network call. A runner whose
network input has one size for all images also sets `lists` and takes a list of images there (`joined`, `sizes`).

Portable runners also implement `module()`: the dense part of the network (backbone + feature pyramid) as an
`nn.Module`; proposal selection, NMS and mask pasting are data-dependent and stay outside.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

from fastforks._core import runner as core
from fastforks._core.lazy import lazy
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from fastforks._core.runner import Forward
    from fastforks.shared.cuda_graphs import GraphCache
else:
    torch = lazy("torch")

__all__ = ["Context", "Forward", "NoParams", "Runner", "joined", "list_graphs", "rank_kept", "sizes", "split_kept"]

KERNELS_LIST = 4  # images of a list per network call in kernels mode


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


class Runner(core.Runner):
    """One backend of an object detection family."""

    batch = 1  # images per `detect_batch` call (None: any number); 1: the core calls `__call__` per image
    lists = False  # `detect_batch` also takes a list of images `[1, 3, H, W]` of any sizes
    open_vocabulary = False  # True: `__call__` also takes `text` (class names; labels index into them)

    @abc.abstractmethod
    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """Detect the instances of one image.

        Args:
            image: `[1, 3, H, W]` RGB float32 in `[0, 1]` on `ctx.device`.
            score_threshold: Minimum class score (the call's, else the load option `score_threshold`).

        Open-vocabulary runners (`open_vocabulary = True`) also take `text`: a tuple of class names, given at call
        time; without it they detect the card's label set.

        Returns:
            The card's outputs for `N` instances sorted by descending score: `boxes` `[N, 4]` (`x0, y0, x1, y1` in
            input pixels), `scores` `[N]`, `labels` `[N]` int64 (index into the card's label set), `masks`
            `[N, H, W]` bool (mask families).
        """

    def detect_queries(
        self, image: torch.Tensor, score_threshold: float, groups: list[tuple[str, ...]]
    ) -> list[dict[str, torch.Tensor]]:
        """Detect independent open-vocabulary groups in one image; families can reuse their visual features."""
        return [self(image, score_threshold, text=names) for names in groups]  # ty: ignore[unknown-argument]

    def detect_batch(
        self, images: torch.Tensor | list[torch.Tensor], score_threshold: float
    ) -> list[dict[str, torch.Tensor]]:
        """`__call__` for every image of `images` `[B, 3, H, W]`; runners with `batch != 1` batch the network call.

        Runners with `lists` also take a list of images `[1, 3, H, W]` of different sizes.
        """
        return [self(x, score_threshold) for x in (images if isinstance(images, list) else images.split(1))]


def list_graphs(cache: type[GraphCache]) -> type[GraphCache]:
    """`cache` for a network that gets single images and lists of `KERNELS_LIST` in turn.

    There a larger input frees the graphs of smaller ones and starts counting its calls again: neither the list nor
    the single images left over would ever keep a graph.
    """

    class Graphs(cache):  # ty: ignore[unsupported-base]
        def _much_larger(self, x: torch.Tensor) -> bool:
            return x.shape[0] > KERNELS_LIST and super()._much_larger(x)

    return Graphs


def joined(images: torch.Tensor | list[torch.Tensor], fit: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """The network input of a batch, `fit(images)`, or of a list of images: each fitted alone, then one batch."""
    return torch.cat([fit(x) for x in images]) if isinstance(images, list) else fit(images)


def sizes(images: torch.Tensor | list[torch.Tensor]) -> list[tuple[int, int]]:
    """(height, width) of every image of a batch or a list."""
    if isinstance(images, list):
        return [(x.shape[-2], x.shape[-1]) for x in images]
    return [(images.shape[-2], images.shape[-1])] * images.shape[0]


def split_kept(keep: torch.Tensor, max_detections: int, **outputs: torch.Tensor) -> list[dict[str, torch.Tensor]]:
    """Per image of `keep` `[B, Q]` (bool), the rows of `outputs` `[B, Q, ...]` it keeps, at most `max_detections`.

    The rows stay in query order. One host sync reads the kept positions (two for a batch: the counts per image).
    """
    nz = keep.nonzero()  # [K, 2]
    b = keep.shape[0]
    rows = [nz[:, 1]] if b == 1 else nz[:, 1].split(torch.bincount(nz[:, 0], minlength=b).tolist())
    return [{k: v[b][r[:max_detections]] for k, v in outputs.items()} for b, r in enumerate(rows)]


def rank_kept(
    scores: torch.Tensor, keep: torch.Tensor, limit: int, *, stable: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank retained queries once. Reuse their original indices for boxes and labels.

    Each boolean index would repeat the variable-length compaction and host sync on CUDA.
    Sorting after filtering preserves each detector's tie order.
    """
    indices = keep.nonzero()[:, 0]
    values, order = scores[indices].sort(descending=True, stable=stable)
    return values[:limit], indices[order[:limit]]
