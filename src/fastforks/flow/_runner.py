"""The interface an optical-flow model family implements: one `Runner` per backend, listed in `model.py` as `RUNNERS`.

```python
# flow/models/<family>/model.py
@dataclass(frozen=True)
class Params:  # card [params] + variant params + [options] (+ load(**options)), checked at load
    iters: int


class Portable(Runner):
    dtypes = ("float32", "float16")  # CUDA dtypes this code implements; the card picks the validated one
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...  # build from ctx.state_dict(), move to ctx.device

    def __call__(self, image1, image2):  # padded, scaled [B, 3, H, W] -> {"flow": [B, 2, H, W]}
        return {"flow": self.net(image1, image2)}


RUNNERS = {"portable": Portable}
```

The core does everything else: image conversion and checks, scaling and padding as the card's `[io]` says, cropping,
output checks, the cast to float32, batching, locking and the device guard.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from fastforks._core import runner as core
from fastforks._core.preprocess import Crop, crop, pad_to, pad_to_host, scale, scale_any, scale_host
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    import torch

    from fastforks._core.runner import Forward

__all__ = [
    "Context",
    "Crop",
    "Forward",
    "NoParams",
    "Runner",
    "crop",
    "encoded_pairs",
    "pad_to",
    "scale",
    "scale_any",
    "scale_host",
]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


_Feature = TypeVar("_Feature")


def encoded_pairs(
    frames: Iterable[torch.Tensor],
    encode: Callable[[torch.Tensor, torch.Tensor], tuple[_Feature, _Feature]],
    retain: Callable[[_Feature], _Feature] | None = None,
) -> Iterator[tuple[_Feature, _Feature]]:
    """Reuse independent features for adjacent pairs without changing a two-frame encoder's batch width."""
    remaining = iter(frames)
    previous = None
    for first in remaining:
        second = next(remaining, None)
        left, right = encode(first, second if second is not None else first)
        has_pair = second is not None
        del first, second
        if previous is not None:
            yield previous, left
            previous = None
        if has_pair:
            yield left, right
            previous = right if retain is None else retain(right)
        del left, right


class Runner(core.Runner):
    """One backend of an optical-flow model family."""

    @abc.abstractmethod
    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run a batch.

        Args:
            image1: `[B, 3, H, W]` float32 on `ctx.device`, scaled and padded as the card's `[io]` says.
            image2: Same shape: the next frame.

        Returns:
            `{"flow": [B, 2, H, W]}` (any float dtype): `(dx, dy)` in pixels of the padded input, from `image1` to
            `image2`.
        """

    def pad(self, x: Any) -> tuple[Any, Crop]:  # noqa: ANN401 - a tensor, or a NumPy array on an array runner
        """Pad a scaled `[B, 3, H, W]` batch as the card's `[io] pad` says."""
        if isinstance(x, np.ndarray):  # an array runner (`arrays = "numpy"`)
            return pad_to_host(x, self.ctx.io)
        return pad_to(x, self.ctx.io)

    def resize(self, x: torch.Tensor) -> torch.Tensor:
        """Resize a scaled `[B, 3, H, W]` batch to the resolution the network works at, before the padding.

        The identity unless the family overrides it (a checkpoint its authors run at another resolution).
        """
        return x

    def restore(self, flow: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Undo `resize` on the cropped flow: back to the input `size` `(H, W)`, in input pixels."""
        del size
        return flow

    def module(self) -> torch.nn.Module:
        """The plain-PyTorch network as an `nn.Module`, as `torch.export` / ONNX export see it.

        It maps `(image1, image2)` padded and scaled `[B, 3, H, W]` to the flow `[B, 2, H, W]`. Portable runners
        implement it.

        Raises:
            NotImplementedError: The backend has no exportable module.
        """
        return super().module()
