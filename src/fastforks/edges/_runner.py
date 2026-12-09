"""The interface an edges family implements: one `Runner` per backend, in `model.py` as `RUNNERS`.

```python
class Portable(Runner):
    dtypes = ("float32", "float16")
    Params = Params  # with `resolution` (the card's [options])

    def __call__(self, image):  # [B, 3, H, W] RGB in [0, 1]
        x = to_detect(image, self.ctx.params.resolution)  # 0..255 at the detect size, as controlnet_aux
        return {"edges": to_input(self.net(x)[:, 0], image)}  # [B, H, W] in [0, 1], 1 = line
```

Families run at controlnet_aux's detect resolution (`resize_image`: the short side scaled to `resolution`, both sides
rounded to a multiple of 64) and return the map at the input size. Families that find line segments (M-LSD) also
return `lines`: a list of `[N, 4]` float32 tensors (x0, y0, x1, y1 in input pixels), one per image.
The core does image conversion and checks, batching, output checks, locking and the device guard.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

from fastforks._core import runner as core
from fastforks._core.netsize import check_network_size
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from fastforks._core.runner import Forward
    from fastforks.edges._ops import safe_step as safe_step  # noqa: PLC0414 - re-exported (see `__getattr__`)
    from fastforks.edges._ops import to_detect as to_detect  # noqa: PLC0414
    from fastforks.edges._ops import to_detect_cuda as to_detect_cuda  # noqa: PLC0414
    from fastforks.edges._ops import to_input as to_input  # noqa: PLC0414

__all__ = ["Context", "Forward", "NoParams", "Runner", "detect_size"]  # + the torch helpers: `__getattr__`


_OPS = ("safe_step", "to_detect", "to_detect_cuda", "to_input")  # the torch helpers (`edges._ops`), imported on use


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use) and the torch helpers of `edges._ops`."""
    if name in _OPS:
        from fastforks.edges import _ops  # noqa: PLC0415 - imports torch

        return getattr(_ops, name)
    return core.__getattr__(name)


MULTIPLE = 64  # fixed: controlnet_aux `resize_image` rounds both sides to a multiple of 64


def detect_size(height: int, width: int, resolution: int) -> tuple[int, int]:
    """controlnet_aux `resize_image`'s size: short side scaled to `resolution`, sides rounded to multiples of 64."""
    k = resolution / min(height, width)
    h, w = (round(x * k / MULTIPLE) * MULTIPLE for x in (height, width))
    return check_network_size(height, width, h, w)


class Runner(core.Runner):
    """One backend of an edges family."""

    @abc.abstractmethod
    def __call__(self, image: torch.Tensor) -> Mapping[str, torch.Tensor | list[torch.Tensor]]:
        """Run a batch.

        Args:
            image: `[B, 3, H, W]` float32 RGB in `[0, 1]` on `ctx.device`.

        Returns:
            `{"edges": [B, H, W]}` (any float dtype) in `[0, 1]` (1 = line) at the input size; line-segment families
            also `"lines"`: `B` float32 tensors `[N, 4]` (x0, y0, x1, y1 in input pixels).
        """
