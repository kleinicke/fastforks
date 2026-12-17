"""The interface a stereo model family implements: one `Runner` per backend, listed in `model.py` as `RUNNERS`.

```python
# stereo/models/<family>/model.py
@dataclass(frozen=True)
class Params:  # card [params] + variant params + [options] (+ load(**options)), checked at load
    iters: int


class Portable(Runner):
    dtypes = ("float32", "float16")  # CUDA dtypes this code implements; the card picks the validated one
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...  # build from ctx.state_dict(), move to ctx.device

    def __call__(self, left, right):  # padded, scaled [B, 3, H, W] -> {"disparity": [B, H, W], ...}
        return {"disparity": self.net(left, right)[:, 0]}


RUNNERS = {"portable": Portable, "kernels": Kernels}
```

The core does everything else: image conversion and checks, scaling and padding as the card's `[io]` says (unless
`io = "raw"`), cropping, output checks, the cast to float32, batching, locking and the device guard.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from fastforks._core import runner as core
from fastforks._core.preprocess import Crop, crop, pad_to, pad_to_host, pad_widths, scale, scale_any, scale_host
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    import torch

    from fastforks._core.runner import Forward

__all__ = [
    "Context",
    "Crop",
    "Forward",
    "NoParams",
    "Runner",
    "crop",
    "pad_to",
    "pad_widths",
    "scale",
    "scale_any",
    "scale_host",
]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


class Runner(core.Runner):
    """One backend of a stereo model family.

    Class attributes (besides those of `fastforks._core.runner.Runner`):
        io: `"core"`: `__call__` gets scaled, padded inputs and returns padded maps. `"raw"`: it gets `[B, 3, H, W]`
            RGB in `[0, 1]` and returns maps of that size (for kernels that fuse scaling and padding).
    """

    io: ClassVar[Literal["core", "raw"]] = "core"

    @abc.abstractmethod
    def __call__(self, left: torch.Tensor, right: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run a batch.

        Args:
            left: `[B, 3, H, W]` float32 on `ctx.device`: scaled and padded (`io = "core"`) or raw `[0, 1]`.
            right: Same shape.

        Returns:
            Output maps `[B, H, W]` by name (any float dtype); `"disparity"` is required, all must be in
            `card.outputs`.
        """

    def pad(self, x: Any) -> tuple[Any, Crop]:  # noqa: ANN401 - a tensor, or a NumPy array on an array runner
        """Pad a scaled `[B, 3, H, W]` batch; override for `pad.fill = "family"`."""
        if isinstance(x, np.ndarray):  # an array runner (`arrays = "numpy"`)
            return pad_to_host(x, self.ctx.io)
        return pad_to(x, self.ctx.io)

    def module(self) -> torch.nn.Module:
        """The plain-PyTorch network as an `nn.Module`, as `torch.export` / ONNX export see it.

        It maps `(left, right)` padded and scaled `[B, 3, H, W]` to the disparity `[B, H, W]`. Portable runners
        implement it.

        Raises:
            NotImplementedError: The backend has no exportable module (e.g. `kernels`).
        """
        return super().module()


class IgevMetal(Runner):
    """Apple MPS mixin of an IGEV-derived family (`class MetalKernels(IgevMetal, Portable)`): Metal kernels in place.

    `geo` (the family's `FastGeoEncodingVolume`) does the geometry / correlation lookups, `gru` (its `ConvGRU`; None
    keeps the family's own update cells) runs fused; `patch_igev` also adapts the 3-D / transposed convolutions.
    """

    geo: ClassVar[type]
    gru: ClassVar[type[torch.nn.Module] | None] = None
    net: torch.nn.Module
    module = Runner.module  # the Metal kernels are not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the network (the next class's `__init__`) and switch it to the Metal kernels."""
        super().__init__(ctx)
        from fastforks.kernels import stereo_metal  # noqa: PLC0415 - needs the kernel library
        from fastforks.kernels.stereo_metal.modules import patch_igev  # noqa: PLC0415

        patch_igev(self.net, self.geo, self.gru, stereo_metal.load(ctx.device))
