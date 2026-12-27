"""The interface a frame-interpolation family implements: one `Runner` per backend, listed in `model.py` as `RUNNERS`.

```python
# interpolation/models/<family>/model.py
class Portable(Runner):
    dtypes = ("float32", "float16")  # CUDA dtypes this code implements; the card picks the validated one

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...  # build from ctx.state_dict(), move to ctx.device

    def __call__(self, image1, image2, timestep):  # padded, scaled [B, 3, H, W] -> {"frame": [B, 3, H, W]}
        return {"frame": self.net(image1, image2, timestep)}


RUNNERS = {"portable": Portable}
```

The core does everything else: image conversion and checks, scaling and padding as the card's `[io]` says, cropping,
output checks, the cast to float32, batching, locking and the device guard.
"""

from __future__ import annotations

import abc
import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import runner as core
from fastforks._core.errors import InputError
from fastforks._core.preprocess import Crop, crop, pad_to, pad_to_host, scale, scale_any, scale_host
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    import torch

    from fastforks._core.cards import Io
    from fastforks._core.runner import Forward

__all__ = ["Context", "Crop", "Forward", "NoParams", "Runner", "crop", "pad_to", "scale", "scale_any", "scale_host"]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


class Runner(core.Runner):
    """One backend of a frame-interpolation model family."""

    @abc.abstractmethod
    def __call__(self, image1: torch.Tensor, image2: torch.Tensor, timestep: float) -> dict[str, torch.Tensor]:
        """Run a batch.

        Args:
            image1: `[B, 3, H, W]` float32 on `ctx.device`, scaled and padded as the card's `[io]` says.
            image2: Same shape: the next frame.
            timestep: Time of the output frame, 0 = `image1`, 1 = `image2`.

        Returns:
            `{"frame": [B, 3, H, W]}` (any float dtype) in the input's value range.
        """

    def frames(self, image1: torch.Tensor, image2: torch.Tensor, timesteps: tuple[float, ...]) -> list[torch.Tensor]:
        """Render a padded pair at several times in order. A runner may share features within this call."""
        return [self(image1, image2, t)["frame"] for t in timesteps]

    def pad_io(self, h: int, w: int) -> Io:
        """The card's `[io]` with the padding for frames of this size at the option `flow_scale`."""
        io, flow_scale = self.ctx.io, getattr(self.ctx.params, "flow_scale", 1)
        if flow_scale != 1:
            io = dataclasses.replace(io, pad_multiple=round(io.pad_multiple / flow_scale))
            if min(h, w) * flow_scale < io.min_size:
                msg = f"flow_scale={flow_scale} needs images of at least {io.min_size / flow_scale:.0f} px (H and W)"
                raise InputError(msg)
        return io

    def pad(self, x: Any) -> tuple[Any, Crop]:  # noqa: ANN401 - a tensor, or a NumPy array on an array runner
        """Pad a scaled `[B, 3, H, W]` batch as `pad_io` says."""
        io = self.pad_io(*x.shape[-2:])
        if isinstance(x, np.ndarray):  # an array runner (`arrays = "numpy"`)
            return pad_to_host(x, io)
        return pad_to(x, io)

    def module(self) -> torch.nn.Module:
        """The plain-PyTorch network as an `nn.Module`, as `torch.export` / ONNX export see it.

        It maps `(image1, image2)` padded and scaled `[B, 3, H, W]` to the middle frame `[B, 3, H, W]` (time 0.5).
        Portable runners implement it.

        Raises:
            NotImplementedError: The backend has no exportable module.
        """
        return super().module()
