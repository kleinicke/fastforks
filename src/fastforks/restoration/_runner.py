"""The interface a restoration family implements: one `Runner` per backend, listed in `model.py` as `RUNNERS`.

```python
# restoration/models/<family>/model.py
@dataclass(frozen=True)
class Params:
    scale: int  # output size / input size (every family has it)


class Portable(Runner):
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...  # build from ctx.state_dict(), move to ctx.device

    def __call__(self, image):  # padded, scaled [B, 3, H, W] -> {"image": [B, 3, scale * H, scale * W]}
        return {"image": self.net(image)}


RUNNERS = {"portable": Portable}


def from_checkpoint(sd):  # a user's state dict (`load(path)`): None if it is not this family's network
    return "<variant id>", {"scale": 4, ...}, sd  # params read from the shapes, keys mapped to the network's
```

`from_checkpoint` is optional; it raises `WeightsError` for its network in a configuration the code does not run.

The core does everything else: image conversion and checks, scaling and padding as the card's `[io]` says, tiling,
cropping (`scale` x the padding), clamping to `[0, 1]`, output checks, the cast to float32, batching, locking and the
device guard.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from fastforks._core import runner as core
from fastforks._core.errors import InputError
from fastforks._core.preprocess import Crop, crop, pad_to, pad_to_host, scale
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from fastforks._core.runner import Forward

__all__ = ["Context", "Crop", "Forward", "NoParams", "Runner", "aligned_face", "crop", "pad_to", "scale"]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


class Runner(core.Runner):
    """One backend of a restoration family.

    Class attributes (besides those of `fastforks._core.runner.Runner`):
        mask: `"unused"`: the network takes the image only (passing a mask is an error). `"required"` (inpainting):
            it needs a mask; `__call__` gets it as a 4th input channel.
        clip_step: Frames per step in time of a network that restores the frames of a video together: `clip` takes
            windows of `clip_step * n + 1` frames. 0: single images only.
    """

    # Opt in to packing neighboring tiles in the image batch. The API also
    # applies the runner's pixel budget and preserves the order of blending.
    tile_batch: int = 1
    mask: ClassVar[Literal["unused", "required"]] = "unused"
    clip_step: ClassVar[int] = 0

    @classmethod
    def input_use(cls, params: Any) -> dict[str, Any]:  # noqa: ANN401, ARG003 - the family's `Params`
        """`{"mask": cls.mask}`.

        Args:
            params: The variant's `Params`.
        """
        return {"mask": cls.mask}

    @property
    def scale(self) -> int:
        """Output size / input size (the family's `Params.scale`)."""
        return self.ctx.params.scale

    @abc.abstractmethod
    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run a batch.

        Args:
            image: `[B, 3, H, W]` float32 on `ctx.device`, scaled and padded as the card's `[io]` says; with
                `mask = "required"` `[B, 4, H, W]`: the RGB channels, then the mask (1 = the region to fill, else 0).

        Returns:
            `{"image": [B, 3, scale * H, scale * W]}` (any float dtype) in the input's value range.
        """

    def clip(self, frames: torch.Tensor, start: int, window: int) -> torch.Tensor:
        """Restore consecutive frames of a video together (runners with a `clip_step`).

        Args:
            frames: At most `window` frames `[T, 3, H, W]`, scaled and padded as for `__call__`.
            start: The index of the first one in the video, a multiple of `clip_step`.
            window: Frames per window; the last window of a video can be shorter.

        Returns:
            `[T, 3, scale * H, scale * W]`.
        """
        raise NotImplementedError

    def run_tiles(self, tiles: list[torch.Tensor]) -> list[torch.Tensor]:
        """Run independent padded tiles in order. Only runners opting into tile_batch receive groups."""
        return [self(tile)["image"] for tile in tiles]

    def run_with_post(self, image: torch.Tensor, post: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """Run a batch and apply its output transform, which returns a new tensor."""
        return post(self(image)["image"])

    def pad(self, x: Any) -> tuple[Any, Crop]:  # noqa: ANN401 - a tensor, or a NumPy array on an array runner
        """Pad a scaled `[B, C, H, W]` batch as the card's `[io] pad` says (fill `family`: override this)."""
        if isinstance(x, np.ndarray):  # an array runner: NumPy
            return pad_to_host(x, self.ctx.io)
        return pad_to(x, self.ctx.io)

    def module(self) -> torch.nn.Module:
        """The plain-PyTorch network as an `nn.Module`, as `torch.export` / ONNX export see it.

        It maps a padded and scaled `[B, 3, H, W]` batch (`[B, 4, H, W]` with the mask) to
        `[B, 3, scale * H, scale * W]`. Portable runners implement it.

        Raises:
            NotImplementedError: The backend has no exportable module.
        """
        return super().module()


def aligned_face(x: Any, n: int, family: str) -> tuple[Any, Crop]:  # noqa: ANN401 - a tensor or a NumPy array
    """No padding (a face family's `pad`): the network takes exactly the aligned `n` x `n` face crop `x`."""
    h, w = x.shape[-2:]
    if (h, w) != (n, n):
        msg = f"{family} restores an aligned {n} x {n} face crop, got {h} x {w} (resize or align the face first)"
        raise InputError(msg)
    return x, Crop(0, 0, h, w)
