"""The interface a monocular depth family implements: one `Runner` per backend, listed in `model.py` as `RUNNERS`.

```python
class Portable(Runner):
    dtypes = ("float32", "float16")
    Params = Params
    intrinsics = "optional"  # the network can use known intrinsics

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...

    def __call__(self, image, intrinsics):  # [B, 3, H, W] RGB in [0, 1], [B, 3, 3] or None
        x = resize_to_multiple(scale(image, self.ctx.io), 14)  # family-specific input handling
        return {"depth": upsample(self.net(x), image.shape[-2:])}  # maps at the input size
```

Depth families differ in how they resize their input (fixed size, multiple of 14, keep aspect...), so a runner gets
the raw image and returns maps at its size; `fastforks._core.preprocess` has the shared helpers. The core does image
conversion and checks, batching, output checks, dtype casts, locking and the device guard.

Portable runners also implement `module()` (the plain network for export); kernels runners may omit it.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from fastforks._core import runner as core
from fastforks._core.preprocess import scale
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    import torch

    from fastforks._core.runner import Forward

__all__ = ["Context", "Forward", "NoParams", "Runner", "scale"]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


class Runner(core.Runner):
    """One backend of a monocular depth family.

    Class attributes (besides those of `fastforks._core.runner.Runner`):
        intrinsics: `"unused"`: the network ignores camera intrinsics (passing them is an error). `"optional"`: it
            uses them if given (else it estimates them or assumes a default). `"required"`: it needs them.
        prompt_depth: `"required"`: the network takes a metric depth map besides the image.
        prompt_sparse: The depth map may have missing values (0, negative, NaN or inf); else it must be dense.
        prompt_scale: The metres come only from the depth map, so each one needs at least one measured value.
        assumed_camera: Without `intrinsics` an `"optional"` metric model assumes this camera ("a 1000 px focal
            length"); the call warns that the metres are then only right for it. Empty: it estimates the camera.
        video: A video model: `__call__` takes one video `[T, 3, H, W]` in time order (the model's `video`); a call
            of the model with a batch runs each image as a one-frame video (`batch = 1`).
        clip_frames: The model's `video` passes a `Clip` instead of the video tensor: `clip.shape`, and
            `clip[ids]` the frames `ids` as a `[len(ids), 3, H, W]` tensor on the device, converted and checked
            when asked for (windowed video models: one window of frames on the device, not the whole video).
    """

    intrinsics: ClassVar[Literal["unused", "optional", "required"]] = "unused"
    prompt_depth: ClassVar[Literal["unused", "required"]] = "unused"
    prompt_sparse: ClassVar[bool] = False
    prompt_scale: ClassVar[bool] = False
    video: ClassVar[bool] = False
    clip_frames: ClassVar[bool] = False
    assumed_camera: ClassVar[str] = ""

    @classmethod
    def input_use(cls, params: Any) -> dict[str, Any]:  # noqa: ANN401, ARG003 - the family's `Params`
        """`{"intrinsics": cls.intrinsics}`, plus `"prompt_depth"` for runners that take one.

        Args:
            params: The variant's `Params`.
        """
        if cls.prompt_depth == "unused":
            return {"intrinsics": cls.intrinsics}
        return {"intrinsics": cls.intrinsics, "prompt_depth": cls.prompt_depth}

    @abc.abstractmethod
    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Run a batch.

        Args:
            image: `[B, 3, H, W]` float32 RGB in `[0, 1]` on `ctx.device`.
            intrinsics: `[B, 3, 3]` float32 pinhole matrices in pixels of `image`, or `None`.

        Returns:
            Maps at the input size, among the card's `outputs`: `"depth"`, `"inverse_depth"`, `"confidence"`
            (`[B, H, W]`), `"mask"` (`[B, H, W]` bool), `"points"`, `"normals"` (`[B, H, W, 3]`) and `"intrinsics"`
            (`[B, 3, 3]`, estimated).
        """
