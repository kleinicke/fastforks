"""Frame-interpolation API: `list_models`, `model_card`, `load`, `InterpolationModel` and `InterpolationResult`."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastforks._core import arrays
from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_pair
from fastforks._core.errors import InputError
from fastforks._core.image import (
    ImageLike,
    VideoLike,
    read_ahead,
    to_rgb_batches,
    to_rgb_pair,
    unbatch,
    video_frames,
)
from fastforks._core.io import IMAGE_SUFFIXES, write_rgb
from fastforks._core.lazy import lazy
from fastforks._core.model import Backend
from fastforks._core.outputs import NumpyOutputs, save_images
from fastforks.interpolation._runner import Runner, crop, scale, scale_host

if TYPE_CHECKING:
    import os
    from collections.abc import Iterator, Mapping

    import torch

else:
    torch = lazy("torch")


__all__ = ["Backend", "InterpolationModel", "InterpolationResult", "list_models", "load", "model_card"]

TASK = "interpolation"
_MIDPOINT = 0.5
_HALVINGS = 3  # middle frames towards another time, for a model trained for the middle only


@dataclass(frozen=True)
class InterpolationResult(NumpyOutputs):
    """Output of a frame-interpolation model: float32 on the model's device, the size of the inputs.

    Attributes:
        frame: The interpolated RGB frame `[3, H, W]` (`[B, 3, H, W]` for batches) in `[0, 1]`.
        model: Versioned model id, e.g. `"rife-4.26@1"`.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults (they change the numerics).
    """

    frame: torch.Tensor
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write `frame` as `.png` / `.jpg` (8-bit) or `.npy` (float32 `[3, H, W]`); the suffix selects the format.

        A batch writes one file per image: put `{i}` in the path (`"out_{i}.png"`).

        Raises:
            InputError: Unknown suffix, or a batch and a path without `{i}`.
        """
        save_images(path, self.frame, type(self).__name__, IMAGE_SUFFIXES, write_rgb)


def _timestep(value: float) -> float:
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        msg = f"timestep must be a number in [0, 1], got {value!r}"
        raise InputError(msg)
    return float(value)


def _timesteps(values: Sequence[float]) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        msg = "timesteps must be a non-empty sequence of numbers in [0, 1]"
        raise InputError(msg)
    return tuple(_timestep(t) for t in values)


class InterpolationModel(core.Model):
    """A loaded frame-interpolation model. Call it with two images (or two batches) of the same size.

    It is deliberately not an `nn.Module`: calls take images of any supported type and size and do the scaling,
    padding and cropping. `module()` is the same model as an `nn.Module` for `torch.compile` / `torch.export`, and
    `export_onnx` writes it to ONNX (for TensorRT).

    An instance is not reentrant: calls from several threads are serialised (use one instance per thread to run them
    in parallel).

    Has the attributes of `fastforks.Model`.
    """

    _list_images = 2

    _runner: Runner

    def module(self) -> torch.nn.Module:
        """The whole model as an `nn.Module`, for `torch.compile` and `torch.export`.

        `forward(image1, image2)` takes RGB `[B, 3, H, W]` float32 tensors in `[0, 1]` on the model's device and
        returns the middle frame `[B, 3, H, W]` float32, as `InterpolationModel(image1, image2).frame` does for a batch
        (time 0.5; scaling, padding and cropping included). Call it under `torch.inference_mode()` (or `no_grad`).

        Raises:
            BackendUnavailableError: The backend has no exportable module.
        """
        return _portable_module_class()(self._runner, super().module())

    def __call__(self, image1: ImageLike, image2: ImageLike, *, timestep: float = _MIDPOINT) -> InterpolationResult:
        """Interpolate the frame between `image1` and `image2`.

        ```python
        result = model("frame_0001.png", "frame_0002.png")
        result.frame  # [3, H, W] in [0, 1]
        ```

        Args:
            image1: First frame (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`); a
                batch gives `[B, 3, H, W]` frames.
            image2: Second frame, same size and type.
            timestep: Time of the output frame in `[0, 1]`: 0 is `image1`, 1 is `image2`. FILM, `ema-vfi` and
                `ema-vfi-small` are trained for the middle only: they go to other times by middle frames of middle
                frames, one run each (0.25: two runs).

        Returns:
            The `InterpolationResult`.

        Raises:
            InputError: Unsupported, mismatched or too small inputs, or a `timestep` outside `[0, 1]`.
        """
        t = _timestep(timestep)
        t1, t2 = to_rgb_pair(image1, image2, self._device, ("image1", "image2"))
        self._check_size(t1)
        maps = unbatch(self._batched(functools.partial(self._run, timestep=t), t1, t2), image1)
        return InterpolationResult(maps["frame"], self.variant.ref, self.backend, self.options)

    @core._typo_checked  # noqa: SLF001 - preserve output conversion and the device guards
    def interpolate_many(
        self, image1: ImageLike, image2: ImageLike, *, timesteps: Sequence[float]
    ) -> list[InterpolationResult]:
        """Render several frames for one pair or batch of pairs, in the requested order.

        For 4x interpolation, use `model.interpolate_many(a, b, timesteps=(0.25, 0.5, 0.75))`.
        Each result has the shape and metadata of a single call. Repeated times are allowed.
        The inputs are read once. Runners can keep intermediate features until the last frame
        in the call, which can increase peak memory. Use separate calls to limit memory use.

        Raises:
            InputError: Invalid images, an empty sequence or a time outside `[0, 1]`.
        """
        times = _timesteps(timesteps)
        t1, t2 = to_rgb_pair(image1, image2, self._device, ("image1", "image2"))
        self._check_size(t1)
        maps = unbatch(self._between(t1, t2, times), image1)
        return [InterpolationResult(frame, self.variant.ref, self.backend, self.options) for frame in maps.values()]

    def _between(self, image1: torch.Tensor, image2: torch.Tensor, times: tuple[float, ...]) -> dict[str, torch.Tensor]:
        """The frames at `times` of a batch of pairs, in order."""
        run = functools.partial(self._run, timestep=times[0] if len(times) == 1 else times)
        return self._batched(run, image1, image2)

    def video(self, frames: VideoLike, *, timesteps: Sequence[float] = (_MIDPOINT,)) -> Iterator[InterpolationResult]:
        """Make the new frames of a video, one at a time: those between frames 0 and 1, then 1 and 2, and so on.

        ```python
        for i, new in enumerate(model.video("clip/frames")):  # twice the frame rate
            new.save(f"new/{i:05d}.png")  # belongs between frames i and i + 1
        ```

        The frames are those of `model(frames[i], frames[i + 1])`; each input frame is read and uploaded once, in the
        background while the GPU works.

        Args:
            frames: The frames in time order: a sequence of images (paths, PIL, numpy HWC, torch CHW; one size), a
                `[T, H, W, 3]` / `[T, 3, H, W]` batch or a folder of images.
            timesteps: Times of the new frames of each pair: `(0.25, 0.5, 0.75)` for four times the frame rate.

        Returns:
            An iterator of `InterpolationResult` (no batch dimension), `len(timesteps)` for each pair.

        Raises:
            InputError: Fewer than two frames, invalid `timesteps`, or (while iterating) frames of different sizes or
                too small ones.
        """
        times = _timesteps(timesteps)
        clip = video_frames(frames)
        if len(clip) < 2:  # noqa: PLR2004 - a pair
            msg = f"a video needs at least 2 frames, got {len(clip)}"
            raise InputError(msg)
        return self._video(read_ahead(clip), times)

    def _video(self, clip: Sequence[ImageLike], times: tuple[float, ...]) -> Iterator[InterpolationResult]:
        previous = None
        for i in range(len(clip)):
            (frame,) = to_rgb_batches((clip[i],), self._device)
            shape = (1, *frame.shape[1:]) if previous is None else tuple(previous.shape)
            if tuple(frame.shape) != shape:
                msg = f"frame {i} is {list(frame.shape)}, expected {list(shape)}: one image per frame, all of one size"
                raise InputError(msg)
            if previous is None:
                self._check_size(frame)
            else:
                for new in self._between(previous, frame, times).values():
                    yield InterpolationResult(new[0], self.variant.ref, self.backend, self.options)
            previous = frame

    def _run(
        self, image1: torch.Tensor, image2: torch.Tensor, *, timestep: float | tuple[float, ...]
    ) -> dict[str, torch.Tensor]:
        """The frame at one time (`"frame"`) or at several (`"0"`, `"1"`, ...) of one chunk."""
        if not getattr(self._runner.ctx.params, "middle_only", False):
            return self._pass(image1, image2, timestep=timestep)
        if not isinstance(timestep, tuple):
            return {"frame": self._halved(image1, image2, (timestep,))[0]}
        return {str(i): frame for i, frame in enumerate(self._halved(image1, image2, timestep))}

    def _halved(self, image1: torch.Tensor, image2: torch.Tensor, times: Sequence[float]) -> list[torch.Tensor]:
        """The frames at `times` of a model trained for the middle: middle frames of middle frames.

        4x interpolation of DAVIS, PSNR of the frames at 0.25 and 0.75 against asking for these times directly: FILM
        +1.5 dB, `ema-vfi` +4.1 dB. A time that `_HALVINGS` middle frames do not reach is asked for directly, between
        the two nearest ones.
        """
        frames = {0.0: image1, 1.0: image2}

        def at(time: float) -> torch.Tensor:
            low, high = 0.0, 1.0
            for _ in range(_HALVINGS if 0 < time < 1 else 0):
                mid = (low + high) / 2
                if mid not in frames:
                    frames[mid] = self._pass(frames[low], frames[high], timestep=_MIDPOINT)["frame"]
                if mid == time:
                    return frames[mid]
                low, high = (low, mid) if time < mid else (mid, high)
            return self._pass(frames[low], frames[high], timestep=(time - low) / (high - low))["frame"]

        return [at(t) for t in times]

    def _pass(
        self, image1: torch.Tensor, image2: torch.Tensor, *, timestep: float | tuple[float, ...]
    ) -> dict[str, torch.Tensor]:
        """Scale, pad, run, crop and check one chunk."""
        r = self._runner
        io = self.variant.io
        sc: Any = scale_host if self._device is arrays.HOST else scale
        (p1, region), (p2, _) = r.pad(sc(image1, io)), r.pad(sc(image2, io))
        if isinstance(timestep, tuple):
            # The translated MLX runners replace single-frame methods on a portable subclass.
            frames = Runner.frames(r, p1, p2, timestep) if self.backend.device == "mlx" else r.frames(p1, p2, timestep)
            shapes = {"frame": tuple(image1.shape)}
            return {
                str(i): self._check_outputs({"frame": crop(frame, region)}, shapes)["frame"]
                for i, frame in zip(range(len(timestep)), frames, strict=True)
            }
        out = {k: crop(v, region) for k, v in r(p1, p2, timestep).items()}
        return self._check_outputs(out, {"frame": tuple(image1.shape)})


@functools.cache
def _portable_module_class() -> type:
    """`_PortableModule` (a torch class: defined at its first use, so importing this module does not import torch)."""

    class _PortableModule(torch.nn.Module):
        """Scaling, padding, the portable runner (its network and precision) and cropping, at time 0.5."""

        def __init__(self, runner: Runner, net: torch.nn.Module) -> None:
            """Wrap a portable runner; `net` (its `Runner.module()`) holds the parameters."""
            super().__init__()
            self.net = net.eval().requires_grad_(requires_grad=False)  # inference only
            self._runner = runner
            self.eval()

        def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
            """Middle frame `[B, 3, H, W]` float32 of RGB `[B, 3, H, W]` pairs in `[0, 1]`."""
            r = self._runner
            io = r.ctx.io
            (p1, region), (p2, _) = r.pad(scale(image1, io)), r.pad(scale(image2, io))
            return crop(r(p1, p2, 0.5)["frame"], region).float()

    return _PortableModule


def bench_inputs(model: InterpolationModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: a synthetic textured pair `[1, 3, H, W]` (the second image shifted by 8 px)."""
    return synthetic_pair(size.height, size.width, input_device(model)), {}


list_models, model_card, load = task_api(TASK, InterpolationModel)
