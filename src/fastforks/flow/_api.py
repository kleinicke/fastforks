"""Optical-flow API: `list_models`, `model_card`, `load`, and the `FlowModel` / `FlowResult` types."""

from __future__ import annotations

import functools
import sys
from dataclasses import dataclass, field
from itertools import chain, pairwise
from typing import TYPE_CHECKING, Any, cast

import numpy as np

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
from fastforks._core.io import FLOW_SUFFIXES, write_flow
from fastforks._core.lazy import lazy
from fastforks._core.model import Backend
from fastforks._core.outputs import NumpyOutputs, save_images
from fastforks.flow._runner import crop, scale, scale_host

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    import torch

    from fastforks.flow._runner import Runner
else:
    torch = lazy("torch")


__all__ = ["Backend", "FlowModel", "FlowResult", "list_models", "load", "model_card"]

TASK = "flow"


def _neighbors(first: object, second: object) -> bool:
    """Prove the two batches are consecutive slices of one clip, without reading any pixels."""
    if type(first) is np.ndarray and type(second) is np.ndarray:  # exact type: not a module
        return (
            first.ndim == 4  # noqa: PLR2004 - BHWC
            and len(first) > 1
            and first.shape == second.shape
            and first.dtype == second.dtype
            and first.flags.c_contiguous
            and second.flags.c_contiguous
            and first.strides[0] > 0
            and first.strides == second.strides
            and first.ctypes.data + first.strides[0] == second.ctypes.data
        )
    if type(first) is not torch.Tensor or type(second) is not torch.Tensor:
        return False
    return bool(
        first.ndim == 4  # noqa: PLR2004 - BCHW
        and len(first) > 1
        and first.shape == second.shape
        and first.device.type in {"cpu", "cuda"}
        and first.layout == second.layout == torch.strided
        and not torch.compiler.is_compiling()
        and not torch.jit.is_tracing()
        and not torch._C._are_functorch_transforms_active()  # noqa: SLF001 - transforms can hide the storage
        and first.device == second.device
        and first.dtype == second.dtype
        and first.is_neg() == second.is_neg()
        and first.stride() == second.stride()
        and first.stride(0) > 0
        and first.storage_offset() + first.stride(0) == second.storage_offset()
        and first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
    )


@dataclass(frozen=True)
class FlowResult(NumpyOutputs):
    """Output of an optical-flow model: float32 on the model's device, aligned with the first image.

    Attributes:
        flow: Forward flow from the first image to the second, `[2, H, W]` (`[B, 2, H, W]` for batches): channel 0 is
            `dx`, channel 1 is `dy`, in pixels of the input images at their resolution. The pixel `(x, y)` of the
            first image moves to `(x + dx, y + dy)` in the second.
        model: Versioned model id, e.g. `"raft-large@1"`.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults (they change the numerics).
    """

    flow: torch.Tensor
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the flow as `.flo` (Middlebury, `[H, W, 2]` float32) or `.npy` (float32 `[2, H, W]`).

        A batch writes one file per pair: put `{i}` in the path (`"flow_{i}.flo"`).

        Raises:
            InputError: Unknown suffix, or a batch and a path without `{i}`.
        """
        save_images(path, self.flow, type(self).__name__, FLOW_SUFFIXES, write_flow)


class FlowModel(core.Model):
    """A loaded optical-flow model. Call it with two images (or two batches) of the same size.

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
        returns the flow `[B, 2, H, W]` float32, as `FlowModel(image1, image2).flow` does for a batch (scaling,
        padding and cropping included). Call it under `torch.inference_mode()` (or `no_grad`).

        Raises:
            BackendUnavailableError: The backend has no exportable module.
        """
        return _portable_module_class()(self._runner, super().module())

    def __call__(self, image1: ImageLike, image2: ImageLike) -> FlowResult:
        """Estimate the optical flow from `image1` to `image2`.

        ```python
        result = model("frame_0001.png", "frame_0002.png")
        dx, dy = result.flow  # [H, W] each, input pixels
        ```

        Args:
            image1: First image (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`); a
                batch gives `[B, 2, H, W]` flow.
            image2: Second image, same size and type.

        Returns:
            The `FlowResult`.

        Raises:
            InputError: Unsupported, mismatched or too small inputs.
        """
        adjacent = self._adjacent()
        if adjacent is not None and _neighbors(image1, image2):
            # The next batch contains every input except the first frame. Convert, check and upload each once.
            initial = cast("torch.Tensor | np.ndarray", image1)[:1]
            t1, t2 = to_rgb_batches((initial, image2), self._device)
            self._check_size(t1)
            with self._session():
                maps = self._consecutive(t1, t2, adjacent)
        else:
            t1, t2 = to_rgb_pair(image1, image2, self._device, ("image1", "image2"))
            self._check_size(t1)
            maps = unbatch(self._batched(self._run, t1, t2), image1)
        return FlowResult(maps["flow"], self.variant.ref, self.backend, self.options)

    def _adjacent(self) -> Callable[[Iterable[torch.Tensor]], Iterator[torch.Tensor]] | None:
        """The runner's pass over consecutive frames that encodes each once, where it is the faster one."""
        # On Linux, measured graph profiles for flow apply only to single pairs. Elsewhere
        # a runner with graph support can replay batches and should keep its usual path.
        r = self._runner
        if (sys.platform != "linux" and hasattr(r, "_graphs")) or hasattr(r, "_ff_eager"):
            return None
        return getattr(r, "adjacent", None)

    def video(self, frames: VideoLike) -> Iterator[FlowResult]:
        """Estimate the flow from each frame of a video to the next: `len(frames) - 1` results, one at a time.

        ```python
        for result in model.video("clip/frames"):
            dx, dy = result.flow
        ```

        Each frame is read, converted and (where the network allows it) encoded once. The results are those of
        `model(frames[i], frames[i + 1])`, except for MEMFOF on PyTorch: it also sees the frame before the pair, as it
        was trained, and is more accurate.

        Args:
            frames: The frames in time order: a sequence of images (paths, PIL, numpy HWC, torch CHW; one size), a
                `[T, H, W, 3]` / `[T, 3, H, W]` batch or a folder of images.

        Returns:
            An iterator of `FlowResult` (no batch dimension).

        Raises:
            InputError: Fewer than two frames, or (while iterating) frames of different sizes or too small ones.
        """
        clip = video_frames(frames)
        if len(clip) < 2:  # noqa: PLR2004 - a pair
            msg = f"a video needs at least 2 frames, got {len(clip)}"
            raise InputError(msg)
        return self._video(read_ahead(clip))

    def _video(self, clip: Sequence[ImageLike]) -> Iterator[FlowResult]:
        r = self._runner
        io = self.variant.io
        sc: Any = scale_host if self._device is arrays.HOST else scale
        first: list[Any] = []  # shape and padding of the first frame

        def prepared() -> Iterator[torch.Tensor]:
            for i in range(len(clip)):
                (x,) = to_rgb_batches((clip[i],), self._device)
                if not first:
                    self._check_size(x)
                shape = first[0] if first else (1, *x.shape[1:])
                if tuple(x.shape) != shape:
                    msg = f"frame {i} is {list(x.shape)}, expected {list(shape)}: one image per frame, all of one size"
                    raise InputError(msg)
                x, region = r.pad(r.resize(sc(x, io)))
                first[:] = shape, region
                yield x

        run = getattr(r, "video", None) or self._adjacent()
        flows = run(prepared()) if run else (r(a, b)["flow"][0] for a, b in pairwise(prepared()))
        for _ in range(len(clip) - 1):
            with self._session():  # per frame: other calls can run while the caller uses the result
                flow = next(flows)[None]
                shape, region = first
                flow = r.restore(crop(flow, region), shape[-2:])
                out = self._check_outputs({"flow": flow}, {"flow": (1, 2, *shape[-2:])})["flow"][0]
            yield FlowResult(out, self.variant.ref, self.backend, self.options)

    def _consecutive(
        self,
        first: torch.Tensor,
        second: torch.Tensor,
        adjacent: Callable[[Iterable[torch.Tensor]], Iterator[torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """Prepare each frame once and restore each output at the ordinary single-pair batch width."""
        r = self._runner
        io = self.variant.io
        size = (first.shape[-2], first.shape[-1])
        start, region = r.pad(r.resize(scale(first, io)))
        tail = (r.pad(r.resize(scale(frame[None], io)))[0] for frame in second)
        frames = chain((start,), tail)
        del start
        flows = [r.restore(crop(v[None], region), size) for v in adjacent(frames)]
        return self._check_outputs({"flow": torch.cat(flows)}, {"flow": (len(second), 2, *size)})

    def _run(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Scale, resize (the runner's), pad, run, crop, restore and check one chunk."""
        r = self._runner
        io = self.variant.io
        sc: Any = scale_host if self._device is arrays.HOST else scale
        (p1, region), (p2, _) = r.pad(r.resize(sc(image1, io))), r.pad(r.resize(sc(image2, io)))
        size = (image1.shape[-2], image1.shape[-1])
        out = {k: r.restore(crop(v, region), size) for k, v in r(p1, p2).items()}
        return self._check_outputs(out, {"flow": (image1.shape[0], 2, *image1.shape[-2:])})


@functools.cache
def _portable_module_class() -> type:
    """`_PortableModule` (a torch class: defined at its first use, so importing this module does not import torch)."""

    class _PortableModule(torch.nn.Module):
        """Scaling, resizing, padding, the portable runner (network, precision, autocast), cropping and restoring."""

        def __init__(self, runner: Runner, net: torch.nn.Module) -> None:
            """Wrap a portable runner; `net` (its `Runner.module()`) holds the parameters."""
            super().__init__()
            self.net = net.eval().requires_grad_(requires_grad=False)  # inference only
            self._runner = runner
            self.eval()

        def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
            """Flow `[B, 2, H, W]` float32 of RGB `[B, 3, H, W]` pairs in `[0, 1]`."""
            r = self._runner
            io = r.ctx.io
            (p1, region), (p2, _) = r.pad(r.resize(scale(image1, io))), r.pad(r.resize(scale(image2, io)))
            size = (image1.shape[-2], image1.shape[-1])
            return r.restore(crop(r(p1, p2)["flow"], region), size).float()

    return _PortableModule


def bench_inputs(model: FlowModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: a synthetic textured pair `[1, 3, H, W]` (the second image shifted by 8 px)."""
    return synthetic_pair(size.height, size.width, input_device(model)), {}


list_models, model_card, load = task_api(TASK, FlowModel)
