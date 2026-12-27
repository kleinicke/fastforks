"""Restoration API: `list_models`, `model_card`, `load`, `RestorationModel` and `RestorationResult`."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import arrays, registry
from fastforks._core import model as core
from fastforks._core.api import is_path, task_api
from fastforks._core.arguments import typo_checked_load
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.checkpoint import load_state_dict
from fastforks._core.errors import InputError, OptionsError, WeightsError
from fastforks._core.image import (
    ImageLike,
    VideoLike,
    read_ahead,
    to_rgb_batch,
    to_rgb_batches,
    unbatch,
    video_frames,
)
from fastforks._core.lazy import lazy
from fastforks._core.model import Backend
from fastforks._core.outputs import ImageOutput, one_ahead
from fastforks._core.preprocess import scale_host
from fastforks.restoration._runner import Crop, crop, scale
from fastforks.shared.cuda_graphs import graph_replay_allowed, graph_tile

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    import torch

    from fastforks._core.cards import Dtype, Io, ModelCard
    from fastforks._core.model import ModeArg
    from fastforks.restoration._runner import Runner
else:
    torch = lazy("torch")


__all__ = [
    "Backend",
    "RestorationModel",
    "RestorationResult",
    "list_models",
    "load",
    "model_card",
]

TASK = "restoration"
OVERLAP = 32  # tile overlap in input pixels, as ComfyUI's "Upscale Image (using Model)" node


@dataclass(frozen=True)
class RestorationResult(ImageOutput):
    """Output of a restoration model: float32 on the model's device, `model.scale` x the input size.

    Attributes:
        image: The restored RGB image `[3, sH, sW]` (`[B, 3, sH, sW]` for batches) in `[0, 1]`, s = `model.scale`.
        model: Versioned model id, e.g. `"realesrgan-x4plus@1"`.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults (they change the numerics).
    """

    _image = "image"

    image: torch.Tensor
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)


class RestorationModel(core.Model):
    """A loaded restoration (super-resolution) model. Call it with an image (or a batch).

    It is deliberately not an `nn.Module`: calls take images of any supported type and size and do the scaling,
    padding, tiling and cropping. `module()` is the same model as an `nn.Module` for `torch.compile` / `torch.export`,
    and `export_onnx` writes it to ONNX (for TensorRT).

    An instance is not reentrant: calls from several threads are serialised (use one instance per thread to run them
    in parallel).

    Has the attributes of `fastforks.Model`.
    """

    _list_images = 1
    _per_input = ("mask",)

    _runner: Runner

    @property
    def scale(self) -> int:
        """Output size / input size (4 for a x4 upscaler)."""
        return self._runner.scale

    def module(self) -> torch.nn.Module:
        """The whole model as an `nn.Module`, for `torch.compile` and `torch.export`.

        `forward(image)` takes RGB `[B, 3, H, W]` float32 tensors in `[0, 1]` on the model's device and returns
        `[B, 3, sH, sW]` float32 in `[0, 1]`, as `RestorationModel(image).image` does for a batch without tiling
        (scaling, padding, cropping and clamping included). Inpainting models take `forward(image, mask)`, the mask
        `[B, 1, H, W]` float32 (1 = fill, else 0). Call it under `torch.inference_mode()` (or `no_grad`).

        Raises:
            BackendUnavailableError: The backend has no exportable module.
        """
        return _portable_module_class()(self._runner, super().module())

    def __call__(
        self, image: ImageLike, *, mask: ImageLike | None = None, tile: int | None = None
    ) -> RestorationResult:
        """Restore (upscale) an image.

        ```python
        result = model("photo.png")  # the whole image in one pass
        result = model("photo.png", tile=512)  # tiles of 512 px overlapping by 32, blended: less memory
        result.image  # [3, sH, sW] in [0, 1]
        model("photo.png", mask="holes.png")  # inpainting models: fill the mask's nonzero pixels
        ```

        Args:
            image: Image (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`); a batch gives
                `[B, 3, sH, sW]` images.
            mask: Only for inpainting models (`contract().inputs["mask"] == "required"`): a gray image of the same size
                (and batch, or one for all) whose nonzero pixels are filled; read like `image` (colour: the first
                channel).
            tile: Tile size in input pixels, or `None` for one pass. As ComfyUI's "Upscale Image (using Model)": tiles
                overlap by 32 px and are blended with linear ramps over the overlap; an image that fits in one tile
                is one pass.

        Returns:
            The `RestorationResult`.

        Raises:
            InputError: Unsupported or too small image; a `tile` that is not an integer above 32 px and at least the
                model's smallest input; a mask missing for a model that needs one, given to one that does not use
                it, or of another size or batch.
        """
        x = to_rgb_batch(image, self._device)
        self._check_size(x)
        if tile is not None:
            self._check_tile(tile)
        m = self._mask(mask, x)
        if m is not None:
            x = _cat_channels([x, m])
        try:
            maps = unbatch(self._batched(functools.partial(self._run, tile=tile), x), image)
        except Exception as e:
            if self._device is arrays.HOST or tile is not None or not isinstance(e, torch.OutOfMemoryError):
                raise
            h, w = x.shape[-2:]
            msg = (
                f"out of GPU memory for a {w}x{h} input in one pass: pass a smaller input or tile=512 "
                f"(tiles of 512 px, blended); {e}"
            )
            raise torch.OutOfMemoryError(msg) from e
        return RestorationResult(maps["image"], self.variant.ref, self.backend, self.options)

    def video(
        self, frames: VideoLike, *, window: int | None = None, overlap: int | None = None, tile: int | None = None
    ) -> Iterator[RestorationResult]:
        """Restore the frames of a video: one result per frame.

        ```python
        for i, result in enumerate(model.video("clip/frames")):
            result.save(f"restored/{i:05d}.png")  # or result.uint8() for a video writer
        ```

        Most models restore each frame by itself, as `model(frame)` does. The GPU works on the next frame while the
        caller uses this one, so two results are on the GPU at a time.

        SeedVR2 restores the frames together, with less flicker than single calls: the network sees `window`
        consecutive frames at once. Two windows share `overlap` frames, which are blended from one to the other. The
        colours of every frame are matched to the input. Only one window is on the GPU at a time, so a long video
        needs no more memory than a short one.

        Args:
            frames: The frames in time order: a sequence of images (paths, PIL, numpy HWC, torch CHW; one size), a
                `[T, H, W, 3]` / `[T, 3, H, W]` batch or a folder of images.
            window: SeedVR2: frames restored together (default 21), a multiple of 4 plus 1. More frames cost less time
                per frame, a little more memory.
            overlap: SeedVR2: frames two windows share (default 5), a multiple of 4 plus 1. More are smoother and
                slower.
            tile: As for an image: tiles of this size in input pixels, for less memory. Each tile is restored over the
                whole window.

        Returns:
            An iterator of `RestorationResult` (no batch dimension), in the order of the frames.

        Raises:
            InputError: An inpainting model, `window` or `overlap` for a model that restores single images, an invalid
                value of them or `tile`, or (while iterating) too small frames or, with SeedVR2, different sizes.
        """
        step = self._runner.clip_step
        if self._runner.mask == "required":
            msg = (
                f"{self.variant.ref} needs a mask per frame: call it with each frame, or use restoration.remove_objects"
            )
            raise InputError(msg)
        if tile is not None:
            self._check_tile(tile)
        clip = read_ahead(video_frames(frames))
        if not step:
            if window is not None or overlap is not None:
                msg = f"{self.variant.ref} restores each frame by itself: window and overlap are for SeedVR2"
                raise InputError(msg)
            return one_ahead(self(clip[i], tile=tile) for i in range(len(clip)))
        window, overlap = 21 if window is None else window, 5 if overlap is None else overlap
        for name, value, low in (("window", window, step + 1), ("overlap", overlap, 1)):
            if not isinstance(value, int) or isinstance(value, bool) or value < low or value % step != 1:
                msg = f"{name} must be a multiple of {step} plus 1, at least {low}, got {value!r}"
                raise InputError(msg)
        if overlap >= window:
            msg = f"overlap ({overlap}) must be smaller than window ({window})"
            raise InputError(msg)
        return self._video(clip, window, overlap, tile)

    def _video(
        self, clip: Sequence[ImageLike], window: int, overlap: int, tile: int | None
    ) -> Iterator[RestorationResult]:
        n = len(clip)
        inputs: list[torch.Tensor] = []
        tail = None  # the last frames of the window before, which this one restores again
        for start in range(0, max(1, n - overlap), window - overlap):
            stop = min(n, start + window)
            for i in range(start + len(inputs), stop):
                (x,) = to_rgb_batches((clip[i],), self._device)
                shape = tuple(inputs[0].shape) if inputs else (1, *x.shape[1:])
                if tuple(x.shape) != shape:
                    msg = f"frame {i} is {list(x.shape)}, expected {list(shape)}: one image per frame, all of one size"
                    raise InputError(msg)
                if not inputs:
                    self._check_size(x)
                inputs.append(x)
            with self._session():  # per window: other calls can run while the caller uses the results
                out = self._window(torch.cat(inputs), tile, (start, window))
                if tail is not None:
                    k = min(len(tail), len(out))
                    ramp = torch.arange(1, k + 1, device=out.device).view(-1, 1, 1, 1) / (k + 1)
                    out[:k] = torch.lerp(tail[:k], out[:k], ramp)
                done = stop - start if stop == n else window - overlap
                tail = out[done:].clone()
                results = [frame.clone() for frame in out[:done]]
                del out
            inputs = inputs[done:]
            for i in range(done):
                image, results[i] = results[i], None
                yield RestorationResult(image, self.variant.ref, self.backend, self.options)

    def _window(self, x: torch.Tensor, tile: int | None, clip: tuple[int, int]) -> torch.Tensor:
        try:
            return self._run(x, tile=tile, clip=clip)["image"]
        except torch.OutOfMemoryError as e:
            t, _, h, w = x.shape
            msg = (
                f"out of GPU memory for a window of {t} frames of {w}x{h} px: pass smaller frames, a smaller tile= "
                f"(e.g. tile={max(256, min(384, max(h, w) // 2))}) or a smaller window=; {e}"
            )
            raise torch.OutOfMemoryError(msg) from e

    def _mask(self, mask: ImageLike | None, x: torch.Tensor) -> torch.Tensor | None:
        """The binary `[B, 1, H, W]` float32 mask (1 = fill) of an inpainting model's call, else `None`."""
        need = self._runner.mask == "required"
        if mask is None:
            if need:
                msg = f"{self.variant.ref} needs a mask (gray image: nonzero = the region to fill)"
                raise InputError(msg)
            return None
        if not need:
            msg = f"{self.variant.ref} does not use a mask; call it without one"
            raise InputError(msg)
        if arrays.is_tensor(mask) or isinstance(mask, np.ndarray):
            mask = mask * 1.0 if str(mask.dtype).endswith("bool") else mask  # as `sam(...).masks`
        m = to_rgb_batch(mask, self._device)[:, :1]
        if m.shape[-2:] != x.shape[-2:] or m.shape[0] not in {1, x.shape[0]}:
            msg = (
                f"mask: {m.shape[0]} map(s) of {tuple(m.shape[-2:])} px do not match the image(s): {x.shape[0]} of "
                f"{tuple(x.shape[-2:])} px"
            )
            raise InputError(msg)
        if self._device is arrays.HOST:  # an array runner: NumPy
            return np.ascontiguousarray(
                np.broadcast_to(np.asarray(m > 0).astype(np.float32), (x.shape[0], *m.shape[1:]))
            )  # ty: ignore[invalid-return-type] - an array runner: NumPy where the base is torch-typed
        return (m > 0).float().expand(x.shape[0], -1, -1, -1).contiguous()

    def example_inputs(
        self, height: int | None = None, width: int | None = None, *, batch: int = 1
    ) -> tuple[torch.Tensor, ...]:
        """Example inputs of `module()` (as the exports trace them): the synthetic image, plus a mask if required.

        The mask `[batch, 1, height, width]` marks a centred box (half the sides) to fill.
        """
        (image,) = super().example_inputs(height, width, batch=batch)[:1]
        if self._runner.mask != "required":
            return (image,)
        return image, synthetic_mask(*image.shape[-2:], self._device).expand(image.shape[0], -1, -1, -1).contiguous()

    def _check_tile(self, tile: object) -> None:
        low = max(OVERLAP + 1, self.size_range().reject_below or self.size_range().min_size)
        if not (isinstance(tile, int) and not isinstance(tile, bool) and tile >= low):
            msg = f"tile must be an integer of at least {low} px (or None for one pass), got {tile!r}"
            raise InputError(msg)

    def _pass(self, x: torch.Tensor, clip: tuple[int, int] | None = None) -> torch.Tensor:
        """Scale, pad, run, crop, check and clamp one image or tile, or the frames of a window (`Runner.clip`)."""
        padded, finish = self._prepare_pass(x)
        if clip is not None:
            return finish(self._runner.clip(padded, *clip))
        return self._runner.run_with_post(padded, finish)

    def _prepare_pass(self, x: torch.Tensor) -> tuple[torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]:
        r, s = self._runner, self._runner.scale
        b, _, h, w = x.shape
        padded, region = r.pad(_scale(x, self.variant.io))
        output_region = Crop(region.top * s, region.left * s, h * s, w * s)
        shape = (b, 3, h * s, w * s)

        def finish(output: torch.Tensor) -> torch.Tensor:
            out = crop(output, output_region)
            out = self._check_outputs({"image": out}, {"image": shape}, cast=False)["image"]
            if isinstance(out, np.ndarray):
                return np.clip(out.astype(np.float32, copy=False), 0, 1)
            return torch.clamp(out, *_unit_bounds(out.device))  # float32 bounds: cast and clamp in one pass

        return padded, finish

    def _tiled_host(self, x: np.ndarray, tile: int) -> np.ndarray:
        """`_run`'s tiles on NumPy arrays: the same blend, no torch."""
        b, _, h, w = x.shape
        s = self._runner.scale
        out = np.zeros((b, 3, h * s, w * s), np.float32)
        weight = np.zeros((1, 1, h * s, w * s), np.float32)
        for top in _starts(h, tile):
            for left in _starts(w, tile):
                th, tw = min(tile, h - top), min(tile, w - left)
                y = self._pass(x[..., top : top + th, left : left + tw])  # ty: ignore[invalid-argument-type] - an array runner: NumPy where the base is torch-typed
                m = np.outer(_ramp_host(th * s, OVERLAP * s), _ramp_host(tw * s, OVERLAP * s))
                out[..., top * s : (top + th) * s, left * s : (left + tw) * s] += y * m
                weight[..., top * s : (top + th) * s, left * s : (left + tw) * s] += m
        return np.clip(out / weight, 0, 1)

    def _run(
        self, x: torch.Tensor, *, tile: int | None, clip: tuple[int, int] | None = None
    ) -> dict[str, torch.Tensor]:
        """One chunk, in one pass or in tiles (ComfyUI `comfy.utils.tiled_scale`, overlap 32)."""
        b, _, h, w = x.shape
        if tile is None or (h <= tile and w <= tile):
            return {"image": self._pass(x) if clip is None else self._pass(x, clip)}
        s = self._runner.scale
        if self._device is arrays.HOST:
            return {"image": self._tiled_host(x, tile)}  # ty: ignore[invalid-argument-type, invalid-return-type] - an array runner: NumPy where the base is torch-typed
        out = torch.zeros(b, 3, h * s, w * s, device=x.device)
        weight = torch.zeros(1, 1, h * s, w * s, device=x.device)
        for top, left, y in self._tiles(x, tile, clip):
            th, tw = y.shape[-2:]
            m = _ramp(th, OVERLAP * s, x.device)[:, None] * _ramp(tw, OVERLAP * s, x.device)[None, :]
            out[..., top * s : top * s + th, left * s : left * s + tw] += y * m
            weight[..., top * s : top * s + th, left * s : left * s + tw] += m
            del y, m
        return {"image": out.div_(weight).clamp_(0, 1)}

    def _tiles(
        self, x: torch.Tensor, tile: int, clip: tuple[int, int] | None = None
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Share work across adjacent tiles without changing their shapes or the blending order."""
        b, _, h, w = x.shape
        positions = itertools.product(_starts(h, tile), _starts(w, tile))
        if clip is not None:
            for i, j in positions:
                yield i, j, self._pass(x[..., i : i + tile, j : j + tile], clip)
            return
        r = self._runner
        # A multi-image batch already shares the upload at each tile position.
        count = r.tile_batch if b == 1 else 1
        if r.batch_pixels and count > 1:
            count = min(count, max(1, r.batch_pixels // (min(tile, h) * min(tile, w))))
        if count == 1:
            replay = sys.platform == "linux" and x.is_cuda and graph_replay_allowed()
            for i, j in positions:
                patch = x[..., i : i + tile, j : j + tile]
                if replay:
                    with graph_tile(complete=patch.shape[-2:] == (tile, tile)):
                        output = self._pass(patch)
                    yield i, j, output
                    del output
                else:
                    yield i, j, self._pass(patch)
            return
        while group := list(itertools.islice(positions, count)):
            tiles, posts = zip(*(self._prepare_pass(x[..., i : i + tile, j : j + tile]) for i, j in group), strict=True)
            outputs = r.run_tiles(list(tiles))
            for (i, j), post, output in zip(group, posts, outputs, strict=True):
                yield i, j, post(output)
                del output
            del outputs, tiles, posts


def _cat_channels(parts: list[torch.Tensor]) -> torch.Tensor:
    """`torch.cat` / `np.concatenate` of `[B, C, H, W]` parts along the channels."""
    if isinstance(parts[0], np.ndarray):
        return np.concatenate(parts, 1)  # ty: ignore[invalid-return-type]
    return torch.cat(parts, 1)


@functools.cache
def _unit_bounds(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """0 and 1 as one-element float32 tensors: a float16 map clamped to them comes out float32."""
    return torch.zeros(1, device=device), torch.ones(1, device=device)


def _scale(x: torch.Tensor, io: Io) -> torch.Tensor:
    """`scale` of the RGB channels; a mask channel (inpainting) stays 0 / 1 (NumPy arrays: no torch)."""
    sc: Any = scale_host if isinstance(x, np.ndarray) else scale
    if x.shape[1] == 3:  # noqa: PLR2004 - RGB
        return sc(x, io)
    return _cat_channels([sc(x[:, :3], io), x[:, 3:]])


def synthetic_mask(height: int, width: int, device: torch.device) -> torch.Tensor:
    """`[1, 1, H, W]` float32 inpainting mask: a centred box of half the sides to fill (`example_inputs`, bench)."""
    m = torch.zeros(1, 1, height, width, device=device)
    m[..., height // 4 : height - height // 4, width // 4 : width - width // 4] = 1.0
    return m


def _starts(n: int, tile: int) -> list[int]:
    """Tile starts along a side of `n` px: every `tile - OVERLAP` px, the last tile shorter (as ComfyUI)."""
    if n <= tile:
        return [0]
    return [max(0, min(n - OVERLAP, p)) for p in range(0, n - OVERLAP, tile - OVERLAP)]


def _ramp(n: int, feather: int, device: torch.device) -> torch.Tensor:
    """Blend weights along one side of a tile: linear ramps (1 / f, ..., f / f) over `feather` px at both ends."""
    v = torch.ones(n, device=device)
    if feather < n:
        a = torch.arange(1, feather + 1, device=device) / feather
        v[:feather] *= a
        v[n - feather :] *= a.flip(0)
    return v


def _ramp_host(n: int, feather: int) -> np.ndarray:
    """`_ramp` in NumPy float32."""
    v = np.ones(n, np.float32)
    if feather < n:
        a = np.arange(1, feather + 1, dtype=np.float32) / np.float32(feather)
        v[:feather] *= a
        v[n - feather :] *= a[::-1]
    return v


@functools.cache
def _portable_module_class() -> type:
    """`_PortableModule` (a torch class: defined at its first use, so importing this module does not import torch)."""

    class _PortableModule(torch.nn.Module):
        """Scaling, padding, the portable runner (its network and precision), cropping and clamping, without tiling."""

        def __init__(self, runner: Runner, net: torch.nn.Module) -> None:
            """Wrap a portable runner; `net` (its `Runner.module()`) holds the parameters."""
            super().__init__()
            self.net = net.eval().requires_grad_(requires_grad=False)  # inference only
            self._runner = runner
            self.eval()

        def forward(self, image: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            """`[B, 3, sH, sW]` float32 in `[0, 1]` of RGB `[B, 3, H, W]` in `[0, 1]` (+ inpainting: the mask)."""
            r, s = self._runner, self._runner.scale
            h, w = image.shape[-2:]
            x = image if mask is None else torch.cat([image, (mask > 0).to(image.dtype)], 1)
            padded, region = r.pad(_scale(x, r.ctx.io))
            out = crop(r(padded)["image"], Crop(region.top * s, region.left * s, h * s, w * s))
            return out.float().clamp(0, 1)

    return _PortableModule


def bench_inputs(model: RestorationModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: one synthetic image `[1, 3, H, W]` in one pass (+ inpainting: a synthetic mask)."""
    image = synthetic_image(size.height, size.width, input_device(model))
    if model._runner.mask != "required":  # noqa: SLF001 - the task's own runner contract
        return (image,), {}
    return (image,), {"mask": synthetic_mask(size.height, size.width, input_device(model))}


list_models, model_card, _load = task_api(TASK, RestorationModel)

_WRAPPERS = ("params_ema", "params-ema", "params", "state_dict", "model", "net")  # entries of training frameworks


def _read(path: Path) -> dict[str, torch.Tensor]:
    """The state dict of a checkpoint file: unwrapped from BasicSR's `params_ema` / `params` and similar entries."""
    sd: Mapping[str, Any] = load_state_dict(path, strip="")
    for k in _WRAPPERS:
        inner = sd.get(k)
        if isinstance(inner, dict):
            sd = inner
            break
    return {k.removeprefix("module.").removeprefix("netG."): v for k, v in sd.items() if isinstance(v, torch.Tensor)}


def _detect(sd: Mapping[str, torch.Tensor], name: str) -> tuple[ModelCard, str, dict[str, Any], dict[str, Any]]:
    """`(card, variant id, params, mapped state dict)` of the family whose `from_checkpoint` recognises `sd`."""
    families = {card.family: card for card, _ in registry.cards(TASK).values()}
    readers = [(c, f) for c in families.values() if (f := getattr(registry.import_model(c), "from_checkpoint", None))]
    for card, read in readers:
        found = read(sd)
        if found is not None:
            return card, *found
    msg = (
        f"{name}: unsupported architecture; fastforks.restoration.load(path) reads the networks of"
        f" {', '.join(c.name for c, _ in readers)} (keys of the original code or of spandrel's formats)"
    )
    raise WeightsError(msg)


def _checkpoint_family(path: str | os.PathLike[str]) -> str | None:
    """The family `load(path)` builds for a checkpoint file (`"realesrgan"`, `"span"`, `"swinir"`), or `None`.

    `None` for a file `load` cannot load: an unsupported architecture or configuration, or not a checkpoint.
    """
    try:
        return _detect(_read(Path(os.fspath(path))), Path(path).name)[0].family
    except (WeightsError, OSError, RuntimeError, ValueError):
        return None


def load(
    model: str | os.PathLike[str],
    *,
    mode: ModeArg = "auto",
    device: str | torch.device | None = None,
    dtype: Dtype | torch.dtype | None = None,
    weights: str | os.PathLike[str] | None = None,
    **options: object,
) -> RestorationModel:
    """Load a restoration model: a model id, or an upscaler checkpoint file of a supported architecture.

    A path (`PathLike`, a string with a slash or backslash, or ending in `.pth .pt .safetensors .ckpt .bin .onnx`) is a
    checkpoint file, e.g. one of ComfyUI's `models/upscale_models`: the architecture and its parameters (scale, blocks,
    channels, ...) are read from the state dict, and keys of other layouts of the same network (ESRGAN's old `model.N`
    keys, spandrel's formats) are mapped; the model is built as the nearest variant of the family (`model.variant`)
    with these parameters and loaded strictly. Not hash-checked: the golden parity does not apply. Anything else is a
    model id (`list_models()`), loaded as by every task's `load` (`help(fastforks.stereo.load)` has the details).

    Args:
        model: Model id (optionally `@revision`), or the path of a checkpoint file.
        mode: `"auto"`, `"portable"` or `"kernels"`, as every task's `load`.
        device: As every task's `load`.
        dtype: As every task's `load`.
        **options: Load options of a model id (card `[options]`, e.g. `tile=256`); not for a checkpoint file.
        weights: Your own copy of a model id's weights; not for a checkpoint file (that is the weights).

    Returns:
        The loaded model.

    Raises:
        ModelNotFoundError: Unknown id or revision.
        OptionsError: As every task's `load`; options or `weights` with a checkpoint file.
        WeightsError: Missing or unreadable file, or an architecture or configuration fastforks does not implement
            (the message says which).
    """
    if not is_path(model):
        return _load(str(model), mode=mode, device=device, dtype=dtype, weights=weights, **options)
    if options or weights is not None:
        msg = f"{str(model)!r} is a checkpoint file: options and weights= are for model ids"
        raise OptionsError(msg)
    p = Path(os.fspath(model)).expanduser()
    if not p.is_file():
        msg = f"{str(model)!r}: no such file"
        raise WeightsError(msg)
    card, variant_id, params, sd = _detect(_read(p), p.name)
    variant = next(v for v in card.variants if v.id == variant_id)
    variant = dataclasses.replace(variant, params={**variant.params, **params})
    return core.load_variant(
        TASK, card, variant, RestorationModel, mode=mode, device=device, dtype=dtype, weights=p, state=sd
    )


load.__module__ = f"fastforks.{TASK}"
load.__annotations__["return"] = RestorationModel  # resolved, as task_api's load
load = typo_checked_load(load)  # ty: ignore[invalid-assignment]
