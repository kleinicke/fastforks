"""Monocular depth API: `list_models`, `model_card`, `load`, and the `DepthModel` / `DepthResult` types."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np

from fastforks._core import arrays, cameras
from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, is_batch, to_rgb_batch, to_rgb_batches
from fastforks._core.io import MAP_SUFFIXES, check_suffix, write_png_x256
from fastforks._core.lazy import lazy
from fastforks._core.linux_graph_defaults import ImageGuide
from fastforks._core.model import Backend
from fastforks._core.outputs import MapOutputs
from fastforks._core.save import CLOUD_SUFFIXES
from fastforks._core.tasks import DepthKind, spec
from fastforks._core.upload import to_device

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import torch

    from fastforks.depth._runner import Runner
else:
    torch = lazy("torch")


__all__ = ["Backend", "DepthKind", "DepthModel", "DepthResult", "list_models", "load", "model_card"]

TASK = "depth"
_STANDARD = spec(TASK).standard
_VECTOR_MAPS = ("points", "normals")
_MAP_DIMS = 2
_CLIP_DIMS = 4  # a `[T, H, W, C]` / `[T, C, H, W]` frame batch (a sequence of frames has no `ndim`)
ArrayLike: TypeAlias = "torch.Tensor | np.ndarray | Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]]"


class Clip:
    """The frames of one video, each converted to float32 RGB on the device when a `clip_frames` runner asks for it.

    `clip[ids]` is `[len(ids), 3, H, W]` (a list of frame indices); `shape` is `(T, 3, H, W)`, from frame 0.
    """

    def __init__(self, frames: Sequence[ImageLike] | np.ndarray | torch.Tensor, device: torch.device) -> None:
        """`frames` as `DepthModel.video` takes them (not empty)."""
        self.frames, self.device = frames, device
        self.batch = isinstance(frames, np.ndarray) or arrays.is_tensor(frames)
        self.first = self._convert([0])
        self.shape = (len(frames), *self.first.shape[1:])

    def __getitem__(self, ids: list[int]) -> torch.Tensor:
        """Frames `ids`, `[len(ids), 3, H, W]` on the device.

        Raises:
            InputError: A frame is not a single image of frame 0's size, or not a valid image.
        """
        return self.first if ids == [0] else self._convert(ids)

    def _convert(self, ids: list[int]) -> torch.Tensor:
        if self.batch:
            frames = cast("np.ndarray | torch.Tensor", self.frames)
            run = ids == list(range(ids[0], ids[0] + len(ids)))  # a window's new frames: a view, no gather copy
            x = frames[ids[0] : ids[0] + len(ids)] if run else frames[ids]
            if arrays.is_tensor(x):  # pinned and async: the GPU keeps working on the previous window
                x = x.numpy() if self.device is arrays.HOST else to_device(x, self.device)
            return to_rgb_batch(x, self.device)
        parts = to_rgb_batches([self.frames[i] for i in ids], self.device)
        for t, f in zip(ids, parts, strict=True):
            if f.shape[0] != 1 or (t and f.shape[-2:] != self.first.shape[-2:]):
                msg = f"video frame {t} has shape {tuple(f.shape)}; frames must be single images of one size"
                raise InputError(msg)
        if self.device is arrays.HOST:  # an array runner: NumPy frames
            return cast("torch.Tensor", np.concatenate(parts) if len(parts) > 1 else parts[0])
        return torch.cat(parts) if len(parts) > 1 else parts[0]


@dataclass(frozen=True)
class DepthResult(MapOutputs):
    """Output of a monocular depth model; maps are on the model's device and aligned with the input image.

    Shapes are for one image; a batch adds a leading `B`. Outputs the model does not produce are `None`. Vector maps
    are channel-last (`[H, W, 3]`, as MoGe / Open3D).

    Attributes:
        depth: Depth along the optical axis (z), `[H, W]` float32: metres if `kind == "metric"`, else up to an
            unknown scale (`"scale_invariant"`) or scale and shift (`"affine_invariant"`).
        inverse_depth: Inverse depth `[H, W]` float32; for `kind == "affine_invariant_inverse"` (e.g. Depth Anything
            V2 relative, MiDaS) only up to an unknown scale and shift, so it is not `1 / depth`.
        points: Camera-frame 3D points `[H, W, 3]` float32 (x right, y down, z forward), same units as `depth`.
        intrinsics: Pinhole matrix `[3, 3]` float32 in pixels of the input: the one passed in, or the model's
            estimate (MoGe: always the camera its `points` use; it follows only `fx` of given intrinsics). OpenCV
            pixel centres (pixel `i` centred at `i`, image centre `((w - 1) / 2, (h - 1) / 2)`), as
            `fastforks.stereo.geometry` and the multi-view task.
        confidence: Per-pixel confidence `[H, W]` float32 (higher is better; range model-specific).
        mask: Valid pixels `[H, W]` bool (e.g. not sky).
        normals: Unit surface normals `[H, W, 3]` float32 in the camera frame.
        extras: Further model outputs by name (e.g. rays, sky logits); leading dim as the image (none or `B`).
        kind: What `depth` / `inverse_depth` / `points` mean (card `[output] kind`; one kind per variant).
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
    """

    depth: torch.Tensor | None
    inverse_depth: torch.Tensor | None
    points: torch.Tensor | None
    intrinsics: torch.Tensor | None
    confidence: torch.Tensor | None
    mask: torch.Tensor | None
    normals: torch.Tensor | None
    extras: Mapping[str, torch.Tensor]
    kind: DepthKind
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)

    _save_fields = ("depth", "inverse_depth")
    _save_suffixes = MAP_SUFFIXES + CLOUD_SUFFIXES

    def _save_float_png(self, path: str | Path, key: str | None) -> bool:
        """Write a float map as the x256 uint16 PNG; `False` (nothing written) for an integer or bool map."""
        m = self._map(key)
        if isinstance(m, np.ndarray):
            is_float = m.dtype.kind == "f"
        else:
            is_float, m = m.is_floating_point(), m.detach().float().cpu().numpy()
        if is_float:
            write_png_x256(path, m)
        return is_float

    def save(
        self,
        path: str | Path,
        key: str | None = None,
        bits: int | None = None,
        *,
        max_depth: float | None = None,
        axes: str = "opencv",
    ) -> None:
        """Write one `[H, W]` map (`MapOutputs.save`; default `depth`, else `inverse_depth`) or the point cloud.

        `.ply` / `.las` / `.laz` write the finite `points` inside `mask`, coloured by the input image (`key` and `bits`
        are for maps); a metric result without `points` but with `depth` and `intrinsics` writes the unprojected depth.
        `max_depth=` drops points with z beyond it (metres; default: all). A `.png` of a float map (`depth`,
        `inverse_depth`) is a uint16 PNG of value x 256 with 0 = invalid, as the stereo disparity PNG (clipped at
        255.996, non-finite and negative values 0): metric depth in metres keeps 1/256 m resolution. `key="mask"`
        writes the bool mask as a 1-bit PNG.

        Args:
            path: Output file; the suffix selects the format.
            key: Output to write: a field name or an `extras` name.
            bits: Mantissa bits kept in a TIFF, 1..23, or `None` (lossless).
            max_depth: Point clouds only: drop points whose z is larger than this (`None`: keep all).
            axes: Point clouds only: `"opencv"` (default: x right, y down, z forward), `"opengl"` / `"blender"` (RUB),
                `"ros"` (FLU), `"pytorch3d"` (LUF) or a 3-letter code (one of R/L, U/D, F/B each).

        Raises:
            InputError: A cloud without `points` (and without metric `depth` + `intrinsics`), of a batch or with
                `key` / `bits`, `max_depth=` for a map, or as `MapOutputs.save`.
            OptionsError: Unknown `axes`.
        """
        suffix = check_suffix(path, self._save_suffixes, type(self).__name__)
        if suffix not in CLOUD_SUFFIXES:
            if max_depth is not None:
                msg = "max_depth= is for point clouds (.ply / .las / .laz); a map keeps every pixel"
                raise InputError(msg)
            if suffix == ".png" and self._save_float_png(path, key):
                return
            super().save(path, key, bits)
            return
        if key is not None or bits is not None:
            msg = "a point cloud writes points: key= and bits= are for maps (.tif / .npy / .pfm / .png)"
            raise InputError(msg)
        from fastforks.multiview import unproject  # noqa: PLC0415 - only for a result without `points`
        from fastforks.multiview._api import _drop  # noqa: PLC0415 - with `unproject`
        from fastforks.stereo.geometry.ply import write_cloud  # noqa: PLC0415 - as `fastforks.save`

        points, mask, image = self.points, self.mask, self.__dict__.get("_image")
        if points is None:
            if self.kind != "metric" or self.depth is None or self.intrinsics is None:
                msg = (
                    f"{self.model} returned no points and no metric depth with intrinsics to write as a point cloud:"
                    " call it with intrinsics=K (metric models), or save a map (.tif / .npy / .pfm)"
                )
                raise InputError(msg)
            depth = self.depth.reshape(-1, *self.depth.shape[-2:])
            k = self.intrinsics.reshape(-1, 3, 3)
            points = unproject(depth, k).reshape(*self.depth.shape, 3)
        if points.ndim == 4:  # noqa: PLR2004 - [B, H, W, 3]
            if points.shape[0] != 1:
                msg = f"the result holds {points.shape[0]} images: save the cloud of one image per call"
                raise InputError(msg)
            points, mask = points[0], None if mask is None else mask[0]
            image = None if image is None else image[0]
        if mask is not None:
            points = _drop(points, ~mask)
        colors = None if image is None else _channels_last(image)
        units = "metres" if self.kind == "metric" else "arbitrary (not metric)"
        write_cloud(str(path), points, colors, max_depth=max_depth, axes=axes, frame="camera", units=units)


class DepthModel(core.Model):
    """A loaded monocular depth model. Call it with an image (or a batch) and optionally its intrinsics.

    Has the attributes of `fastforks.Model`.
    """

    _list_images = 1
    _per_input = ("intrinsics", "prompt_depth")

    _runner: Runner

    def __call__(
        self, image: ImageLike, *, intrinsics: ArrayLike | None = None, prompt_depth: ArrayLike | None = None
    ) -> DepthResult:
        """Estimate depth (and whatever else the model produces) for an image.

        Args:
            image: Image (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`).
            intrinsics: Pinhole matrix `[3, 3]` (or `[B, 3, 3]`; tensor, numpy array or nested lists) in pixels of
                `image`, for models that use it (see the card); `None` lets the model estimate it. OpenCV pixel
                centres (pixel `i` centred at `i`), as the estimates.
            prompt_depth: For depth-prompted models (Prompt Depth Anything, LingBot-Depth; see the card): a metric
                depth map in metres, `[h, w]` (shared by a batch) or `[B, h, w]`, e.g. from a LiDAR; any size, it is
                resampled inside the network. It is required by those models and an error for the others. Depth
                completion models (LingBot-Depth) take maps with holes (0, NaN or inf: missing).

        Returns:
            The result; batched inputs give batched maps.

        Raises:
            InputError: Unsupported or too small image, intrinsics of the wrong shape, intrinsics passed to a model
                that does not use them, or missing for one that needs them; the same for `prompt_depth`, or a
                dense `prompt_depth` that is not a finite, positive map.
        """
        x = to_rgb_batch(image, self._device)
        self._check_size(x)
        if self._runner.video and x.shape[0] > 1:
            warnings.warn(
                f"{self.variant.ref} is a video model but a batch of {x.shape[0]} images is depth-estimated frame by "
                "frame, not as a clip (flicker); use model.video(frames) for temporal consistency",
                stacklevel=2,
            )
        k = self._intrinsics(intrinsics, x.shape[0])
        p = self._prompt(prompt_depth, x.shape[0])
        if p is None:
            maps = self._batched(
                self._runner, x, k, graph_input=image if intrinsics is None and prompt_depth is None else None
            )
        else:
            guided = ImageGuide(image, prompt_depth) if intrinsics is None else None
            maps = self._batched(self._runner, x, k, p, graph_input=guided)
        return self._result(maps, x, k, batched=is_batch(image))

    def video(self, frames: Sequence[ImageLike] | np.ndarray | torch.Tensor) -> DepthResult:
        """Depth of every frame of one video, consistent over time (video models, e.g. Video Depth Anything).

        Calling a video model with a batch gives independent frames; `video` runs the frames as one clip.

        Args:
            frames: The frames in time order: a sequence of images (paths, PIL, numpy HWC, torch CHW; one size), or a
                `[T, H, W, 3]` / `[T, 3, H, W]` batch.

        Returns:
            The result with maps `[T, h, w]`, frame `t` at index `t`.

        Raises:
            InputError: The model is an image model, or an empty, mixed-size or too small video.
        """
        if not self._runner.video:
            msg = (
                f"{self.variant.ref} is an image model: call it with an image or a batch (`video` is for video models)"
            )
            raise InputError(msg)
        if self._runner.clip_frames and getattr(frames, "ndim", _CLIP_DIMS) == _CLIP_DIMS:
            return self._finish(self._clip_video(frames), arrays.get_outputs())
        if isinstance(frames, np.ndarray | torch.Tensor):
            x = to_rgb_batch(frames, self._device)
        elif isinstance(frames, str | bytes) or not hasattr(frames, "__len__"):
            msg = f"frames must be a sequence of frames or a [T, ...] frame batch, got {type(frames).__name__}"
            raise InputError(msg)
        else:
            parts = [to_rgb_batch(f, self._device) for f in frames]
            if not parts:
                msg = "video has no frames"
                raise InputError(msg)
            for t, f in enumerate(parts):
                if f.shape[0] != 1 or f.shape[-2:] != parts[0].shape[-2:]:
                    msg = f"video frame {t} has shape {tuple(f.shape)}; frames must be single images of one size"
                    raise InputError(msg)
            x = torch.cat(parts)
        self._check_size(x)
        with self._session():
            maps = self._runner(x, None)
        return self._finish(self._result(maps, x, None, batched=True), arrays.get_outputs())

    def _clip_video(self, frames: Sequence[ImageLike] | np.ndarray | torch.Tensor) -> DepthResult:
        """`video` of a `clip_frames` runner: the frames are converted and moved to the device as it asks for them."""
        if isinstance(frames, str | bytes) or not hasattr(frames, "__len__") or not hasattr(frames, "__getitem__"):
            msg = f"frames must be a sequence of frames or a [T, ...] frame batch, got {type(frames).__name__}"
            raise InputError(msg)
        if len(frames) == 0:
            msg = "video has no frames"
            raise InputError(msg)
        clip = Clip(frames, self._device)
        self._check_size(clip.first)
        with self._session():
            maps = self._runner(cast("torch.Tensor", clip), None)  # a `clip_frames` runner reads a Clip
        return self._result(maps, clip.first if clip.shape[0] == 1 else clip, None, batched=True)

    def _result(
        self, maps: dict[str, torch.Tensor], x: torch.Tensor | Clip, k: torch.Tensor | None, *, batched: bool
    ) -> DepthResult:
        """The checked maps of `x` `[B, 3, h, w]` as a result (without the batch dim unless `batched`)."""
        b, (h, w) = x.shape[0], x.shape[-2:]
        shapes = {
            name: (b, h, w, 3)
            if name in _VECTOR_MAPS
            else (b, 3, 3)
            if name == "intrinsics"
            else (b, h, w)
            if name in _STANDARD
            else (b, *v.shape[1:])
            for name, v in maps.items()
        }
        out = self._check_outputs(maps, shapes)
        if k is not None and "intrinsics" not in out:
            out["intrinsics"] = k
        if not batched:
            out = {name: v[0] for name, v in out.items()}
        result = DepthResult(
            **{name: out.pop(name, None) for name in _STANDARD},
            extras=out,
            kind=self.variant.output_info["kind"],
            model=self.variant.ref,
            backend=self.backend,
            options=self.options,
        )
        if isinstance(x, np.ndarray) or arrays.is_tensor(x):  # not a field: colours of `save` (a cloud is of one image)
            object.__setattr__(result, "_image", x if batched else x[0])
        return result

    def example_inputs(
        self, height: int | None = None, width: int | None = None, *, batch: int = 1
    ) -> tuple[torch.Tensor, ...]:
        """Example `module()` inputs: the image `[batch, 3, H, W]`, then the prompt `[batch, 1, H/8, W/8]` if needed."""
        (image,) = super().example_inputs(height, width, batch=batch)[:1]
        if self._runner.prompt_depth != "required":
            return (image,)
        prompt = synthetic_prompt(*image.shape[-2:], self._device)
        return image, prompt.expand(batch, 1, -1, -1).contiguous()

    def _prompt(self, p: ArrayLike | None, batch: int) -> torch.Tensor | None:
        use = self._runner.prompt_depth
        if p is None:
            if use == "required":
                msg = f"{self.variant.ref} needs a depth prompt (prompt_depth=[h, w] metric depth map in metres)"
                raise InputError(msg)
            return None
        if use == "unused":
            msg = f"{self.variant.ref} does not use a depth prompt; call it without prompt_depth"
            raise InputError(msg)
        if self._device is arrays.HOST:  # an array runner (MLX): NumPy throughout, no torch
            return self._prompt_host(p, batch)  # ty: ignore[invalid-return-type] - NumPy, not torch, for an array runner
        try:
            p = torch.as_tensor(p, dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError) as e:
            msg = f"prompt_depth must be a [h, w] or [B, h, w] array: {e}"
            raise InputError(msg) from e
        if p.ndim == _MAP_DIMS:
            p = p[None]
        if p.ndim != _MAP_DIMS + 1 or p.shape[0] not in {1, batch} or min(p.shape[-2:]) < 1:
            msg = f"prompt_depth must be [h, w] or [{batch}, h, w], got shape {tuple(p.shape)}"
            raise InputError(msg)
        p = p.to(self._device)
        if not self._runner.prompt_sparse and not bool(
            torch.isfinite(p).all() & (p.amin() > 0)
        ):  # one sync, as the other input checks
            msg = "prompt_depth must be finite and positive (metres); fill missing LiDAR pixels before the call"
            raise InputError(msg)
        return p.expand(batch, -1, -1)[:, None].contiguous()  # [B, 1, h, w]

    def _prompt_host(self, p: ArrayLike, batch: int) -> np.ndarray:
        """`_prompt` for an array runner: the prompt as a NumPy `[B, 1, h, w]` array."""
        try:
            p = np.asarray(p, dtype=np.float32)
        except (TypeError, ValueError, RuntimeError) as e:
            msg = f"prompt_depth must be a [h, w] or [B, h, w] array: {e}"
            raise InputError(msg) from e
        if p.ndim == _MAP_DIMS:
            p = p[None]
        if p.ndim != _MAP_DIMS + 1 or p.shape[0] not in {1, batch} or min(p.shape[-2:]) < 1:
            msg = f"prompt_depth must be [h, w] or [{batch}, h, w], got shape {tuple(p.shape)}"
            raise InputError(msg)
        if not self._runner.prompt_sparse and not bool(np.isfinite(p).all() and np.min(p) > 0):
            msg = "prompt_depth must be finite and positive (metres); fill missing LiDAR pixels before the call"
            raise InputError(msg)
        return np.ascontiguousarray(np.broadcast_to(p, (batch, *p.shape[1:]))[:, None])

    def _intrinsics(self, k: ArrayLike | None, batch: int) -> torch.Tensor | None:
        use = self._runner.intrinsics
        if k is None:
            if use == "required":
                msg = f"{self.variant.ref} needs the camera intrinsics (intrinsics=[3, 3] pixel matrix)"
                raise InputError(msg)
            if use == "optional" and self._runner.assumed_camera:
                warnings.warn(
                    f"{self.variant.ref} was called without intrinsics: its metres assume "
                    f"{self._runner.assumed_camera}, wrong for a real camera; pass intrinsics=K (3 x 3, pixels)",
                    stacklevel=5,
                )
            return None
        if use == "unused":
            msg = f"{self.variant.ref} does not use camera intrinsics; call it without them"
            raise InputError(msg)
        if self._device is arrays.HOST:  # an array runner (MLX): NumPy throughout, no torch
            return cast("torch.Tensor", _host_intrinsics(k, batch))
        return self._device_intrinsics(k, batch)

    def _device_intrinsics(self, k: ArrayLike, batch: int) -> torch.Tensor:
        """`_intrinsics` of given matrices for a torch runner: checked, on the model's device, owned by the result."""
        try:  # where the input lives (numpy / lists: checked on the CPU, no GPU sync); may share the caller's memory
            given = k = torch.as_tensor(k, dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError) as e:
            msg = f"intrinsics must be a [3, 3] or [B, 3, 3] array: {e}"
            raise InputError(msg) from e
        if tuple(k.shape[-2:]) != (3, 3) or k.ndim not in {2, 3}:
            msg = f"intrinsics must be a [3, 3] or [B, 3, 3] array, got shape {tuple(k.shape)}"
            raise InputError(msg)
        k = k.reshape(-1, 3, 3)
        if k.shape[0] == 1:
            k = k.expand(batch, 3, 3)
        if k.shape[0] != batch:
            msg = f"intrinsics: expected 1 or {batch} matrices, got shape {tuple(k.shape)}"
            raise InputError(msg)
        host = k if k.device.type == "cpu" else k.cpu()  # one copy instead of ~10 tiny kernels and a sync on the device
        if not bool(cameras.valid(host, "intrinsics")):
            msg = f"intrinsics: {cameras.problem(host, 'intrinsics')}"
            raise InputError(msg)
        k = k.to(self._device).contiguous()
        return k.clone() if k.data_ptr() == given.data_ptr() else k  # the result owns its matrices (9 floats each)


def _host_intrinsics(k: ArrayLike, batch: int) -> np.ndarray:
    """`DepthModel._intrinsics` for an array runner: the checked NumPy `[batch, 3, 3]` float32, owned by the result."""
    try:
        a = arrays.to_numpy(k) if arrays.is_tensor(k) else np.asarray(k)
        if a.dtype.kind not in "biuf":
            msg = f"not numbers: dtype {a.dtype}"
            raise TypeError(msg)  # noqa: TRY301 - one message for every conversion failure
        with np.errstate(over="ignore"):  # beyond float32: inf, refused below
            a = a.astype(np.float32, copy=False)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"intrinsics must be a [3, 3] or [B, 3, 3] array: {e}"
        raise InputError(msg) from e
    if a.shape[-2:] != (3, 3) or a.ndim not in {2, 3}:
        msg = f"intrinsics must be a [3, 3] or [B, 3, 3] array, got shape {a.shape}"
        raise InputError(msg)
    a = a.reshape(-1, 3, 3)
    if a.shape[0] == 1:
        a = np.broadcast_to(a, (batch, 3, 3))
    if a.shape[0] != batch:
        msg = f"intrinsics: expected 1 or {batch} matrices, got shape {a.shape}"
        raise InputError(msg)
    if problem := cameras.host_problem(a, "intrinsics"):
        msg = f"intrinsics: {problem}"
        raise InputError(msg)
    return np.array(a, np.float32, order="C")  # a copy


def _channels_last(image: Any) -> Any:  # noqa: ANN401 - a tensor, or the array of an array runner
    """The input `[3, H, W]` as `[H, W, 3]` colours."""
    return np.moveaxis(image, -3, -1) if isinstance(image, np.ndarray) else image.movedim(-3, -1)


def bench_inputs(model: DepthModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: one synthetic image `[1, 3, H, W]`, plus the intrinsics / prompt the model needs."""
    h, w = size.height, size.width
    image = synthetic_image(h, w, input_device(model))
    r = model._runner  # noqa: SLF001 - the task's own runner contract
    kwargs: dict[str, Any] = {}
    if r.intrinsics == "required":
        kwargs["intrinsics"] = torch.tensor(
            [[0.9 * w, 0.0, (w - 1) / 2], [0.0, 0.9 * w, (h - 1) / 2], [0.0, 0.0, 1.0]]
        )  # OpenCV pixels
    if r.prompt_depth == "required":
        kwargs["prompt_depth"] = synthetic_prompt(h, w, input_device(model))
    return (image,), kwargs


def synthetic_prompt(h: int, w: int, device: torch.device | str) -> torch.Tensor:
    """A smooth positive depth prompt `[h // 8, w // 8]` in metres (the LiDAR-like 1/8-resolution map)."""
    if device is arrays.HOST:
        device = "cpu"
    y = torch.linspace(0, 1, max(h // 8, 1), device=device)[:, None]
    x = torch.linspace(0, 1, max(w // 8, 1), device=device)[None]
    return 1.5 + 2.0 * y + 1.0 * x + 0.3 * torch.sin(9 * x + 5 * y)


list_models, model_card, load = task_api(TASK, DepthModel)
