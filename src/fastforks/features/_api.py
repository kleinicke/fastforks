"""Backbone feature API: `list_models`, `model_card`, `load`, and the `FeaturesModel` / `FeaturesResult` types."""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from fastforks._core import arrays
from fastforks._core import model as core
from fastforks._core import runner as _core_runner
from fastforks._core.api import task_api
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, VideoLike, is_batch, to_rgb_batch, unbatch, video_frames
from fastforks._core.lazy import lazy
from fastforks._core.model import Backend
from fastforks._core.netsize import check_network_size
from fastforks._core.outputs import NumpyOutputs
from fastforks._core.preprocess import resize_crop_scale_kernel, resize_library, scale, scale_host, unit_float

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch
    import torch.nn.functional as F

    from fastforks._core.cards import Io
    from fastforks.features._runner import Runner
else:
    torch = lazy("torch")
    F = lazy("torch.nn.functional")


__all__ = ["Backend", "FeaturesModel", "FeaturesResult", "list_models", "load", "model_card", "network_size"]

TASK = "features"
Size = int | tuple[int, int] | None
Layers = int | Sequence[int] | Literal["all"]


@dataclass(frozen=True)
class FeaturesResult(NumpyOutputs):
    """Backbone features of an image, on the model's device, float32, named and laid out as Hugging Face's output.

    Shapes are for one image; a batch adds a leading `B`. Tokens are `[N, C]` with `N = num_prefix_tokens + h * w`:
    the cls token, then the register tokens, then the patch grid `grid = (h, w)` row-major (DINOv3 ConvNeXt: the pooled
    token, then the final feature map).

    Attributes:
        last_hidden_state: All tokens after the final norm `[N, C]`.
        pooler_output: The model's image embedding `[C]` (the cls token after the final LayerNorm, not unit length;
            ConvNeXt: the pooled mean after its LayerNorm; the family's pool where its card says, e.g. C-RADIO's
            summary `[3 * C]`; `Model.pooler_size` channels).
        hidden_states: As HF `output_hidden_states=True`: a tuple of `num_layers + 1` entries, entry 0 the embedding
            output, entry i the output of block i, before the final norm, each `[N, C]`; entries not requested with
            `layers=` are `None`. `None` if no layers were requested.
        layers: The `hidden_states` indices that were computed (sorted, non-negative).
        grid: Patch grid `(h, w)` of the network input.
        grid_t: Token frames of a video model's clip (`T / 2` for V-JEPA 2): the tokens are `grid_t * h * w`, frame by
            frame; `None` for image models and for images.
        num_prefix_tokens: Tokens in front of the patch grid (cls + registers).
        num_register_tokens: Register tokens among them.
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
    """

    last_hidden_state: torch.Tensor
    pooler_output: torch.Tensor | None
    hidden_states: tuple[torch.Tensor | None, ...] | None
    layers: tuple[int, ...]
    grid: tuple[int, int]
    num_prefix_tokens: int
    num_register_tokens: int
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)
    grid_t: int | None = None

    @property
    def cls_token(self) -> torch.Tensor:
        """The first token of `last_hidden_state` `[C]` (ConvNeXt: the pooled token)."""
        return self.last_hidden_state[..., 0, :]

    @property
    def register_tokens(self) -> torch.Tensor:
        """Register tokens `[R, C]` (`R = num_register_tokens`, may be 0)."""
        return self.last_hidden_state[..., 1 : 1 + self.num_register_tokens, :]

    @property
    def patch_tokens(self) -> torch.Tensor:
        """Patch tokens `[h * w, C]` of `last_hidden_state`, row-major."""
        return self.last_hidden_state[..., self.num_prefix_tokens :, :]

    def feature_map(self, layer: int | None = None) -> torch.Tensor:
        """Patch tokens as a channel-first grid `[C, h, w]` (video clips: `[C, grid_t, h, w]`).

        Args:
            layer: `None` for `last_hidden_state`, else a computed `hidden_states` index (negative counts from the end).

        Raises:
            InputError: `layer` was not computed.
        """
        if layer is None:
            t = self.last_hidden_state
        else:
            hs = self.hidden_states or ()
            t = hs[layer] if -len(hs) <= layer < len(hs) else None
            if t is None:
                msg = f"hidden state {layer} was not computed (computed: {list(self.layers)}); pass layers= to the call"
                raise InputError(msg)
        p = t[..., self.num_prefix_tokens :, :]
        grid = self.grid if self.grid_t is None else (self.grid_t, *self.grid)
        return p.transpose(-1, -2).reshape(*p.shape[:-2], p.shape[-1], *grid)


def _own(x: torch.Tensor | None) -> torch.Tensor | None:
    """`x` in memory of its own: an index of embeddings must not keep the token maps they were cut from."""
    if x is None:
        return None
    if arrays.is_tensor(x):
        return x.clone() if x.untyped_storage().nbytes() > x.nbytes else x
    return x if x.base is None else x.copy()  # ty: ignore[unresolved-attribute] - a NumPy array (an array runner)


def network_size(h: int, w: int, size: Size, multiple: int) -> tuple[int, int]:
    """The network input size for an `h x w` image: each side a multiple of `multiple` (the patch stride).

    `size=None` keeps the image size, `int` scales the shorter side to `size` (aspect ratio kept); both then round
    every side to the nearest multiple (at least one). `(height, width)` is used as given and must be multiples.

    Raises:
        InputError: An explicit `(height, width)` that is not a multiple of `multiple`, or a size < 1.
    """

    def snap(x: float) -> int:
        return max(multiple, round(x / multiple) * multiple)

    if size is None:
        return snap(h), snap(w)
    if _is_int(size):
        size = int(size)  # ty: ignore[invalid-argument-type]
        if size < 1:
            msg = f"size must be >= 1, got {size}"
            raise InputError(msg)
        s = size / min(h, w)
        return check_network_size(h, w, snap(h * s), snap(w * s))
    if not isinstance(size, (tuple, list)) or len(size) != 2 or not all(map(_is_int, size)):  # noqa: PLR2004
        msg = f"size must be None, an int (shorter side) or (height, width) ints, got {size!r}"
        raise InputError(msg)
    sh, sw = int(size[0]), int(size[1])
    if sh < 1 or sw < 1 or sh % multiple or sw % multiple:
        msg = f"size {tuple(size)}: height and width must be positive multiples of {multiple}"
        raise InputError(msg)
    return sh, sw


def _is_int(v: object) -> bool:
    """An integer (numpy integers too), not a bool."""
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _prepare_host(x: np.ndarray, hw: tuple[int, int], io: Io) -> np.ndarray:
    """`prepare` of a NumPy batch (an array runner): `mlx_resize`'s antialiased filter, no torch."""
    from fastforks.shared.mlx_resize import antialias_host  # noqa: PLC0415 - MLX runners only

    if tuple(x.shape[-2:]) != hw:
        if io.interpolation not in {"bilinear", "bicubic"}:
            msg = f"the array path resizes bilinear or bicubic, the card says {io.interpolation!r}"
            raise InputError(msg)
        x = antialias_host(x, hw, io.interpolation)
        if io.interpolation == "bicubic":
            x = np.clip(x, 0, 1)
    return scale_host(x, io)


def prepare(x: torch.Tensor, hw: tuple[int, int], io: Io) -> torch.Tensor:
    """`[B, 3, H, W]` RGB in `[0, 1]` -> resized to `hw` (`io.interpolation`, antialiased) and normalised."""
    if isinstance(x, np.ndarray):
        return _prepare_host(x, hw, io)  # ty: ignore[invalid-return-type] - an array runner's batch
    if tuple(x.shape[-2:]) != hw:
        x = F.interpolate(x, size=hw, mode=io.interpolation, antialias=io.interpolation != "nearest")
        if io.interpolation == "bicubic":  # bicubic overshoots; PIL on uint8 clamps to the range
            x = x.clamp(0, 1)
    return scale(x, io)


class FeaturesModel(core.Model):
    """A loaded backbone. Call it with an image (or a batch) to get its features.

    `module()` is the plain network for export: `[B, 3, H, W]` RGB in `[0, 1]` -> `last_hidden_state` `[B, N, C]`,
    with the default input handling of a call (`size=None`, normalised).

    Besides the attributes of `fastforks.Model`:

    Attributes:
        stride: Patch size: the network input's sides are multiples of it (card `[io] pad.multiple`).
        hidden_size: Channels per token.
        num_layers: Blocks (HF `hidden_states` has `num_layers + 1` entries).
        num_prefix_tokens: Tokens in front of the patch grid (cls + registers).
        num_register_tokens: Register tokens among them.
        pooler_size: Channels of `pooler_output` (`hidden_size`, except C-RADIO: 3 x `hidden_size`).
        input_size: Side of the square a CLIP-type model was trained at, its default network input (else `None`).
    """

    _list_images = 1

    _runner: Runner

    def __init__(self, runner: Runner, backend: Backend, options: Mapping[str, Any]) -> None:
        """Wrap a runner (built by `load`)."""
        super().__init__(runner, backend, options)
        self.stride = self.variant.io.pad_multiple
        self.hidden_size = runner.hidden_size
        self.num_layers = runner.num_layers
        self.num_prefix_tokens = runner.num_prefix_tokens
        self.num_register_tokens = runner.num_register_tokens
        self.pooler_size = runner.pooler_size or runner.hidden_size
        self.input_size: int | None = {**self.card.params, **self.variant.params}.get("input_size") or None
        self._resize = resize_library(self)

    def _network_size(self, h: int, w: int, size: Size = None) -> tuple[int, int]:
        if size is None and self.input_size:
            return self.input_size, self.input_size
        return network_size(h, w, size, self.stride)

    def _prepare(self, x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        io = self.variant.io
        y = resize_crop_scale_kernel(x, io, self._resize, target=hw)
        return prepare(unit_float(x), hw, io) if y is None else y

    def __call__(self, image: ImageLike, *, size: Size = None, layers: Layers = ()) -> FeaturesResult:
        """Extract features of an image.

        The image is resized (never cropped or padded) to the network size, then normalised as the card's `[io]`
        says. The resize uses `[io] interpolation` (antialiased; as the HF image processors: bicubic for DINOv2,
        bilinear for DINOv3) and makes each side a multiple of `stride`.

        Args:
            image: Image (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`).
            size: `None`: keep the image size, each side rounded to the nearest multiple of `stride` (global attention
                grows with the square of the token count: pass a size for large photos); CLIP, SigLIP 2, BioCLIP and
                PE-Core: the square they were trained at (`input_size`), other sizes give worse embeddings.
                `int`: scale the shorter side to `size` (aspect ratio kept), then round each side.
                `(height, width)`: exactly this (multiples of `stride`).
            layers: `hidden_states` entries to compute, HF indexing (0 = embeddings, i = block i, -1 = last block),
                or `"all"`; default none.

        Returns:
            The result; a batch keeps the leading `B`.

        Raises:
            InputError: Unsupported or too small image, bad `size`, `layers` out of range or not supported.
        """
        x = to_rgb_batch(image, self._device, keep_uint8=self._resize is not None)
        self._check_size(x)
        hw = self._network_size(*x.shape[-2:], size)
        idx = self._layers(layers)
        if idx and "hidden_states" not in self.variant.outputs:
            msg = f"{self.variant.ref} has no per-block hidden states; call it without layers="
            raise InputError(msg)
        out = self._batched(
            lambda xb: self._runner(self._prepare(xb, hw), idx),
            x,
        )
        return self._features(out, image, idx, hw)

    def video(self, frames: VideoLike, *, size: Size = None, layers: Layers = ()) -> FeaturesResult:
        """Features of one clip (video encoders such as V-JEPA 2).

        The frames are resized (never cropped) like a single image and normalised; the clip's tokens are the
        `(T / tubelet, h, w)` grid, frame by frame (`FeaturesResult.grid_t`), with no prefix token.

        Args:
            frames: The frames in time order: a sequence of images (paths, PIL, numpy HWC, torch CHW; one size), a
                `[T, H, W, 3]` / `[T, 3, H, W]` batch or a folder of images. `T` must be a multiple of the model's
                `tubelet` (2).
            size: As in a call (`None`: each side rounded to the nearest multiple of `stride`).
            layers: As in a call.

        Returns:
            The result of the one clip (no batch dimension).

        Raises:
            InputError: The model is an image model, `T` is not a multiple of the tubelet, or the frames are mixed-size
                or too small.
        """
        r = self._runner
        if not r.video:
            msg = (
                f"{self.variant.ref} is an image model: call it with an image or a batch, `video` is for video encoders"
            )
            raise InputError(msg)
        if hasattr(frames, "ndim"):  # a numpy or torch frame batch
            x = to_rgb_batch(cast("torch.Tensor", frames), self._device)
        else:
            parts = [to_rgb_batch(f, self._device) for f in video_frames(frames)]
            for t, f in enumerate(parts):
                if f.shape[0] != 1 or f.shape[-2:] != parts[0].shape[-2:]:
                    msg = f"video frame {t} has shape {tuple(f.shape)}; frames must be single images of one size"
                    raise InputError(msg)
            # an array (MLX) runner's frames are NumPy where the types say torch
            joined: Any = np.concatenate(parts) if isinstance(parts[0], np.ndarray) else torch.cat(parts)
            x = joined
        t = x.shape[0]
        if t == 0 or t % r.tubelet:
            msg = f"{self.variant.ref}: a clip has a multiple of {r.tubelet} frames, got {t}"
            raise InputError(msg)
        self._check_size(x)
        hw = self._network_size(*x.shape[-2:], size)
        idx = self._layers(layers)
        if idx and "hidden_states" not in self.variant.outputs:
            msg = f"{self.variant.ref} has no per-block hidden states; call it without layers="
            raise InputError(msg)
        with self._session():
            out = r(prepare(x, hw, self.variant.io)[None], idx)
        return self._finish(self._features(out, None, idx, hw, grid_t=t // r.tubelet), arrays.get_outputs())

    def _features(
        self,
        out: dict[str, torch.Tensor],
        image: ImageLike | None,
        idx: tuple[int, ...],
        hw: tuple[int, int],
        *,
        grid_t: int | None = None,
    ) -> FeaturesResult:
        """The checked maps of a runner call as a result (`image=None`: a clip, no batch dimension)."""
        b, c = out["last_hidden_state"].shape[0], self.hidden_size
        n = self.num_prefix_tokens + (grid_t or 1) * (hw[0] // self.stride) * (hw[1] // self.stride)
        shapes = {
            "last_hidden_state": (b, n, c),
            "pooler_output": (b, self.pooler_size),
            "hidden_states": (b, len(idx), n, c),
        }
        maps = self._check_outputs(out, shapes)
        batched = image is not None and is_batch(image)
        maps = unbatch(maps, image) if image is not None else {k: v[0] for k, v in maps.items()}
        hidden = None
        if idx:
            slots: list[torch.Tensor | None] = [None] * (self.num_layers + 1)
            stacked = maps["hidden_states"]
            for j, i in enumerate(idx):
                slots[i] = stacked[:, j] if batched else stacked[j]
            hidden = tuple(slots)
        return FeaturesResult(
            last_hidden_state=maps["last_hidden_state"],
            pooler_output=_own(maps.get("pooler_output")),
            hidden_states=hidden,
            layers=idx,
            grid=(hw[0] // self.stride, hw[1] // self.stride),
            num_prefix_tokens=self.num_prefix_tokens,
            num_register_tokens=self.num_register_tokens,
            model=self.variant.ref,
            backend=self.backend,
            options=self.options,
            grid_t=grid_t,
        )

    def _layers(self, layers: Layers) -> tuple[int, ...]:
        n = self.num_layers + 1
        if isinstance(layers, str):
            if layers == "all":
                return tuple(range(n))
            msg = f"layers={layers!r}: pass 'all', an int or a sequence of ints"
            raise InputError(msg)
        raw: Any = layers  # checked here: ints (numpy too) or an iterable of them
        try:
            seq = (raw,) if _is_int(raw) else tuple(raw)
        except TypeError:
            seq = (raw,)  # not iterable: reported below
        bad = [i for i in seq if not _is_int(i) or not -n <= int(i) < n]
        if bad:
            msg = f"layers {bad}: hidden_states indices are -{n}..{n - 1} (0 = embeddings, i = block i) or 'all'"
            raise InputError(msg)
        return tuple(sorted({int(i) % n for i in seq}))

    def module(self) -> torch.nn.Module:
        """`[B, 3, H, W]` RGB in `[0, 1]` -> `last_hidden_state` `[B, N, C]` (default input handling, plain PyTorch).

        Raises:
            BackendUnavailableError: The backend has no exportable module (e.g. `kernels`).
        """
        net = super().module()
        io = self.variant.io

        def fwd(_net: torch.nn.Module, image: torch.Tensor) -> torch.Tensor:
            return net(prepare(image, self._network_size(*image.shape[-2:]), io))

        return _core_runner.Forward(net, fwd)


def bench_inputs(model: FeaturesModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: one synthetic image `[1, 3, H, W]`, run at its size (sides rounded to the stride)."""
    image = synthetic_image(size.height, size.width, input_device(model))
    if getattr(model, "input_size", None) is None:
        return (image,), {}
    return (image,), {"size": network_size(size.height, size.width, None, model.stride)}


list_models, model_card, load = task_api(TASK, FeaturesModel)
