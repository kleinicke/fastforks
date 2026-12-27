"""Input handling every task shares, as the card's `[io]` says: value range, padding, resizing and cropping.

Plain functions on `[B, C, H, W]` tensors (traceable by dynamo and exportable), used by the task cores and by
families that handle their own inputs (`io = "raw"`).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as F

    from fastforks._core.cards import Io
    from fastforks._core.model import Model
else:
    torch = lazy("torch")
    F = lazy("torch.nn.functional")


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Crop(NamedTuple):  # not a frozen dataclass: dynamo of torch < 2.10 cannot build one in a traced graph
    """Region of the original image inside a padded one."""

    top: int
    left: int
    height: int
    width: int


def crop(x: torch.Tensor, region: Crop) -> torch.Tensor:
    """Crop the last two dims of `x` to `region` (a function, not a method: traceable by dynamo of torch < 2.10)."""
    return x[..., region.top : region.top + region.height, region.left : region.left + region.width]


def pad_widths(h: int, w: int, io: Io) -> tuple[int, int, int, int]:
    """`F.pad` widths (left, right, top, bottom) that bring `h, w` to multiples of `io.pad_multiple`.

    `centre` matches upstream `InputPadder` ('sintel' mode); `top_right` pads on top and on the right, `bottom_right`
    below and on the right; `none` pads nothing.
    """
    if io.pad_mode == "none":
        return 0, 0, 0, 0
    ph, pw = (-h) % io.pad_multiple, (-w) % io.pad_multiple
    if io.pad_mode == "top_right":
        return 0, pw, ph, 0
    if io.pad_mode == "bottom_right":
        return 0, pw, 0, ph
    return pw // 2, pw - pw // 2, ph // 2, ph - ph // 2


def pad_to(x: torch.Tensor, io: Io) -> tuple[torch.Tensor, Crop]:
    """Pad `[B, C, H, W]` as `io` says; returns the padded tensor and the crop that undoes it."""
    h, w = x.shape[-2:]
    pads = pad_widths(h, w, io)
    if any(pads):
        x = F.pad(x, pads, mode="replicate") if io.pad_fill == "replicate" else F.pad(x, pads)
    return x, Crop(pads[2], pads[0], h, w)


def pad_to_host(x: np.ndarray, io: Io) -> tuple[np.ndarray, Crop]:
    """`pad_to` of a `[B, C, H, W]` NumPy array (no torch): replicate or zero fill."""
    h, w = x.shape[-2:]
    left, right, top, bottom = pad_widths(h, w, io)
    if left or right or top or bottom:
        widths = ((0, 0), (0, 0), (top, bottom), (left, right))
        x = np.pad(x, widths, mode="edge") if io.pad_fill == "replicate" else np.pad(x, widths)
    return x, Crop(top, left, h, w)


@functools.cache
def _channels(values: tuple[float, ...], device: torch.device) -> torch.Tensor:
    """`[1, C, 1, 1]` constant on `device`, made once (a new CUDA tensor from a list is a blocking host copy)."""
    return torch.tensor(values, device=device, dtype=torch.float32).view(1, -1, 1, 1)


def mean_std(io: Io) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
    """The per-channel `(mean, std)` that `scale` normalises with, or `None` if `io.input` is no normalisation."""
    if io.input == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    if io.input == "mean_std":
        return tuple(io.mean), tuple(io.std)
    return None


def scale(x: torch.Tensor, io: Io) -> torch.Tensor:
    """`[0, 1]` RGB -> the value range the network expects (`io.input`)."""
    if io.input == "0-255":
        return x * 255.0
    if (norm := mean_std(io)) is not None:
        mean, std = norm
        if torch.compiler.is_compiling() or torch.jit.is_tracing():  # traced graphs keep their constants inline
            m, s = (torch.tensor(v, device=x.device, dtype=torch.float32).view(1, 3, 1, 1) for v in (mean, std))
        else:
            m, s = _channels(tuple(mean), x.device), _channels(tuple(std), x.device)
        return (x - m) / s
    return x


def resize_crop(x: torch.Tensor, io: Io) -> torch.Tensor:
    """Resize the shorter side to `io.resize` (antialiased), then centre-crop `io.crop` x `io.crop` (0: skip either).

    The torchvision / timm eval transform (`Resize(resize)` + `CenterCrop(crop)`), on the GPU. With `io.pad_square`
    the image is first pasted centred on a square of that value (PIL `paste` at `((side - w) // 2, (side - h) // 2)`);
    with `io.stretch` both sides are resized to `io.resize` (Hugging Face `ViTImageProcessor`).
    """
    if io.pad_square is not None:
        h, w = x.shape[-2:]
        side = max(h, w)
        left, top = (side - w) // 2, (side - h) // 2
        if side != min(h, w):
            x = F.pad(x, (left, side - w - left, top, side - h - top), value=io.pad_square)
    if io.resize:
        h, w = x.shape[-2:]
        size = _resize_size(h, w, io)
        if size != (h, w):
            antialias = io.interpolation != "nearest"
            x = F.interpolate(x, size=size, mode=io.interpolation, antialias=antialias, align_corners=None)
            if io.interpolation == "bicubic":  # bicubic overshoots; PIL / torchvision on uint8 clamp to the range
                x = x.clamp(0, 1)
    if io.crop:
        h, w = x.shape[-2:]
        if h < io.crop or w < io.crop:  # zero-pad like torchvision's CenterCrop
            pw, ph = max(io.crop - w, 0), max(io.crop - h, 0)
            x = F.pad(x, (pw // 2, (pw + 1) // 2, ph // 2, (ph + 1) // 2))
            h, w = x.shape[-2:]
        top, left = round((h - io.crop) / 2), round((w - io.crop) / 2)
        x = x[..., top : top + io.crop, left : left + io.crop]
    return x


def _resize_size(h: int, w: int, io: Io) -> tuple[int, int]:
    """The size `resize_crop` resizes an h x w image to."""
    if io.stretch:
        return io.resize, io.resize
    # torchvision truncates the long side: 427 x 640 -> 256 x 383
    return (io.resize, max(1, int(w * io.resize / h))) if h <= w else (max(1, int(h * io.resize / w)), io.resize)


def resize_levels(image: torch.Tensor, size: tuple[int, int], *, cubic: bool = False) -> torch.Tensor:
    """Resize RGB on the 0-255 scale for models trained with byte inputs. Return float32 levels.

    On CPU use the integer antialiasing filter. On other devices resize in float32 and round the
    result. Keep byte inputs intact until the resize so there is no full-size float round trip.
    """
    x = image if image.dtype == torch.uint8 else (image.float() * 255).round().clamp_(0, 255)
    if x.shape[-2:] == size:
        return x.float()
    cpu = x.device.type == "cpu"
    pixels = x.to(torch.uint8) if cpu else x.float()
    y = F.interpolate(pixels, size, mode="bicubic" if cubic else "bilinear", antialias=True, align_corners=False)
    return y.float() if cpu else y.round().clamp_(0, 255)


def unit_float(x: torch.Tensor) -> torch.Tensor:
    """A uint8 image as float32 in [0, 1]; a float one as it is."""
    return x / 255 if x.dtype == torch.uint8 else x


def resize_library(model: Model) -> Any:  # noqa: ANN401 - a kernel module or None
    """The `lib` of `resize_crop_scale_kernel`: `torch_resize` where the model's kernels include it (CUDA only)."""
    if model.backend.mode != "kernels" or model.device.type != "cuda":  # MLX kernels run on a `cpu` host device
        return None
    if "torch_resize" not in model.card.kernel_libs_on(model.device):
        return None
    from fastforks.kernels import torch_resize  # noqa: PLC0415 - optional kernel library

    return torch_resize


def resize_crop_scale_kernel(
    x: torch.Tensor,
    io: Io,
    lib: Any,  # noqa: ANN401 - `resize_library`
    *,
    target: tuple[int, int] | None = None,
) -> torch.Tensor | None:
    """`scale(resize_crop(x, io), io)` with `torch_resize.resize_crop` (`lib`), same bits.

    For features, pass the patch-aligned target to resize the full image without a crop.
    Resize and scale the requested window in one or two launches. None where it does not apply (no `lib`, no
    antialiased resize, padding, a crop larger than the resize, an unsupported input). A uint8 image counts as
    `unit_float(x)`, without that copy.
    """
    h, w = x.shape[-2:]
    if lib is None or io.interpolation not in ("bilinear", "bicubic"):
        return None
    if target is None:
        if io.pad_square is not None or not io.resize:
            return None
        size, crop = _resize_size(h, w, io), io.crop or 0
    else:
        size, crop = target, 0
    if size == (h, w) or min(size) < crop:
        return None
    oh, ow = (crop, crop) if crop else size
    box = (round((size[0] - oh) / 2), round((size[1] - ow) / 2), oh, ow)
    mul = 255.0 if io.input == "0-255" else None
    norm = None if mul else mean_std(io)
    return lib.resize_crop(x, size, box, cubic=io.interpolation == "bicubic", mul=mul, norm=norm)


def scale_host(x: np.ndarray, io: Io) -> np.ndarray:
    """`scale` of a `[B, C, H, W]` float32 array (NumPy, no torch)."""
    if io.input == "0-255":
        return x * np.float32(255.0)
    if (norm := mean_std(io)) is not None:
        mean, std = (np.asarray(v, np.float32).reshape(1, -1, 1, 1) for v in norm)
        return (x - mean) / std
    return x


def scale_any(x: Any, io: Io) -> Any:  # noqa: ANN401 - a tensor, or a NumPy array on an array runner
    """`scale` of a tensor, `scale_host` of an array."""
    return scale_host(x, io) if isinstance(x, np.ndarray) else scale(x, io)


def resize_crop_host(x: np.ndarray, io: Io) -> np.ndarray:
    """`resize_crop` of a `[B, C, H, W]` float32 array in NumPy: the same steps as `resize_crop`.

    The antialiased resize is `shared.mlx_resize.antialias_host` (torch's filter: bicubic bit for bit, bilinear with
    other rounding in the last float32 bits).
    """
    from fastforks.shared.mlx_resize import antialias_host  # noqa: PLC0415 - MLX runners only

    if io.pad_square is not None:
        h, w = x.shape[-2:]
        side = max(h, w)
        left, top = (side - w) // 2, (side - h) // 2
        if side != min(h, w):
            x = np.pad(
                x, ((0, 0), (0, 0), (top, side - h - top), (left, side - w - left)), constant_values=io.pad_square
            )
    if io.resize:
        h, w = x.shape[-2:]
        if io.stretch:
            size = (io.resize, io.resize)
        else:
            size = (
                (io.resize, max(1, int(w * io.resize / h))) if h <= w else (max(1, int(h * io.resize / w)), io.resize)
            )
        if size != (h, w):
            if io.interpolation not in {"bilinear", "bicubic"}:
                msg = f"no NumPy resize for interpolation {io.interpolation!r}"
                raise NotImplementedError(msg)
            x = antialias_host(x, size, io.interpolation)
            if io.interpolation == "bicubic":
                x = np.clip(x, 0, 1)
    if io.crop:
        h, w = x.shape[-2:]
        if h < io.crop or w < io.crop:
            pw, ph = max(io.crop - w, 0), max(io.crop - h, 0)
            x = np.pad(x, ((0, 0), (0, 0), (ph // 2, (ph + 1) // 2), (pw // 2, (pw + 1) // 2)))
            h, w = x.shape[-2:]
        top, left = round((h - io.crop) / 2), round((w - io.crop) / 2)
        x = x[..., top : top + io.crop, left : left + io.crop]
    return x
