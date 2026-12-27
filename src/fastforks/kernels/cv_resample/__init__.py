"""CUDA resampling with the same coefficient tables as portable edge preprocessing, and small edge-model kernels."""

import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear
from fastforks.shared.cv2_resize import Kind, _area, _cubic

_SIGNATURE = "ppppppiiiiiiil"
SIGNATURES = {
    "cv_cubic": _SIGNATURE,
    "cv_area": _SIGNATURE,
    "cv_cubic_lv": "ppppppppiiiiiil",
    "blur17_h": "pppiii",
    "blur17_v_min": "ppppiiii",
    "conv7_to1_sigmoid": "ppppiii",
    "u8_levels": "ppl",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


@functools.lru_cache(maxsize=64)
def _tables(n: int, out: int, kind: Kind, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    idx, weights = (_cubic if kind == "cubic" else _area)(n, out)
    return idx.to(device), weights.to(device)


@functools.lru_cache(maxsize=64)
def _float_weights(n: int, out: int, device: torch.device) -> torch.Tensor:
    return _tables(n, out, "cubic", device)[1].float()


def resize(x: torch.Tensor, h: int, w: int, kind: Kind, *, levels: bool = True) -> torch.Tensor:
    """Apply horizontal and vertical taps without materializing tap-expanded images."""
    b, c, height, width = x.shape
    ix, wx = _tables(width, w, kind, x.device)
    iy, wy = _tables(height, h, kind, x.device)
    out = x.new_empty((b, c, h, w), dtype=torch.float32)
    lib = load(x.device)
    # `cv_cubic` rounds levels too; `cv_cubic_lv` is the faster kernel for them
    if kind == "cubic" and levels:
        lib.launch(
            "cv_cubic_lv",
            *linear(out.numel()),
            x.float().contiguous(),
            ix,
            wx,
            iy,
            wy,
            _float_weights(width, w, x.device),
            _float_weights(height, h, x.device),
            out,
            height,
            width,
            h,
            w,
            ix.shape[1],
            iy.shape[1],
            out.numel(),
        )
        return out
    rounding = int(levels) * (1 + int(kind == "area" and width % w == 0 and height % h == 0))
    lib.launch(
        "cv_" + kind,
        *linear(out.numel()),
        x.float().contiguous(),
        ix,
        wx,
        iy,
        wy,
        out,
        height,
        width,
        h,
        w,
        ix.shape[1],
        iy.shape[1],
        rounding,
        out.numel(),
    )
    return out


def tapped(
    x: torch.Tensor, rows: tuple[torch.Tensor, torch.Tensor], columns: tuple[torch.Tensor, torch.Tensor]
) -> torch.Tensor:
    """Output row `i` is the sum of `weights[i] * x[rows[i]]`, the columns alike, in float32.

    `rows`, `columns`: `(int64 indices, float32 weights)`, both `[size, taps]`, packed. `x`: `[B, C, H, W]`.
    """
    (iy, wy), (ix, wx), (b, c, height, width) = rows, columns, x.shape
    (h, ny), (w, nx) = iy.shape, ix.shape
    out = x.new_empty((b, c, h, w), dtype=torch.float32)
    sizes = height, width, h, w, nx, ny, 0, out.numel()
    load(x.device).launch("cv_area", *linear(out.numel()), x.float().contiguous(), ix, wx, iy, wy, out, *sizes)
    return out


def image_levels(image: torch.Tensor) -> torch.Tensor:
    """Round normalized image samples to the input detector's eight-bit levels."""
    x = image.float().contiguous()
    out = torch.empty_like(x)
    load(x.device).launch("u8_levels", *linear(x.numel()), x, out, x.numel())
    return out


def blur_minus_min(x: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """`(gaussian(x) - x).amin(1).clamp(0, 255)` of `[B, C, H, W]` float32, `taps`: the 17 float32 blur weights.

    The blur as `F.conv2d(F.pad(x, reflect), taps, groups=C)` along each axis on CUDA float32, bit for bit.
    """
    b, c, h, w = x.shape
    x = x.contiguous()
    hb = torch.empty_like(x)
    out = x.new_empty((b, h, w))
    lib = load(x.device)
    lib.launch("blur17_h", ((w + 127) // 128, b * c * h, 1), (128, 1, 1), x, taps, hb, b * c, h, w)
    lib.launch("blur17_v_min", ((w + 127) // 128, b * h, 1), (128, 1, 1), hb, x, taps, out, b, c, h, w)
    return out


# conv7_to1_sigmoid's input channels, reflection pad and outputs per 8-lane group (kStrip): fixed in the kernel
_HEAD_CHANNELS, _HEAD_PAD, _HEAD_STRIP = 64, 3, 8


def conv7_to1_sigmoid(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """`sigmoid(conv2d(reflection_pad(x, 3), weight) + bias)` of fp16 `[B, 64, H, W]`: `[B, 1, H, W]` fp16.

    `weight`: the float32 `[49 * 64]` taps (row-major dy, dx, then channel), `bias`: one float32. One kernel instead
    of a pad and cuDNN's 64 -> 1 conv (a 128-wide output tile for one channel): line art at 512 x 896 on the Jetson
    Orin ~16 ms in cuDNN.
    """
    b, c, h, w = x.shape
    if c != _HEAD_CHANNELS or x.dtype != torch.float16 or min(h, w) <= _HEAD_PAD:
        msg = f"conv7_to1_sigmoid: fp16 [B, 64, H >= 4, W >= 4], got {x.dtype} {tuple(x.shape)}"
        raise ValueError(msg)
    x = x.contiguous(memory_format=torch.channels_last)
    out = x.new_empty((b, 1, h, w))
    load(x.device).launch("conv7_to1_sigmoid", *linear(b * h * -(-w // _HEAD_STRIP) * 8), x, weight, bias, out, b, h, w)
    return out
