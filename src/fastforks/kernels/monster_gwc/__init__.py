"""RT-MonSter++'s stereo volume, lookups, warped feature error and monocular input from fp16 feature maps."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

GROUPS = 8  # of the volume
SIGNATURES = {
    "local_volume": "ppppfiiil",
    "lookup2": "pppppiiiiil",
    "lookup4": "pppppiiiiil",
    "mono_input": "pppliiiiiiii",
    "warp_sub": "ppppiiiil",
}
_CHANNELS = 96  # of the features
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def _empty(shape: tuple[int, ...], like: torch.Tensor, layout: torch.memory_format) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.float16, device=like.device, memory_format=layout)


def _features(left: torch.Tensor, right: torch.Tensor, disp: torch.Tensor) -> tuple[int, int, int]:
    b, c, h, w = left.shape
    fits = c == _CHANNELS and min(h, w) > 1 and right.shape == left.shape and disp.shape == (b, 1, h, w)
    if not (fits and _cl8(left) and _cl8(right) and disp.dtype == torch.float32 and disp.is_contiguous()):
        got = f"{tuple(left.shape)} {tuple(right.shape)} {tuple(disp.shape)}"
        msg = (
            f"monster_gwc: expected fp16 channels-last [B, {_CHANNELS}, H, W] features and fp32 disparities, got {got}"
        )
        raise ValueError(msg)
    return b, h, w


def local_volume(left: torch.Tensor, right: torch.Tensor, disp: torch.Tensor, depth: int, step: float) -> torch.Tensor:
    """`build_gwc_volume_selective` at the disparities of `get_cur_disp_range_samples` around `disp` `[B, 1, H, W]`.

    fp16 channels-last `[B, 8, depth, H, W]`, zero where a disparity points outside the right image.
    """
    b, h, w = _features(left, right, disp)
    out = _empty((b, GROUPS, depth, h, w), left, torch.channels_last_3d)
    n = b * h * w
    load(left.device).launch("local_volume", *linear(n), left, right, disp, out, step, depth, h, w, n)
    return out


def lookup(  # noqa: PLR0913, PLR0917 - the volume, the features and where to read them
    volume: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    disp: torch.Tensor,
    radius: int,
    room: int = 0,
    *,
    local: bool,
) -> torch.Tensor:
    """`_lookup` in fp16: `[volume at 2 radius + 1 bins | left x right there]`, `[B, 9 (2 radius + 1), H, W]`.

    volume: fp16 channels-last `[B, 8, D, H, W]`, read around its middle (`local`) or bin `disp`. The result is
    channels-last, zero-padded to a multiple of 8 channels, with `room` unwritten channels behind.
    """
    b, h, w = _features(left, right, disp)
    d = volume.shape[2]
    if (
        radius not in {2, 4}
        or volume.shape != (b, GROUPS, d, h, w)
        or volume.dtype != torch.float16
        or not volume.is_contiguous(memory_format=torch.channels_last_3d)
        or volume.data_ptr() % 16
    ):
        msg = f"monster_gwc: no lookup of radius {radius} in a volume {tuple(volume.shape)} {volume.dtype}"
        raise ValueError(msg)
    stride = -(-(GROUPS + 1) * (2 * radius + 1) // 8) * 8 + room
    out = _empty((b, stride, h, w), left, torch.channels_last)
    n = b * h * w
    args = volume, left, right, disp, out, stride, d, local, h, w, n
    load(left.device).launch(f"lookup{radius}", *linear(n), *args)
    return out


def mono_input(left: torch.Tensor, right: torch.Tensor, pads: tuple[int, int, int, int]) -> torch.Tensor:
    """The normalised, resized input `[2N, 3, S, S]` (fp16) of the monocular network from two `[N, 3, H, W]` (0..1).

    `Monster.infer_mono`'s: `pads` (`F.pad` order) repeats the edges; S = 7/16 of the padded width.
    """
    if left.shape != right.shape or left.shape[1] != 3 or left.dtype != torch.float32 or right.dtype != left.dtype:  # noqa: PLR2004
        msg = f"mono_input: expected two fp32 [N, 3, H, W] images, got {tuple(left.shape)} {tuple(right.shape)}"
        raise ValueError(msg)
    n, _, h, w = left.shape
    hp, wp = h + pads[2] + pads[3], w + pads[0] + pads[1]
    mid = wp // 2
    side = mid * 7 // 8
    out = left.new_empty((2 * n, 3, side, side), dtype=torch.float16)
    args = left.contiguous(), right.contiguous(), out, n, h, w, hp, wp, pads[2], pads[0], mid, side
    load(left.device).launch("mono_input", *linear(2 * n * side * side), *args)
    return out


def _cl8(t: torch.Tensor) -> bool:
    return t.dtype == torch.float16 and t.is_contiguous(memory_format=torch.channels_last) and t.data_ptr() % 16 == 0


def warp_sub(
    right: torch.Tensor, left: torch.Tensor, disp: torch.Tensor, out: torch.Tensor | None = None, c0: int = 0
) -> torch.Tensor | None:
    """`warp(right, disp) - left` as fp16 (border-padded bilinear warp by the disparity, fp32 maths).

    Written into `out[:, c0 : c0 + C]` (a channels-last fp16 buffer) or a new channels-last tensor.
    right / left: fp16 channels-last `[B, C, H, W]`, C % 8 == 0; disp: `[B, 1, H, W]`. Returns None when the
    layout does not fit (the caller keeps its PyTorch path).
    """
    b, c, h, w = left.shape
    dst = torch.empty_like(left, memory_format=torch.channels_last) if out is None else out
    if (
        c % 8
        or min(h, w) <= 1
        or right.shape != left.shape
        or disp.shape != (b, 1, h, w)
        or not (_cl8(right) and _cl8(left) and _cl8(dst))
        or dst.shape[0] != b
        or dst.shape[2:] != (h, w)
        or c0 % 8
        or c0 + c > dst.shape[1]
        or right.device != left.device
    ):
        return None
    if left.numel():
        load(left.device).launch(
            "warp_sub", *linear(left.numel() // 8), right, left, disp.float().contiguous(), dst.data_ptr() + 2 * c0,
            dst.shape[1], c, h, w, left.numel() // 8,
        )  # fmt: skip
    return dst
