"""CUDA normalization and window accumulation for channels-last FP16 volume inference.

`norm_act_`: nnU-Net's conv block epilogue (`InstanceNorm3d` + `LeakyReLU`) in two passes over the activation
(per-channel shifted sums, then scale / shift / activation), instead of PyTorch's strided reductions and broadcast
elementwise kernels on `channels_last_3d`. Used by `fastforks.volume.models.totalsegmentator` (kernels mode).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core import kernels
from fastforks._core.kernels import cubin_library
from fastforks._core.upload import to_device

if TYPE_CHECKING:
    from collections.abc import Sequence

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in vol_norm.cu)
SIGNATURES = {
    "vol_ct_norm_f": "ppiilllllllffff",
    "vol_ct_norm_h": "ppiilllllllffff",
    "vol_merge_u8": "pppiiiilllllll",
    "in_stats_h": "ppiip",
    "in_final_h": "pppppiiifp",
    "in_apply_h": "ppliifp",
    "in_apply_residual_h": "ppliifppf",
    "vol_gaussian_h": "pppiiil",
    "vol_gaussian_fix_h": "ppl",
    "vol_accum_h": "pppiiiillli",
    "vol_head_accum32_h": "pppppiiiill",
    "vol_head_accum64_h": "pppppiiiill",
    "vol_head_accum128_h": "pppppiiiill",
    "vol_resize_labels1_h": "ppppppiiiiiiiiiiiiilllllfff",
    "vol_resize_labels2_h": "ppppppiiiiiiiiiiiiilllllfff",
    "vol_rotary_padded66_h": "ppppiilll",
    "vol_residual_ln_h": "ppppppilf",
}
_ROWS = 256  # threads per stats block
_GAUSSIAN_BLOCKS = 512  # fixed: bound the number of block minima
_VECTOR_BYTES = 16
_V8 = 8
ROTARY_WIDTH = 66
_ROTARY_PADDED = 72
_ROTARY_WARPS = 8
_WARP_SIZE = 32
_CUDA_GRID_YZ_MAX = 65535
_LN_MAX = 2048  # 4 floats x 32 lanes x 16 vectors per lane (vol_residual_ln_h)
_HEAD_TILES = {32: (128, 30 * 1024), 64: (256, 36 * 1024), 128: (256, 48 * 1024)}  # classes: threads, shared memory
_RESIZE_OWN, _RESIZE_PAGE = 16, 640  # channels of a thread, their distance in shared memory (vol_resize_labels*_h)
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def rotary_padded66(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """Rotate aligned CUDA FP16 BHTD projections with FP32 TD tables and zero-pad 66 channels to 72."""
    if (
        x.ndim != 4  # noqa: PLR2004 - BHTD
        or not x.is_cuda
        or x.dtype != torch.float16
        or x.shape[-1] != ROTARY_WIDTH
        or x.stride(-1) != 1
        or x.data_ptr() % 4
        or any(stride % 2 for stride in x.stride()[:3])
        or any(
            t.shape != (x.shape[2], ROTARY_WIDTH)
            or t.dtype != torch.float32
            or t.device != x.device
            or not t.is_contiguous()
            or t.data_ptr() % 8
            for t in (sin, cos)
        )
        or max(x.shape[:2]) > _CUDA_GRID_YZ_MAX
        or x.shape[2] >= 2**31
    ):
        msg = "Padded rotary needs aligned CUDA FP16 BHT66 projections and contiguous FP32 T66 angles"
        raise ValueError(msg)
    batch, heads, tokens, _ = x.shape
    out = torch.empty((batch, heads, tokens, _ROTARY_PADDED), device=x.device, dtype=x.dtype)
    if out.numel():
        pair_strides = tuple(stride // 2 for stride in x.stride()[:3])
        grid = ((tokens + _ROTARY_WARPS - 1) // _ROTARY_WARPS, heads, batch)
        block = (_ROTARY_WARPS * _WARP_SIZE, 1, 1)
        load(x.device).launch("vol_rotary_padded66_h", grid, block, x, sin, cos, out, tokens, heads, *pair_strides)
    return out


def residual_layer_norm_(
    x: torch.Tensor, branch: torch.Tensor | None, gamma: torch.Tensor | None, norm: torch.nn.LayerNorm
) -> torch.Tensor:
    """`x.addcmul_(gamma, branch)` on the FP32 residual rows, then `layer_norm(x)` as FP16, in one pass.

    The FP16 result is written over `branch` when one is given (no extra activation), else into a new tensor.

    `x`: contiguous CUDA FP32 `[..., C]`, `C % 4 == 0`, `C <= _LN_MAX`; `branch`: FP16 like `x` or None (norm only);
    `gamma` and the norm's affine parameters: FP16 `[C]`.
    """
    c = x.shape[-1] if x.ndim else 0
    halves = [t for t in (branch, gamma, norm.weight, norm.bias) if t is not None]
    if (
        x.dtype != torch.float32
        or not x.is_cuda
        or not x.is_contiguous()
        or c % 4
        or not 0 < c <= _LN_MAX
        or (branch is None) != (gamma is None)
        or norm.weight is None
        or norm.bias is None
        or (branch is not None and branch.shape != x.shape)
        or any(t.dtype != torch.float16 or t.device != x.device or not t.is_contiguous() for t in halves)
        or any(t.shape != (c,) for t in halves if t is not branch)
    ):
        msg = "residual_layer_norm_ needs a contiguous CUDA FP32 [..., C % 4 == 0] residual and FP16 branch / affines"
        raise ValueError(msg)
    y = torch.empty(x.shape, dtype=torch.float16, device=x.device) if branch is None else branch
    rows = x.numel() // c
    if rows:
        grid = ((rows + _ROTARY_WARPS - 1) // _ROTARY_WARPS, 1, 1)
        args = (x, 0 if branch is None else branch, 0 if gamma is None else gamma, norm.weight, norm.bias, y)
        load(x.device).launch("vol_residual_ln_h", grid, (_ROTARY_WARPS * _WARP_SIZE, 1, 1), *args, c, rows, norm.eps)
    return y


def normalize_ct_(
    out: torch.Tensor, image: torch.Tensor, clip: tuple[float, float], *, mean: float, std: float
) -> None:
    """Clip and normalize a strided FP32 CT channel directly into its FP32 or FP16 output."""
    if (
        image.ndim != 3  # noqa: PLR2004 - a single DHW image channel
        or not image.is_cuda
        or image.dtype != torch.float32
        or out.dtype not in (torch.float16, torch.float32)
        or out.device != image.device
        or out.shape != image.shape
    ):
        msg = "CT normalization expects matching CUDA DHW tensors with FP32 input and FP16 or FP32 output"
        raise ValueError(msg)
    # PyTorch's CUDA scalar division rounds the FP32 reciprocal before multiplying.
    invstd = torch.tensor(std, dtype=torch.float32, device="cpu").reciprocal().item()
    name = "vol_ct_norm_h" if out.dtype == torch.float16 else "vol_ct_norm_f"
    load(image.device).launch(
        name, *kernels.linear(image.numel()), image, out, *image.shape[1:],
        image.numel(), *image.stride(), *out.stride(), *clip, mean, invstd,
    )  # fmt: skip


def merge_labels(labels: torch.Tensor, lut: torch.Tensor | None, out: torch.Tensor | None = None) -> torch.Tensor:
    """Remap one CUDA label volume and overwrite prior labels wherever the mapped label is nonzero."""
    if labels.ndim != 3 or not labels.is_cuda or labels.dtype != torch.uint8:  # noqa: PLR2004 - DHW labels
        msg = "Label merging expects uint8 CUDA labels in DHW layout"
        raise ValueError(msg)
    if lut is not None and (
        lut.device != labels.device or lut.dtype != labels.dtype or lut.ndim != 1 or not lut.is_contiguous()
    ):
        msg = "Label merging expects a contiguous uint8 lookup table on the label device"
        raise ValueError(msg)
    if out is not None and (out.shape != labels.shape or out.dtype != labels.dtype or out.device != labels.device):
        msg = "The previous labels must match the new labels' shape, dtype and device"
        raise ValueError(msg)
    if out is None and lut is None:
        return labels
    write_zero = out is None
    if out is None:
        out = torch.empty_like(labels)
    load(labels.device).launch(
        "vol_merge_u8", *kernels.linear(labels.numel()), labels, lut, out,
        *labels.shape[1:], int(write_zero), 0 if lut is None else lut.numel(),
        labels.numel(), *labels.stride(), *out.stride(),
    )  # fmt: skip
    return out


def gaussian(axes: Sequence[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Generate FP16 window weights directly on CUDA from three CPU FP64 axes."""
    d, h, w = (len(axis) for axis in axes)
    normal = (axes[0][d // 2] * axes[1][h // 2] * axes[2][w // 2] / 10).view(1)
    args = to_device(torch.cat([*axes, normal]), device)
    out = torch.empty((d, h, w), dtype=torch.float16, device=device)
    smallest = torch.full((), 0x7C00, dtype=torch.int32, device=device)
    lib = load(device)
    grid, block = kernels.linear(out.numel(), _ROWS)
    lib.launch(
        "vol_gaussian_h", (min(grid[0], _GAUSSIAN_BLOCKS), 1, 1), block, args, out, smallest, d, h, w, out.numel()
    )
    lib.launch("vol_gaussian_fix_h", grid, block, out, smallest, out.numel())
    return out


def accumulate_(out: torch.Tensor, logits: torch.Tensor, gaussian: torch.Tensor) -> None:
    """Add Gaussian-weighted logits in place, rounding the product to FP16 before the addition."""
    if (
        out.ndim != 4  # noqa: PLR2004 - [C, D, H, W]
        or not out.numel()
        or out.stride(0) != 1
        or logits.shape != out.shape
        or not logits.permute(1, 2, 3, 0).is_contiguous()
        or gaussian.shape != out.shape[1:]
        or not gaussian.is_contiguous()
        or any(t.dtype != torch.float16 or t.device != out.device for t in (out, logits, gaussian))
        or not out.is_cuda
    ):
        msg = "Volume accumulation needs CUDA FP16 logits and output in channels-last layout and contiguous weights"
        raise ValueError(msg)
    channels, d, h, w = out.shape
    oz, oy, ox = out.stride()[1:]
    packed = not ((channels | oz | oy | ox) & 1 or (out.data_ptr() | logits.data_ptr()) & 3)
    count = out.numel() // (2 if packed else 1)
    load(out.device).launch(
        "vol_accum_h", *kernels.linear(count), out, logits, gaussian, channels, d, h, w, oz, oy, ox, int(packed)
    )


def head_supported(head: torch.nn.Module) -> bool:
    """Whether `head_accumulate_` runs this module: a 1x1x1 convolution of a multiple of 8 channels."""
    return (
        isinstance(head, torch.nn.Conv3d)
        and head.in_channels % _V8 == 0
        and head.kernel_size == (1, 1, 1)
        and head.groups == 1
        and head.bias is not None
    )


def head_accumulate_(out: torch.Tensor, features: torch.Tensor, head: torch.nn.Conv3d, gaussian: torch.Tensor) -> None:
    """`out += head(features) * gaussian` in one pass, with FP32 sums.

    `out`: FP16 `[classes, D, H, W]` with strides `(1, ., ., classes)`; `features`: FP16 `[C, D, H, W]`, channels-last
    contiguous; `head`: FP16 (`head_supported`); `gaussian`: contiguous FP16 `[D, H, W]`.
    """
    weight, bias = head.weight, head.bias
    if (
        out.ndim != 4  # noqa: PLR2004 - [classes, D, H, W]
        or not out.is_cuda
        or out.stride(0) != 1
        or out.stride(3) != out.shape[0]
        or features.shape[1:] != out.shape[1:]
        or not features.permute(1, 2, 3, 0).is_contiguous()
        or bias is None
        or weight.shape != (out.shape[0], features.shape[0], 1, 1, 1)
        or gaussian.shape != out.shape[1:]
        or not gaussian.is_contiguous()
        or any(t.dtype != torch.float16 or t.device != out.device for t in (out, features, weight, bias, gaussian))
        or any(t.data_ptr() % _VECTOR_BYTES for t in (features, weight, bias))
    ):
        msg = "head_accumulate_ needs CUDA FP16 channels-last features and output, an FP16 head and contiguous weights"
        raise ValueError(msg)
    classes, d, h, w = out.shape
    tile = min((t for t in _HEAD_TILES if t >= classes), default=128)
    threads, smem = _HEAD_TILES[tile]
    if out.numel():
        load(out.device).launch(
            f"vol_head_accum{tile}_h",
            (-(-w // 128) * -(-classes // tile), h, d),  # 128 voxels of a line
            (threads, 1, 1),
            *(out, features, weight, bias, gaussian),
            *(features.shape[0], classes, h, w, out.stride(1), out.stride(2)),
            smem=smem,
        )


def resize_labels_(  # noqa: PLR0913 - source slab and destination position in their respective grids
    out: torch.Tensor,
    current: torch.Tensor,
    previous: torch.Tensor | None,
    norm: torch.Tensor | None = None,
    previous_norm: torch.Tensor | None = None,
    *,
    bias: torch.Tensor | None = None,
    first_src_z: int,
    first_out_z: int,
    src_depth: int,
    dst_depth: int,
) -> None:
    """The labels (uint8 argmax, ties: the first) of FP16 scores after trilinear resampling in FP32.

    `out`: the planes from `first_out_z` on, of `dst_depth`; `current`: `[C, D, H, W]`, those from `first_src_z` on, of
    `src_depth`; `previous`: the plane before, contiguous `[H, W, C]`. `norm` `[D, H, W]` and `previous_norm` `[H, W]`:
    window weights the scores are still to be divided by. `bias`: FP32 `[C]`, then added to them.
    """
    if (
        current.ndim != 4  # noqa: PLR2004 - [C, D, H, W]
        or current.stride(0) != 1
        or current.dtype != torch.float16
        or current.device != out.device
        or out.ndim != 3  # noqa: PLR2004 - [D, H, W]
        or not out.numel()
        or not current.numel()
        or out.dtype != torch.uint8
        or not out.is_cuda
        or not out.is_contiguous()
        or not 1 <= current.shape[0] <= 256  # noqa: PLR2004 - uint8 output
    ):
        msg = "Volume label resampling needs CUDA FP16 channels-last scores and a contiguous uint8 output"
        raise ValueError(msg)
    channels, available, src_h, src_w = current.shape
    out_depth, out_h, out_w = out.shape
    if not (
        0 <= first_src_z < first_src_z + available <= src_depth
        and 0 <= first_out_z < first_out_z + out_depth <= dst_depth
    ):
        msg = "Source and destination slabs must be within the resampling grids"
        raise ValueError(msg)
    if previous is not None and (
        previous.shape != (src_h, src_w, channels)
        or previous.dtype != current.dtype
        or previous.device != current.device
        or not previous.is_contiguous()
    ):
        msg = "Previous score plane must match the current slab's CUDA device, dtype, height, width and channels"
        raise ValueError(msg)
    lanes = 1
    while lanes * _RESIZE_OWN < channels:
        lanes *= 2
    high, wide = {1: (16, 32), 2: (16, 16), 4: (8, 16), 8: (8, 8), 16: (4, 8)}[lanes]  # outputs of a block
    shared = src_h <= out_h  # the outputs of a block read at most high + 1 rows, otherwise 2 each
    high = high if shared else high // 2
    for t, shape in ((norm, current.shape[1:]), (previous_norm, (src_h, src_w))):
        if t is not None and (
            t.shape != shape or t.dtype != current.dtype or t.device != current.device or t.stride(-1) != 1
        ):
            msg = f"Window weights must be CUDA FP16 {tuple(shape)} with consecutive columns"
            raise ValueError(msg)
    if (norm is None) != (previous_norm is None) and previous is not None:
        msg = "The previous plane needs its window weights too"
        raise ValueError(msg)
    if previous_norm is not None:
        previous_norm = previous_norm.contiguous()
    if bias is not None and (
        bias.shape != (channels,) or bias.dtype != torch.float32 or bias.device != out.device or bias.stride(0) != 1
    ):
        msg = f"The bias must be {channels} consecutive CUDA FP32 values"
        raise ValueError(msg)
    strides = current.stride()[1:]
    odd = any(s % 2 for s in (channels, *strides)) or current.data_ptr() % 4
    load(out.device).launch(
        "vol_resize_labels1_h" if odd else "vol_resize_labels2_h",
        (-(-out_h // high) * -(-out_w // wide), 1, 1),
        (high * wide * lanes, 1, 1),
        *(out, current, previous, norm, previous_norm, bias, channels, src_depth, src_h, src_w, first_src_z),
        *(out_h, out_w, out_depth, first_out_z, high, wide, lanes, int(shared), *strides),
        *((0, 0) if norm is None else norm.stride()[:2]),
        *(src_depth / dst_depth, src_h / out_h, src_w / out_w),
        smem=_RESIZE_PAGE * _RESIZE_OWN * 4,
    )


def supported(x: torch.Tensor) -> bool:
    """Whether `norm_act_` takes `x`: nonempty CUDA fp16 `[N, C, D, H, W]`, channels-last, C % 8 == 0, aligned."""
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and x.ndim == 5  # noqa: PLR2004
        and x.numel() > 0
        and x.shape[1] % _V8 == 0
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and x.data_ptr() % 16 == 0
    )


def residual_supported(x: torch.Tensor, residual: torch.Tensor) -> bool:
    """Whether a residual can be fused into the aligned activation's in-place epilogue."""
    return (
        supported(x)
        and supported(residual)
        and residual.device == x.device
        and residual.shape == x.shape
        and abs(x.data_ptr() - residual.data_ptr()) >= x.nbytes
    )


def scales(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    *,
    conv_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """`[N, C, 2]`: scale and shift of `InstanceNorm3d` for each channel of `x` (+ `conv_bias`, rounded to fp16)."""
    if not supported(x):
        msg = "Volume norm needs a nonempty, aligned CUDA fp16 channels-last volume with channels divisible by 8"
        raise ValueError(msg)
    n, c = x.shape[:2]
    if any(
        t.dtype != x.dtype or t.device != x.device or t.shape != (c,) or not t.is_contiguous() for t in (weight, bias)
    ):
        msg = "Volume norm needs contiguous fp16 scale and bias vectors with one element per channel"
        raise ValueError(msg)
    s = x[0, 0].numel()
    lib = load(x.device)
    stats = torch.empty((n, c, 2), dtype=torch.float32, device=x.device)
    c8 = c // _V8
    rows = max(_ROWS // c8, 1)
    blocks = min(max(s // (rows * 64), 1), 1024)
    partial = torch.empty((n, blocks, c, 2), dtype=torch.float32, device=x.device)
    lib.launch("in_stats_h", (blocks, n, 1), (c8, rows, 1), x, partial, s, c, conv_bias, smem=rows * c8 * 16 * 4)
    final = (x, partial, stats, weight, bias, blocks, s, c, float(eps), conv_bias)
    lib.launch("in_final_h", ((c + 31) // 32, n, 1), (32, 8, 1), *final)
    return stats


def apply_(  # noqa: PLR0913 - the residual's epilogue
    x: torch.Tensor,
    stats: torch.Tensor,
    slope: float,
    *,
    conv_bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    residual_slope: float = 1.0,
) -> torch.Tensor:
    """`leaky_relu(x * scale + shift, slope)` in place (`scales`); with a residual `leaky_relu(.. + residual)` of it."""
    if residual is not None and not residual_supported(x, residual):
        msg = "Expected a non-overlapping, aligned residual with the same activation shape and layout"
        raise ValueError(msg)
    n, c = x.shape[:2]
    if not supported(x) or stats.shape != (n, c, 2) or stats.dtype != torch.float32 or not stats.is_contiguous():
        msg = "Volume norm needs an fp16 channels-last volume and contiguous fp32 [N, C, 2] scales and shifts"
        raise ValueError(msg)
    total = x.numel() // _V8
    lib = load(x.device)
    args = (*kernels.linear(total), x, stats, total, x[0, 0].numel(), c, float(slope), conv_bias)
    if residual is None:
        lib.launch("in_apply_h", *args)
    else:
        lib.launch("in_apply_residual_h", *args, residual, float(residual_slope))
    return x


def norm_act_(  # noqa: PLR0913 - two distinct bias vectors in the convolution and normalization
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    slope: float,
    *,
    conv_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize and activate in place, optionally adding the convolution bias with fp16 rounding first."""
    if conv_bias is not None:
        if conv_bias.dtype != x.dtype or conv_bias.device != x.device or conv_bias.shape != x.shape[1:2]:
            msg = "Expected one convolution bias per channel on the activation device and dtype"
            raise ValueError(msg)
        conv_bias = conv_bias.contiguous()
        if conv_bias.data_ptr() % _VECTOR_BYTES:
            conv_bias = conv_bias.clone()
    return apply_(x, scales(x, weight, bias, eps, conv_bias=conv_bias), slope, conv_bias=conv_bias)


class ImageNorm(torch.nn.Module):
    """Evaluate an unaffined image instance norm and optional ReLU on a dense channels-last image."""

    ones: torch.Tensor
    zeros: torch.Tensor

    def __init__(self, norm: torch.nn.InstanceNorm2d, device: torch.device, *, relu: bool) -> None:
        """Create unit scale and zero bias for the upstream normalization."""
        super().__init__()
        self.eps = norm.eps
        self.slope = 0.0 if relu else 1.0
        self.register_buffer("ones", torch.ones(norm.num_features, device=device, dtype=torch.float16))
        self.register_buffer("zeros", torch.zeros_like(self.ones))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """View H x W as a depth-one volume; normalize the convolution output in place."""
        volume = x.contiguous(memory_format=torch.channels_last).unsqueeze(2)
        return norm_act_(volume, self.ones, self.zeros, self.eps, self.slope).squeeze(2)


def prepare_image_norms(net: torch.nn.Module, device: torch.device) -> None:
    """Fuse instance norm and an adjacent ReLU in sequential convolution blocks."""
    load(device)
    net.to(memory_format=torch.channels_last)
    for seq in list(net.modules()):
        if isinstance(seq, torch.nn.Sequential):
            for i, child in enumerate(seq):
                if isinstance(child, torch.nn.InstanceNorm2d):
                    if child.affine or child.track_running_stats or child.num_features % _V8:
                        msg = "ImageNorm requires unaffined instance norm with a multiple of eight channels"
                        raise ValueError(msg)
                    relu = i + 1 < len(seq) and isinstance(seq[i + 1], torch.nn.ReLU)
                    seq[i] = ImageNorm(child, device, relu=relu)
                    if relu:
                        seq[i + 1] = torch.nn.Identity()
