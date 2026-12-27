"""Fast-ACVNet's volumes and disparity attention: correlation, candidate selection and regression, one pass each."""

from __future__ import annotations

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear
from fastforks.kernels.cudnn_hacc import first_channels

SIGNATURES = {
    "weighted": "ppppiiiii",
    "weighted8": "ppppiiiii",
    "norm_corr": "pppiiiiiii",
    "gate": "ppppiiiii",
    "corr_stem": "pppppiiii",
    "softmax_topk": "pppiiiiillll",
    "attention_up": "pppiiiiiillllff",
    "attention_topk": "ppppppiiiiii",
    "regress_top2": "pppiii",
    "context_up": "pppiii",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_CORR_TILE = 32, 24  # norm_corr (volume.cu NCX, NCD): pixels x disparities per block
_CORR_GROUP = 48  # norm_corr (volume.cu NCM): most channels of a group
_STEM_SLAB = 4  # corr_stem (volume.cu CSD): disparities per thread
_DEPTH = 64  # the kernels' disparity buffer


def _need(*, ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _packs(*maps: torch.Tensor) -> bool:
    """Whether the kernels can read the maps in 16-byte packs of 8 channels."""
    return all(m.dtype == torch.float16 and m.shape[1] % 8 == 0 and m.data_ptr() % 16 == 0 for m in maps)


def norm_corr(left: torch.Tensor, right: torch.Tensor, depth: int, groups: int) -> torch.Tensor:
    """Upstream `build_gwc_volume_norm` (`build_norm_correlation_volume`: 1 group) as fp16 `[B, groups, depth, H, W]`.

    Channels-last fp16 features with a multiple of 8, at most 48, channels a group; float32 sums. The volume is
    channels-last, several groups as the first channels of a zero-padded multiple of 8 (`first_channels`).
    """
    b, c, h, w = left.shape
    n = c // groups
    ok = right.shape == left.shape and _packs(left, right) and c == n * groups and n % 8 == 0 and 0 < n <= _CORR_GROUP
    _need(ok=ok, msg="Expected paired fp16 features with a multiple of 8, at most 48, channels a group")
    left, right = (x.contiguous(memory_format=torch.channels_last) for x in (left, right))
    k = groups + -groups % 8 if groups > 1 else 1
    size, fmt = (b, k, depth, h, w), torch.channels_last_3d
    out = torch.empty(size, dtype=left.dtype, device=left.device, memory_format=fmt)
    (tx, td), lib = _CORR_TILE, load(left.device)
    grid = (-(-w // tx) * -(-depth // td), h, b)
    lib.launch("norm_corr", grid, (8 * td, 1, 1), left, right, out, b, depth, h, w, groups, n, k)
    return first_channels(out, groups)


def gate(volume: torch.Tensor, logits: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """`sigmoid(logits).unsqueeze(2) * volume` (channelAtt) in place, `logits` fp16 `[B, C, H, W]`, 8 | C.

    `weight`, float32 `[C, 9]`: a depthwise 1 x 3 x 3 convolution of the volume first, into a new one.
    """
    b, c, depth, h, w = volume.shape
    ok = logits.shape == (b, c, h, w) and _packs(volume, logits)
    ok = ok and volume.is_contiguous(memory_format=torch.channels_last_3d)
    ok = ok and (weight is None or (weight.shape == (c, 9) and weight.dtype == torch.float32))
    _need(ok=ok, msg="Expected a channels-last fp16 volume [B, C, D, H, W] with 8 | C and its logits [B, C, H, W]")
    logits = logits.contiguous(memory_format=torch.channels_last)
    out = volume if weight is None else torch.empty_like(volume)
    grid = (-(-w * (c // 8) // 128), h, min(b * depth, 65535))
    weight = None if weight is None else weight.contiguous()
    load(volume.device).launch("gate", grid, (128, 1, 1), logits, volume, out, weight, b, depth, h, w, c)
    return out


def weighted(features: torch.Tensor, indices: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
    """Build the half-precision [B,2C,D,H,W] cost volume from paired features and sorted disparity indices."""
    b, _, depth, h, w = indices.shape
    channels = features.shape[1]
    if (
        min(h, w) < 2  # noqa: PLR2004 - align-corners grid normalization
        or indices.shape[1] != 1
        or features.shape != (2 * b, channels, h, w)
        or attention.shape != indices.shape
        or features.dtype != torch.float16
        or attention.dtype != torch.float32
        or indices.dtype != torch.int64
        or not (features.device == attention.device == indices.device)
    ):
        msg = "Expected paired fp16 BCHW features, int64 B1DHW indices and matching fp32 attention"
        raise ValueError(msg)
    out = torch.empty(
        (b, 2 * channels, depth, h, w),
        device=features.device,
        dtype=features.dtype,
        memory_format=torch.channels_last_3d,
    )
    if out.numel():
        features = features.contiguous(memory_format=torch.channels_last)
        lib = load(features.device)
        # one thread per sample with 16-byte loads and stores (bit-equal), else a warp per pixel
        vec = channels % 8 == 0 and features.data_ptr() % 16 == 0 and out.data_ptr() % 16 == 0
        lib.launch(
            "weighted8" if vec else "weighted",
            ((w + 127) // 128 if vec else (w + 7) // 8, min(h, 65535), min(b * depth, 65535)),
            (128 if vec else 256, 1, 1),
            features,
            indices.contiguous(),
            attention.contiguous(),
            out,
            b,
            depth,
            h,
            w,
            channels,
        )
    return out


def corr_stem(volume: torch.Tensor, weight: torch.Tensor, shift: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """`sigmoid(logits).unsqueeze(2) * leaky_relu(conv3d(volume, weight, shift, padding=1))` in one pass.

    `volume` fp16 `[B, 1, D, H, W]`, `weight` float32 `[8, 1, 3, 3, 3]`, `shift` `[8]`, `logits` fp16 `[B, 8, H, W]`.
    """
    b, one, depth, h, w = volume.shape
    ok = one == 1 and logits.shape == (b, 8, h, w) and _packs(logits) and volume.dtype == torch.float16
    ok = ok and weight.shape == (8, 1, 3, 3, 3) and shift.shape == (8,) and weight.dtype == shift.dtype == torch.float32
    _need(ok=ok, msg="Expected fp16 [B, 1, D, H, W] and [B, 8, H, W] maps and float32 [8, 1, 3, 3, 3] weights")
    logits = logits.contiguous(memory_format=torch.channels_last)
    size, fmt = (b, 8, depth, h, w), torch.channels_last_3d
    out = torch.empty(size, dtype=volume.dtype, device=volume.device, memory_format=fmt)
    taps = weight[:, 0].permute(2, 3, 1, 0).contiguous()
    grid = (-(-w // 128), h, b * -(-depth // _STEM_SLAB))
    args = volume.contiguous(), taps, shift.contiguous(), logits, out
    load(volume.device).launch("corr_stem", grid, (128, 1, 1), *args, b, depth, h, w)
    return out


def _chosen(like: torch.Tensor, shape: tuple[int, int, int], depth: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    _need(ok=0 < k <= depth <= _DEPTH, msg=f"Expected 0 < k <= D <= {_DEPTH} disparities")
    size = (shape[0], 1, k, *shape[1:])
    return torch.empty(size, dtype=torch.int64, device=like.device), torch.empty(
        size, dtype=torch.float32, device=like.device
    )


def softmax_topk(cost: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The `k` largest of `softmax(cost, 2)` for fp16 `cost` `[B, 1, D, H, W]` (D <= 64, any strides).

    Returns the int64 indices, ascending, and their float32 probabilities, both `[B, 1, k, H, W]` (`topk` + `sort` +
    `gather`); equal values are taken by index.
    """
    b, one, depth, h, w = cost.shape
    _need(ok=one == 1 and cost.dtype == torch.float16, msg="Expected fp16 [B, 1, D, H, W] costs")
    ind, val = _chosen(cost, (b, h, w), depth, k)
    sb, _, *strides = cost.stride()
    n = b * h * w
    load(cost.device).launch("softmax_topk", *linear(n), cost, ind, val, n, depth, k, h, w, sb, *strides)
    return ind, val


def attention_topk(  # noqa: PLR0913, PLR0917 - the costs, the features, and what upstream does with them
    cost: torch.Tensor, left: torch.Tensor, right: torch.Tensor, depth: int, k: int, scale: tuple[float, float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """`softmax_topk` of Fast-ACVNet's propagated attention (upstream's `forward` from `hourglass_att` to `att_topk`).

    The fp16 `cost` `[B, 1, D, h, w]` upsampled to `[depth, H, W]`; each pixel then averages it over itself and its
    diagonal neighbours, weighted by the correlation of the fp16 features `left` and `right` `[B, C, H, W]` (8 | C,
    channel slices of channels-last maps) at their mean disparities and by `sigmoid(beta + gamma * variance)`, `scale`
    being `(gamma, beta)`.
    """
    b, c, h, w = left.shape
    pitch = left.stride(3)
    ok = right.shape == left.shape and _packs(left, right) and pitch % 8 == 0 and cost.shape[:2] == (b, 1)
    ok = ok and cost.dtype == torch.float16
    ok = ok and all(x.stride()[1:] == (1, w * pitch, pitch) for x in (left, right))
    ok = ok and (b == 1 or left.stride(0) == right.stride(0) == h * w * pitch)
    _need(ok=ok, msg="Expected fp16 costs [B, 1, D, h, w] and channels-last fp16 features [B, C, H, W] with 8 | C")
    ind, val = _chosen(cost, (b, h, w), depth, k)
    lib, grid = load(cost.device), (-(-w // 128), h, b)
    att = torch.empty((b, h, w, depth), dtype=torch.float32, device=cost.device)
    pred = torch.empty((b, h, w, 2), dtype=torch.float32, device=cost.device)
    sb, _, *strides = cost.stride()
    size = (*cost.shape[2:], depth, h, w)
    lib.launch("attention_up", grid, (128, 1, 1), cost, att, pred, *size, sb, *strides, *scale)
    lib.launch("attention_topk", grid, (128, 1, 1), att, pred, left, right, ind, val, depth, k, h, w, c, pitch)
    return ind, val


def regress_top2(cost: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Upstream `regression_topk(cost, indices, 2)` of float16 `[B, 1, K, H, W]` costs: float32 `[B, 1, H, W]`."""
    b, one, k, h, w = cost.shape
    if one != 1 or cost.dtype != torch.float16 or indices.shape != cost.shape or indices.dtype != torch.int64 or k < 2:  # noqa: PLR2004
        msg = "Expected float16 [B, 1, K >= 2, H, W] costs and matching int64 indices"
        raise ValueError(msg)
    pred = torch.empty((b, 1, h, w), device=cost.device, dtype=torch.float32)
    n = b * h * w
    if n:
        lib = load(cost.device)
        lib.launch(
            "regress_top2",
            ((n + 127) // 128, 1, 1),
            (128, 1, 1),
            cost.contiguous(),
            indices.contiguous(),
            pred,
            n,
            k,
            h * w,
        )
    return pred


def context_up(logits: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
    """Upstream `context_upsample(low, softmax(logits, 1)) * 4`: float32 `[B, 4h, 4w]`.

    `logits` are the float16 `[B, 9, 4h, 4w]` superpixel weights before the softmax, `low` the float32 `[B, 1, h, w]`
    disparities.
    """
    b, nine, hh, ww = logits.shape
    h, w = low.shape[-2:]
    if (
        nine != 9  # noqa: PLR2004 - a 3 x 3 window
        or (hh, ww) != (4 * h, 4 * w)
        or low.shape != (b, 1, h, w)
        or logits.dtype != torch.float16
        or low.dtype != torch.float32
    ):
        msg = "Expected float16 [B, 9, 4h, 4w] logits and float32 [B, 1, h, w] disparities"
        raise ValueError(msg)
    out = torch.empty((b, hh, ww), device=low.device, dtype=torch.float32)
    if out.numel():
        load(low.device).launch(
            "context_up",
            ((ww + 127) // 128, hh, b),
            (128, 1, 1),
            logits.contiguous(memory_format=torch.channels_last),
            low.contiguous(),
            out,
            b,
            h,
            w,
        )
    return out
