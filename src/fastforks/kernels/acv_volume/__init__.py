"""Weighted left and warped right features written directly in the layout of Fast-ACVNet's 3-D convolutions."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "weighted": "ppppiiiii",
    "weighted8": "ppppiiiii",
    "topk_sorted": "pppiiii",
    "regress_top2": "pppiii",
    "context_up": "pppiii",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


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
        # one thread per sample with 16-byte loads and stores (bit-equal), else a warp per pixel; builds older than
        # `weighted8` (its manifest does not list it) run the warp kernel
        vec = (
            "weighted8" in lib.symbols
            and channels % 8 == 0
            and features.data_ptr() % 16 == 0
            and out.data_ptr() % 16 == 0
        )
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


def has_heads(device: torch.device) -> bool:
    """Whether this build has `topk_sorted`, `regress_top2` and `context_up` (builds before them do not list them)."""
    return {"topk_sorted", "regress_top2", "context_up"} <= load(device).symbols


def topk_sorted(prob: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The `k` largest of the float32 `[B, 1, D, H, W]` probabilities over D (D <= 64), indices ascending.

    Returns the int64 indices and their probabilities, both `[B, 1, k, H, W]` (`topk` + `sort` + `gather`); equal
    values are taken by index.
    """
    b, one, depth, h, w = prob.shape
    if one != 1 or prob.dtype != torch.float32 or not 0 < k <= depth <= 64:  # noqa: PLR2004 - the kernel's buffer
        msg = "Expected float32 [B, 1, D <= 64, H, W] probabilities and 0 < k <= D"
        raise ValueError(msg)
    prob = prob.contiguous()
    ind = torch.empty((b, 1, k, h, w), device=prob.device, dtype=torch.int64)
    val = torch.empty((b, 1, k, h, w), device=prob.device, dtype=torch.float32)
    n = b * h * w
    if n:
        load(prob.device).launch(
            "topk_sorted", ((n + 127) // 128, 1, 1), (128, 1, 1), prob, ind, val, n, depth, k, h * w
        )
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
