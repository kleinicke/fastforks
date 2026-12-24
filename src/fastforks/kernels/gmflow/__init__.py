"""Reduce global two-channel flow estimates without writing the softmax matrix; local matching without samples."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "expectation2": "pppiii",
    "local_softmax": "pppiiii",
    "local_propagate": "ppppiiii",
    **{f"add_ln_v{v}": "pppppliiilf" for v in (1, 2, 4)},
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


LOCAL_WARPS = 8  # pixels per block (kLocalWarps)
LOCAL_MAX_RADIUS = 7  # kLocalMaxWindow = (2 * 7 + 1)^2
LOCAL_MAX_CHANNELS = 512


def local_softmax(feature0: torch.Tensor, feature1: torch.Tensor, radius: int) -> torch.Tensor | None:
    """`local_correlation_softmax(feature0, feature1, radius)[0]` (zeros padding) for float32 `[B, C, H, W]` features.

    None where the kernel does not apply (no CUDA, a build without `local_softmax`, other dtype or channel count).
    """
    b, c, h, w = feature0.shape
    if not (
        feature0.is_cuda
        and feature0.dtype == feature1.dtype == torch.float32
        and feature1.shape == feature0.shape
        and c % 128 == 0
        and c <= LOCAL_MAX_CHANNELS
        and 0 < radius <= LOCAL_MAX_RADIUS
    ):
        return None
    library = load(feature0.device)
    if "local_softmax" not in library.symbols:
        return None
    f0, f1 = (t.permute(0, 2, 3, 1).contiguous() for t in (feature0, feature1))
    flow = f0.new_empty((b, 2, h, w))
    grid = ((h * w + LOCAL_WARPS - 1) // LOCAL_WARPS, b, 1)
    library.launch("local_softmax", grid, (32 * LOCAL_WARPS, 1, 1), f0, f1, flow, h, w, c, radius)
    return flow


def local_propagate(query: torch.Tensor, key: torch.Tensor, flow: torch.Tensor, radius: int) -> torch.Tensor | None:
    """Upstream `SelfAttnPropagation`'s local-window attention: the flow `[B, 2, H, W]` averaged over each window.

    `query`, `key`: the projected float32 features `[B, H, W, C]` (contiguous), `flow` float32 `[B, 2, H, W]`. None
    where the kernel does not apply (other dtypes or channel counts, a build without it).
    """
    b, h, w, c = query.shape
    if not (
        query.is_cuda
        and query.dtype == key.dtype == flow.dtype == torch.float32
        and key.shape == query.shape
        and flow.shape == (b, 2, h, w)
        and query.is_contiguous()
        and key.is_contiguous()
        and c % 128 == 0
        and c <= LOCAL_MAX_CHANNELS
        and 0 < radius <= LOCAL_MAX_RADIUS
    ):
        return None
    library = load(query.device)
    if "local_propagate" not in library.symbols:
        return None
    out = flow.new_empty((b, 2, h, w))
    grid = ((h * w + LOCAL_WARPS - 1) // LOCAL_WARPS, b, 1)
    library.launch(
        "local_propagate", grid, (32 * LOCAL_WARPS, 1, 1), query, key, flow.contiguous(), out, h, w, c, radius
    )
    return out


ADD_LN_MAX_C = 8 * 32 * 4  # 8 channels a vector, 32 threads a row, up to 4 vectors a thread (add_ln_v4)


def add_layer_norm(
    source: torch.Tensor, update: torch.Tensor, norm: torch.nn.LayerNorm, out: torch.Tensor
) -> torch.Tensor | None:
    """`torch.add(source, norm(update.float()), out=out)` in one pass; None where the kernel does not apply.

    `update` a contiguous fp16 `[B, P, C]`; `source` / `out` float32 `[B, P, C]` views whose rows are contiguous (a
    token slice of a contiguous `[B, N, C]`); `norm` affine over the C channels.
    """
    bsz, per, ch = update.shape
    if not (
        update.is_cuda
        and update.dtype == torch.float16
        and update.is_contiguous()
        and source.dtype == out.dtype == torch.float32
        and source.shape == out.shape == update.shape
        and source.stride() == out.stride()
        and source.stride()[1:] == (ch, 1)
        and ch % 8 == 0
        and ch <= ADD_LN_MAX_C
        and norm.weight is not None
        and norm.bias is not None
        and norm.weight.dtype == norm.bias.dtype == torch.float32
        and all(t.data_ptr() % 16 == 0 for t in (update, source, out))
        and source.stride(0) % 4 == 0
    ):
        return None
    library = load(update.device)
    if "add_ln_v1" not in library.symbols:
        return None
    g = 1  # threads per row (up to a warp), 8 channels per vector
    while g < 32 and g * 8 < ch:  # noqa: PLR2004 - warp size
        g *= 2
    v = next(v for v in (1, 2, 4) if g * 8 * v >= ch)
    rows = bsz * per
    library.launch(
        f"add_ln_v{v}",
        ((rows * g + 255) // 256, 1, 1),
        (256, 1, 1),
        update, norm.weight, norm.bias, source, out, rows, ch, g, per, source.stride(0), norm.eps,
    )  # fmt: skip
    return out
