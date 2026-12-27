"""Local matching and propagation without samples, and the residual layer norms of GMFlow's transformer."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library

SIGNATURES = {
    "local_softmax": "pppiiii",
    "local_propagate": "ppppiiii",
    **{f"add_ln_v{v}": "ppppppplliiif" for v in (1, 2, 4)},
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
    f0, f1 = (t.permute(0, 2, 3, 1).contiguous() for t in (feature0, feature1))
    flow = f0.new_empty((b, 2, h, w))
    grid = ((h * w + LOCAL_WARPS - 1) // LOCAL_WARPS, b, 1)
    load(feature0.device).launch("local_softmax", grid, (32 * LOCAL_WARPS, 1, 1), f0, f1, flow, h, w, c, radius)
    return flow


def local_propagate(query: torch.Tensor, key: torch.Tensor, flow: torch.Tensor, radius: int) -> torch.Tensor | None:
    """Upstream `SelfAttnPropagation`'s local-window attention: the flow `[B, 2, H, W]` averaged over each window.

    `query`, `key`: the projected float32 features `[B, H, W, C]` (contiguous), `flow` float32 `[B, 2, H, W]`. None
    where the kernel does not apply (other dtypes or channel counts).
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
    out = flow.new_empty((b, 2, h, w))
    grid = ((h * w + LOCAL_WARPS - 1) // LOCAL_WARPS, b, 1)
    load(query.device).launch(
        "local_propagate", grid, (32 * LOCAL_WARPS, 1, 1), query, key, flow.contiguous(), out, h, w, c, radius
    )
    return out


ADD_LN_MAX_C = 8 * 32 * 4  # 8 channels a vector, 32 threads a row, up to 4 vectors a thread (add_ln_v4)


def add_layer_norm(  # noqa: PLR0913 - the maps and where the rows go
    source: torch.Tensor,
    update: torch.Tensor,
    norm: torch.nn.LayerNorm,
    out: torch.Tensor,
    low: torch.Tensor,
    *,
    first: int = 0,
    order: torch.Tensor | None = None,
) -> None:
    """`source + norm(update.float())` in one pass, written to `out` and, in fp16, to `low`.

    `source`, `out` (float32) and `low` (fp16): contiguous `[B, N, C]`; `norm` affine over the C channels. `update`: a
    contiguous fp16 `[..., C]`, the rows from row `first` of the B * N on. `order`: int32 `[N]`, the token to write each
    token to.

    Raises:
        ValueError: Tensors the kernel does not take.
    """
    ch, rows = update.shape[-1], update.numel() // update.shape[-1]
    maps = (source, torch.float32), (out, torch.float32), (low, torch.float16)
    if not (
        update.dtype == torch.float16
        and all(t.dtype == dtype and t.shape == source.shape and t.is_contiguous() for t, dtype in maps)
        and update.is_contiguous()
        and source.shape[-1] == ch
        and 0 <= first <= first + rows <= source.numel() // ch
        and ch % 8 == 0
        and ch <= ADD_LN_MAX_C
        and norm.weight is not None
        and norm.bias is not None
        and norm.weight.dtype == norm.bias.dtype == torch.float32
        and all(t.data_ptr() % 16 == 0 for t in (update, source, out, low))
        and (
            order is None or (order.dtype == torch.int32 and order.shape == source.shape[1:2] and order.is_contiguous())
        )
    ):
        shapes = [(tuple(t.shape), t.dtype) for t in (source, update, out, low)]
        msg = f"add_layer_norm: float32 [B, N, C] maps, an fp16 update and an int32 [N] order, got {shapes}"
        raise ValueError(msg)
    g = 1  # threads per row (up to a warp), 8 channels per vector
    while g < 32 and g * 8 < ch:  # noqa: PLR2004 - warp size
        g *= 2
    v = next(v for v in (1, 2, 4) if g * 8 * v >= ch)
    load(update.device).launch(
        f"add_ln_v{v}",
        ((rows * g + 255) // 256, 1, 1),
        (256, 1, 1),
        update, norm.weight, norm.bias, source, out, low, order, first, rows, source.shape[1], ch, g, norm.eps,
    )  # fmt: skip
