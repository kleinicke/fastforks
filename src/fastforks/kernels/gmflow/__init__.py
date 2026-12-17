"""Reduce global two-channel flow estimates without writing the softmax matrix; local matching without samples."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "expectation2": "pppiii",
    "local_softmax": "pppiiii",
    "local_propagate": "ppppiiii",
    **{f"add_ln_v{v}": "pppppliiilf" for v in (1, 2, 4)},
    "gru_zr": "ppppppplii",
    "gru_q": "pppppplii",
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


def has_gru(device: torch.device) -> bool:
    """Whether this build has the fp16 GRU kernels (`gru_zr`, `gru_q`)."""
    return "gru_zr" in load(device).symbols


def _nhwc(t: torch.Tensor) -> bool:
    return t.dtype == torch.float16 and t.dim() == 4 and t.is_contiguous(memory_format=torch.channels_last)  # noqa: PLR2004 - NCHW


def gru_zr(  # noqa: PLR0913, PLR0917 - the kernel's own arguments
    zc: torch.Tensor, rc: torch.Tensor, bz: torch.Tensor, br: torch.Tensor, h: torch.Tensor, hx: torch.Tensor
) -> torch.Tensor:
    """The fp16 SepConvGRU's gates from its unbiased gate convs `zc`, `rc`: `z` returned, `r h` into `hx[:, :C]`.

    fp16 channels-last maps (`hx` the `[h | x]` buffer), fp16 biases; upstream's fp16 roundings. Needs a build with
    the kernel (`has_gru`).
    """
    c = h.shape[1]
    if not (
        h.is_cuda
        and all(_nhwc(t) for t in (zc, rc, h, hx))
        and zc.shape == rc.shape == h.shape
        and hx.shape[0] == h.shape[0]
        and hx.shape[2:] == h.shape[2:]
        and c % 8 == 0
        and hx.shape[1] % 8 == 0
        and all(b.dtype == torch.float16 and b.shape == (c,) and b.is_contiguous() for b in (bz, br))
        and all(t.data_ptr() % 16 == 0 for t in (zc, rc, h, hx, bz, br))
    ):
        msg = "Expected fp16 channels-last GRU maps (C % 8 == 0, 16-byte aligned) and fp16 biases"
        raise ValueError(msg)
    z = torch.empty_like(h)
    vectors = h.numel() // 8
    load(h.device).launch("gru_zr", *linear(vectors), zc, rc, bz, br, h, z, hx, vectors, c, hx.shape[1])
    return z


def gru_q(
    qc: torch.Tensor, bq: torch.Tensor, z: torch.Tensor, h: torch.Tensor, hx: torch.Tensor | None
) -> torch.Tensor:
    """`(1 - z) h + z tanh(qc + bq)` in fp16 roundings (after `gru_zr`, same layouts), into `hx[:, :C]` if given."""
    if not (_nhwc(qc) and qc.shape == h.shape and qc.data_ptr() % 16 == 0 and bq.dtype == torch.float16):
        msg = "Expected the fp16 channels-last candidate conv of the GRU"
        raise ValueError(msg)
    out = torch.empty_like(h)
    vectors = h.numel() // 8
    ld = hx.shape[1] if hx is not None else 0
    load(h.device).launch(
        "gru_q", *linear(vectors), qc, bq, z, h, out, hx if hx is not None else 0, vectors, h.shape[1], ld
    )
    return out
