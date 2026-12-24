"""fastbb kernels: NHWC instance norm, window attention, Restormer kernels, DINOv3 RoPE.

`fastbb_kernels.cu`, from the `fastbb` backbone package and our NMRF fork. Used by the fp16 instance-norm statistics /
apply passes, the NMRF / BridgeDepth window attention with relative-position embeddings (`win_rpe_attn`), DLNR's
Restormer extractor (`dwgate_v*`) and Track-On's in-place DINOv3 RoPE on the packed qkv (`rope_qk_h`).
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, shared_memory

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in fastbb_kernels.cu)
SIGNATURES = {
    "in_stats_h": "ppiii",
    "in_stats_b": "ppiii",
    "in_stats_final": "ppiiiiifpp",
    "in_apply_h": "pppppp" + "iii" + "f" + "i",
    "in_apply_b": "pppppp" + "iii" + "f" + "i",
    "win_rpe_attn": "pii" + "pi" + "p" + "i" * 8 + "f" + "p" + "iiii",
    **{f"dwgate_v{v}": "ppppiiii" for v in (1, 2, 4)},
    "rope_qk_h": "ppiiiif",
}
IN_STATS_SMEM = 256 * 16 * 4  # dynamic shared memory of in_stats_*

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def _aligned(*ts: torch.Tensor | None, to: int) -> bool:
    return all(t is None or t.data_ptr() % to == 0 for t in ts)


@functools.cache
def win_rpe_attn_reason(device: torch.device, *, ws: int, n: int) -> str | None:
    """Why `win_rpe_attn` cannot run windows of `ws x ws` cells with `n` tokens each on `device`, or None.

    One thread per token and the head's table plus K / V of the CTA's windows in shared memory: T = ws^2 n must fit the
    kernel's block limit and the shared memory the device's opt-in limit.

    Raises:
        KernelUnavailableError: The library cannot be loaded for `device`.
    """
    t = ws * ws * n
    wpc = max(1, 128 // t)
    threads = (wpc * t + 31) // 32 * 32
    smem = ((2 * ws - 1) ** 2 * 96 + 2 * wpc * t * 32) * 2
    limit = load(device).max_threads("win_rpe_attn")
    smem_limit = shared_memory(device)
    if threads > limit:
        return f"win_rpe_attn: {t} tokens per window ({ws} x {ws} cells x {n}) need {threads} threads, limit {limit}"
    if smem > smem_limit:
        return f"win_rpe_attn: window {ws} x {ws} x {n} needs {smem} B shared memory, device limit {smem_limit} B"
    return None


def win_rpe_attn(  # noqa: PLR0913 - the window geometry
    qkv: torch.Tensor,
    table: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    heads: int,
    ws: int,
    n: int,
    grid: tuple[int, int],
    shift: int,
    scale: float,
) -> torch.Tensor:
    """Window attention with relative-position embeddings on q / k / v, straight on the packed qkv projection.

    Args:
        qkv: fp16 `[B, Hc, Wc, n, 3C]` token grid (or `[windows, T, 3C]` with `grid=(ws, ws)`), contiguous; the
            windows are taken after a cyclic shift by `-shift` (Swin), the output is written back unshifted.
        table: fp16 `[(2 ws - 1)^2, 3C]` relative-position table (per head: Eq | Ek | Ev, 32 channels each).
        mask: fp32 `[nW, T, T]` additive mask (window w uses `mask[w % nW]`), or None. Every row needs a finite
            entry: a fully masked row gives NaN, as softmax does (the NMRF / BridgeDepth masks keep the diagonal).
        heads: Heads (`C / heads` must be 32).
        ws: Window size in cells.
        n: Tokens per cell.
        grid: `(Hc, Wc)` cells of the token grid (multiples of `ws`).
        shift: Cyclic shift in cells (0: no shift).
        scale: Scale of q.

    Returns:
        fp16 `[..., C]` in the token layout of `qkv`.

    Raises:
        ValueError: Shapes, dtypes, alignment or a window geometry (`win_rpe_attn_reason`) the kernel cannot run.
    """
    c3 = qkv.shape[-1]
    hc, wc = grid
    t = ws * ws * n
    if (
        qkv.dtype != torch.float16
        or not qkv.is_contiguous()
        or c3 != 96 * heads
        or hc % ws
        or wc % ws
        or qkv.numel() % (hc * wc * n * c3)
    ):
        msg = f"win_rpe_attn: fp16 contiguous qkv with head_dim 32 on a grid of whole windows, got {tuple(qkv.shape)}"
        raise ValueError(msg)
    r = (2 * ws - 1) ** 2
    if (
        table.dtype != torch.float16
        or table.shape != (r, c3)
        or table.stride(1) != 1
        or table.stride(0) % 2
        or not _aligned(qkv, table, to=4)  # read as half2
    ):
        msg = f"win_rpe_attn: fp16 [{r}, {c3}] table with even row stride, 4-byte aligned qkv / table"
        raise ValueError(msg)
    if not 0 <= shift < min(hc, wc):  # the kernel wraps the shifted window once
        msg = f"win_rpe_attn: shift {shift} outside [0, {min(hc, wc)})"
        raise ValueError(msg)
    if mask is not None and (
        mask.dtype != torch.float32 or not mask.is_contiguous() or mask.shape[0] < 1 or mask.shape[1:] != (t, t)
    ):
        msg = f"win_rpe_attn: fp32 contiguous [nW >= 1, {t}, {t}] mask"
        raise ValueError(msg)
    if reason := win_rpe_attn_reason(qkv.device, ws=ws, n=n):
        raise ValueError(reason)
    c = c3 // 3
    out = qkv.new_empty((*qkv.shape[:-1], c))
    nwin = qkv.numel() // (c3 * t)
    wpc = max(1, 128 // t)
    smem = (r * 96 + 2 * wpc * t * 32) * 2
    k = load(qkv.device)
    k.launch(
        "win_rpe_attn",
        ((nwin + wpc - 1) // wpc, heads, 1),
        ((wpc * t + 31) // 32 * 32, 1, 1),
        qkv, c3, c, table, table.stride(0), mask, 1 if mask is None else mask.shape[0], heads, t, ws, n,
        hc, wc, shift, scale, out, c, nwin, wpc, 1,
        smem=smem,
    )  # fmt: skip
    return out


def _vec(t: torch.Tensor, numel: int, dtype: torch.dtype) -> bool:
    return t.dtype == dtype and t.numel() == numel and t.is_contiguous() and t.device.type == "cuda"


def dwgate(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None) -> torch.Tensor:
    """Restormer GDFN core `gelu(dw3x3(x)[:h]) * dw3x3(x)[h:]`.

    On NHWC fp16 `x [N, H, W, 2h]` (contiguous), fp32 weight `[9, 2h]` and bias `[2h]`; returns `[N, H, W, h]`.
    """
    n, hh, ww, c2 = x.shape
    h = c2 // 2
    v = 4 if h % 4 == 0 else 2 if h % 2 == 0 else 1
    if (
        x.dtype != torch.float16
        or not x.is_contiguous()
        or c2 % 2
        or not _aligned(x, to=2 * v)  # read as v halves
        or w.shape != (9, c2)
        or not _vec(w, 9 * c2, torch.float32)
        or (b is not None and not _vec(b, c2, torch.float32))
    ):
        msg = (
            f"dwgate: contiguous fp16 [N, H, W, 2h] ({2 * v}-byte aligned), fp32 [9, 2h] weight and [2h] bias,"
            f" got {tuple(x.shape)} {tuple(w.shape)}"
        )
        raise ValueError(msg)
    y = x.new_empty((n, hh, ww, h))
    total = n * hh * ((ww + 3) // 4) * (h // v)
    load(x.device).launch(f"dwgate_v{v}", ((total + 127) // 128, 1, 1), (128, 1, 1), x, w, b, y, n, hh, ww, h)
    return y
