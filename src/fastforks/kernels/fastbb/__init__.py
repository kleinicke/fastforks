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
    "win_rpe": "pi" * 2 + "ipp" + "ip" + "i" * 12 + "fp" + "iii",
    **{f"dwgate_v{v}": "ppppiiii" for v in (1, 2, 4)},
    "rope_qk_h": "ppiiiif",
}
IN_STATS_SMEM = 256 * 16 * 4  # dynamic shared memory of in_stats_*

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def _aligned(*ts: torch.Tensor | None, to: int) -> bool:
    return all(t is None or t.data_ptr() % to == 0 for t in ts)


def _win_rpe_blocks(ws: tuple[int, int], n: tuple[int, int]) -> tuple[int, int, int, int]:
    """Windows per block, threads, bytes of shared memory and the relative positions for windows of queries and keys."""
    tq, tk = (w * w * c for w, c in zip(ws, n, strict=True))
    a, b = max(1, ws[1] // ws[0]), max(1, ws[0] // ws[1])
    positions = ((2 * ws[0] - b) * a) ** 2
    wpc = max(1, 128 // max(tq, tk))
    return wpc, (wpc * tq + 31) // 32 * 32, (positions * 96 + 2 * wpc * tk * 32) * 2, positions


@functools.cache
def _win_rpe_misfit(device: torch.device, ws: tuple[int, int], n: tuple[int, int]) -> str | None:
    """`win_rpe_attn_reason` for windows of queries and of keys."""
    _, threads, smem, _ = _win_rpe_blocks(ws, n)
    limit = load(device).max_threads("win_rpe")
    smem_limit = shared_memory(device)
    if threads > limit:
        return f"win_rpe_attn: windows of {ws} cells x {n} tokens need {threads} threads, limit {limit}"
    if smem > smem_limit:
        return f"win_rpe_attn: windows of {ws} cells x {n} need {smem} B shared memory, device limit {smem_limit} B"
    return None


def win_rpe_attn_reason(device: torch.device, *, ws: int, n: int) -> str | None:
    """Why `win_rpe_attn` cannot run windows of `ws x ws` cells with `n` tokens each on `device`, or None.

    One thread per token and the head's table plus K / V of the CTA's windows in shared memory: T = ws^2 n must fit the
    kernel's block limit and the shared memory the device's opt-in limit.

    Raises:
        KernelUnavailableError: The library cannot be loaded for `device`.
    """
    return _win_rpe_misfit(device, (ws, ws), (n, n))


def _win_rpe(  # noqa: PLR0913 - the tokens and the window geometry
    q: torch.Tensor,
    kv: torch.Tensor,
    table: torch.Tensor,
    *,
    ws: tuple[int, int],
    windows: tuple[int, int],
    scale: float,
    mask: torch.Tensor | None = None,
    pad: torch.Tensor | None = None,
    shift: int = 0,
) -> torch.Tensor:
    """`q` `[B, H, W, nq, C]` and `kv` `[B, Hk, Wk, nk, 2C]`: rows of a stride; `windows`: how many in (y, x)."""
    b, hq, wq, nq, c = q.shape
    _, hk, wk, nk, _ = kv.shape
    wpc, threads, smem, positions = _win_rpe_blocks(ws, (nq, nk))
    if (
        table.dtype != torch.float16
        or table.shape != (positions, 3 * c)
        or table.stride(1) != 1
        or table.stride(0) % 8
        or not _aligned(q, kv, table, pad, to=16)
    ):
        msg = f"win_rpe_attn: fp16 [{positions}, {3 * c}] table and 16-byte aligned tokens, got {tuple(table.shape)}"
        raise ValueError(msg)
    if reason := _win_rpe_misfit(q.device, ws, (nq, nk)):
        raise ValueError(reason)
    out = q.new_empty(q.shape)
    count = b * windows[0] * windows[1]
    loops = 1
    load(q.device).launch(
        "win_rpe", (-(-count // (wpc * loops)), c // 32, 1), (threads, 1, 1),
        q, q.stride(3), kv, kv.stride(3), c, pad, table, table.stride(0), mask, 1 if mask is None else mask.shape[0],
        ws[0], nq, hq, wq, ws[1], nk, hk, wk, *windows, shift, scale, out, count, wpc, loops,
        smem=smem,
    )  # fmt: skip
    return out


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
    pad: torch.Tensor | None = None,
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
        grid: `(Hc, Wc)` cells of the token grid (multiples of `ws`, any with `pad`).
        shift: Cyclic shift in cells (0: no shift).
        scale: Scale of q.
        pad: fp16 `[3C]`, the qkv of the cells that fill the last windows at the bottom and on the right.

    Returns:
        fp16 `[..., C]` in the token layout of `qkv`.

    Raises:
        ValueError: Shapes, dtypes, alignment or a window geometry (`win_rpe_attn_reason`) the kernel cannot run.
    """
    c3 = qkv.shape[-1]
    hc, wc = grid
    windows = -(-hc // ws), -(-wc // ws)
    t = ws * ws * n
    if (
        qkv.dtype != torch.float16
        or not qkv.is_contiguous()
        or c3 != 96 * heads
        or (pad is None and (hc % ws or wc % ws))
        or (pad is not None and (pad.dtype != torch.float16 or pad.shape != (c3,) or not pad.is_contiguous()))
        or qkv.numel() % (hc * wc * n * c3)
    ):
        msg = f"win_rpe_attn: fp16 contiguous qkv with head_dim 32 on a grid of whole windows, got {tuple(qkv.shape)}"
        raise ValueError(msg)
    if not 0 <= shift < ws * min(windows):  # the kernel wraps the shifted window once
        msg = f"win_rpe_attn: shift {shift} outside [0, {ws * min(windows)})"
        raise ValueError(msg)
    if mask is not None and (
        mask.dtype != torch.float32 or not mask.is_contiguous() or mask.shape[0] < 1 or mask.shape[1:] != (t, t)
    ):
        msg = f"win_rpe_attn: fp32 contiguous [nW >= 1, {t}, {t}] mask"
        raise ValueError(msg)
    c = c3 // 3
    x = qkv.view(-1, hc, wc, n, c3)
    at = {"ws": (ws, ws), "windows": windows, "scale": scale, "mask": mask, "pad": pad, "shift": shift}
    return _win_rpe(x[..., :c], x[..., c:], table, **at).view(*qkv.shape[:-1], c)


def win_rpe_cross(
    q: torch.Tensor, kv: torch.Tensor, table: torch.Tensor, *, ws: tuple[int, int], scale: float
) -> torch.Tensor:
    """`win_rpe_attn` between two maps of the same area: fp16 `[B, H, W, n, C]` like `q`, heads of 32 channels.

    Args:
        q: fp16 `[B, H, W, n, C]` queries.
        kv: fp16 `[B, Hk, Wk, m, 2C]` keys and values, side by side.
        table: fp16 `[side^2, 3C]`, `side = (2 ws[0] - b) a` with `a = max(1, ws[1] / ws[0])` and
            `b = max(1, ws[0] / ws[1])`.
        ws: The cells of a window along a side in `q` and in `kv`, one a multiple of the other. Zero keys and values
            fill the last windows.
        scale: Scale of q.

    Raises:
        ValueError: Shapes, dtypes, alignment or a window geometry the kernel cannot run.
    """
    c = q.shape[-1]
    windows = -(-q.shape[1] // ws[0]), -(-q.shape[2] // ws[0])
    if (
        not q.dtype == kv.dtype == torch.float16
        or not (q.is_contiguous() and kv.is_contiguous())
        or c % 32
        or kv.shape[-1] != 2 * c
        or max(ws) % min(ws)
        or len(q) != len(kv)
        or windows != (-(-kv.shape[1] // ws[1]), -(-kv.shape[2] // ws[1]))
    ):
        msg = f"win_rpe_cross: fp16 [B, H, W, n, C] and [B, Hk, Wk, m, 2C], got {tuple(q.shape)} {tuple(kv.shape)} {ws}"
        raise ValueError(msg)
    return _win_rpe(q, kv, table, ws=ws, windows=windows, scale=scale)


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
