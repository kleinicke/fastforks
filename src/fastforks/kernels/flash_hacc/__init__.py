"""Flash attention forward (head dims of 8 n <= 256) with fp16-accumulate tensor-core products.

P V accumulates in fp16, a tile of 64 or 32 keys at a time (safe for |v| < 8000), and in fp32 with a `bias`. The scores
Q K^T accumulate in fp32; `fp16_scores=True` takes the faster fp16-accumulate kernel (d <= 64), only for callers whose
raw scores |q.k| stay far below the fp16 range (SD2.1 UNets reach 3e5: inf/NaN in fp16). `Flash64` takes it for a whole
model and falls back to fp32 scores after an overflow.

During a `kernels` call `scaled_dot_product_attention` stands in for PyTorch's (`_core.torch_ops`), whose kernels
accumulate both products in fp32, at half the rate on GeForce cards: 1200 windows of 256 tokens, 6 heads of 128 with a
bias take 16.6 ms there and 5.9 ms here on an RTX 5060 Ti.
"""

from __future__ import annotations

import logging
import math
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.kernels import checked, checking, cubin_library, defer_check, half_rate_fp32_acc
from fastforks.kernels._gemm import newer_tensor_cores, torch_attention

if TYPE_CHECKING:
    from collections.abc import Callable

# the compiled head dims; others run on the next one, zero columns after
DIMS = (8, 32, 40, 48, 56, 64, 72, 80, 96, 128, 192, 256)
_DIM = [next(n for n in DIMS if n >= 8 * i) for i in range(DIMS[-1] // 8 + 1)]  # by d / 8
_ARGS = "pppp" + "l" * 12 + "iifi"  # q k v o, their (batch, head, row) strides, rows, keys, scale, columns / 8
SIGNATURES = {
    **{f"flash{d}s": _ARGS for d in DIMS},
    "flash64": _ARGS,  # fp16 scores
    "flash64w": _ARGS,  # `_WIDE` query rows per block
    "flash64ws": _ARGS,
    **{f"flash{d}b": _ARGS + "plll" for d in DIMS},
    **{f"flash64{s}_rp": _ARGS + "pp" + "l" * 6 + "i" for s in ("", "s")},
    "flash64s_table": _ARGS + "pli",
    "varlen64s": "ppppppp" + "l" * 8 + "f",
}
HEAD_DIM = 64
RP_DIMS = (64, 80) if torch.version.hip else (64,)  # the head dims of `attention_rp`
# AMD GPUs (flash_hacc.hip.cu): a block is one wave with 1, 2 or 4 tiles of 16 queries; no fp16 scores, no wide blocks
_AMD_DIMS = {16: (4, 2, 1), 32: (4, 2, 1), **dict.fromkeys((48, 64, 80, 96, 128), (2, 1)), 192: (1,), 256: (1,)}
# Blocks of 4 or 8 waves that load their keys and values once, for all of them: (head dim, tiles a wave, waves)
_AMD_GROUPS = ((32, 2, 4), (48, 2, 4), (64, 2, 4), (64, 2, 8), (80, 1, 4), (96, 1, 4), (128, 1, 4))
_AMD_GROUP = {d: (m, g) for d, m, g in _AMD_GROUPS if g == 4}  # noqa: PLR2004
_AMD_RP = {64: ("2", "2x4", "2x8"), 80: ("1", "1x4", "1x8")}  # tiles a wave, waves a block of `attention_rp`
_AMD_RP_LONG = 3072  # queries from which 8 waves are faster than 4 there (80 wide, 4096 tokens: 1.69 ms, 2.18)
_AMD_LONG = 8192  # queries from which 8 waves are faster than 4
_AMD_DIM = [next(n for n in _AMD_DIMS if n >= 8 * i) for i in range(DIMS[-1] // 8 + 1)]  # by d / 8
_AMD_SIGNATURES = {
    **{f"flash{d}s_{m}": _ARGS for d, tiles in _AMD_DIMS.items() for m in tiles},
    **{f"flash{d}b_{m}": _ARGS + "plll" for d, tiles in _AMD_DIMS.items() for m in tiles},
    **{f"flash{d}s_{m}x{g}": _ARGS for d, m, g in _AMD_GROUPS},
    **{f"flash{d}s_rp_{form}": SIGNATURES["flash64s_rp"] for d, forms in _AMD_RP.items() for form in forms},
    **{name: SIGNATURES[name] for name in ("flash64s_table", "varlen64s")},
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), _AMD_SIGNATURES if torch.version.hip else SIGNATURES)
_ROWS, _WIDE = 64, 128  # query rows per block
_AMD_ROWS = 32  # of the kernels with one form
_AMD_WAVES = 2  # per SIMD, or a wave gets fewer rows
# Where they beat PyTorch's, in queries per SIMD: first blocks that share their keys, by compiled head dim, from 120
# self-attentions (3 to 24 heads, 64 to 1025 tokens) on an RX 7900 XTX with its 192 SIMDs. Head dim 64: 16 heads of
# 257 tokens take 1.18 times PyTorch's time, of 577 0.70 times; the choice takes 0.1 % more than the better one. 72 to
# 88: 0.46 to 0.98 times at every length. 32 and 48: 0.9 to 1.2 times, either is fine. Then waves that read by
# themselves: head dim 64, and up to 128 in many windows.
_AMD_WORTH_GROUP = {32: 45, 48: 45, 64: 40, 80: 4, 96: 10, 128: 24}
_AMD_WORTH, _AMD_WORTH_WINDOWS, _AMD_WINDOW, _AMD_KEYS_96 = 32, 200, 256, 2048
_LOG2E = math.log2(math.e)  # the kernels' exp2 score scale
_MAX_GRID = 65535  # CUDA's limit of batch and heads


def _fits(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
    """fp16 `[B, H, N, d]` with d = 8 n <= 256, contiguous 16-byte aligned heads."""
    b, h, _, d = q.shape
    q0, q1, q2, q3 = q.stride()
    k0, k1, k2, k3 = k.stride()
    v0, v1, v2, v3 = v.stride()
    return (
        q.dtype is k.dtype is v.dtype is torch.float16
        and d % 8 == 0
        and 0 < d <= DIMS[-1]
        and k.shape == v.shape == (b, h, k.shape[2], d)
        and q3 == k3 == v3 == 1
        and not (q0 | q1 | q2 | k0 | k1 | k2 | v0 | v1 | v2) % 8
        and not (q.data_ptr() | k.data_ptr() | v.data_ptr()) % 16
        and max(b, h) <= _MAX_GRID
    )


def _launch(  # noqa: PLR0913 - the kernel options
    name: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *extra: torch.Tensor | int,
    scale: float,
    rows: int = _ROWS,
    threads: int | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the kernel `flash{name}`; `out`, or a new `[B, H, Nq, d]` view of `[B, Nq, H, d]`."""
    b, h, nq, d = q.shape
    out = q.new_empty((b, nq, h, d)).transpose(1, 2) if out is None else out
    if out.numel():
        strides = *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], *out.stride()[:3]
        grid = (-(-nq // rows), h, b)
        args = nq, k.shape[2], scale * _LOG2E, d // 8, *extra
        threads = threads or (32 if torch.version.hip else 128)
        load(q.device).launch(f"flash{name}", grid, (threads, 1, 1), q, k, v, out, *strides, *args)
    return out


@cache
def _gpu(device: torch.device) -> tuple[int, bool]:
    p = torch.cuda.get_device_properties(device)
    return p.multi_processor_count, bool(p.is_integrated)


def _simds(device: torch.device) -> int:
    """The SIMDs of an AMD GPU: HIP counts pairs of compute units, of two SIMDs each (RX 7900 XTX: 48)."""
    return 4 * _gpu(device)[0]


def _is_wide(device: torch.device, heads: int, nq: int, *, fp16_scores: bool) -> bool:
    """Whether `nq` queries of `heads` heads of 64 (of all images) run faster in blocks of `_WIDE` rows than of `_ROWS`.

    An SM runs its blocks side by side, so their number per SM counts. Measured on an RTX 5060 Ti, an L4 and an A100, 50
    shapes each: up to 37 % faster, and within 1 % of the better one on average. Where fp32 scores run at half the
    rate, a single wide block with them is slower, and so are 3 wide blocks than 5 (784 queries, 12 heads: 17 %).
    """
    half = half_rate_fp32_acc(device)
    sms = _gpu(device)[0]
    narrow, wide = (-(-heads * -(-nq // rows) // sms) for rows in (_ROWS, _WIDE))
    return narrow > (1.7 if half else 1.6) * wide and (wide > 1 or fp16_scores or not half)


def _amd_group(d: int, nq: int) -> tuple[int, int] | None:
    """Tiles a wave and waves a block of the kernel that shares keys and values, if `nq` queries fill a block."""
    dim = _AMD_DIM[d // 8]
    tiles, waves = _AMD_GROUP.get(dim, (0, 0))
    if not tiles or nq < 16 * tiles * waves:
        return None
    return tiles, 8 if dim == HEAD_DIM and nq >= _AMD_LONG else waves


def _amd(q: torch.Tensor, kind: str) -> tuple[str, int, int]:
    """The kernel of an AMD GPU for these queries, `kind` "s" or "b", its query rows and its threads per block.

    Blocks that share their keys if there is such a kernel. Waves that read by themselves (10280 tokens, heads
    interleaved: 38 ms, shared 7) get the most tiles that still give each SIMD a few waves: the tiles share the
    transposed values.
    """
    b, h, nq, d = q.shape
    dim, simds = _AMD_DIM[d // 8], _simds(q.device)
    if kind == "s" and (group := _amd_group(d, nq)):
        m, waves = group
        return f"{dim}s_{m}x{waves}", 16 * m * waves, 32 * waves
    tiles = _AMD_DIMS[dim]
    m = next((m for m in tiles if b * h * -(-nq // (16 * m)) >= _AMD_WAVES * simds), tiles[-1])
    return f"{dim}{kind}_{m}", 16 * m, 32


def _attention(  # noqa: PLR0913 - the kernel options
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    scale: float | None = None,
    fp16_scores: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`attention` of tensors that fit, written into `out` if given."""
    b, h, nq, d = q.shape
    keys, dim = k.shape[2], _DIM[d // 8]
    scale = d**-0.5 if scale is None else scale
    amd = _amd(q, "s" if bias is None else "b") if torch.version.hip else None
    if bias is not None:
        strides = (0 if n == 1 else s for n, s in zip(bias.shape[:3], bias.stride()[:3], strict=True))
        name, rows, threads = amd or (f"{dim}b", _ROWS, None)
        return _launch(name, q, k, v, bias, *strides, scale=scale, rows=rows, threads=threads, out=out)
    if amd:
        return _launch(amd[0], q, k, v, scale=scale, rows=amd[1], threads=amd[2], out=out)
    integrated = _gpu(q.device)[1]
    wide = d == HEAD_DIM and _is_wide(q.device, b * h, nq, fp16_scores=fp16_scores)
    # PyTorch's is faster with newer tensor cores (cuDNN's kernel, 0.5-0.9 times ours on an H100 over 31 shapes; it
    # wastes less than 64 keys) and on integrated GPUs from 128 keys on (Orin, SAM 2's 196 keys: 0.34 vs 0.44 ms)
    if keys >= _ROWS and (newer_tensor_cores(q.get_device()) or (integrated and keys >= 2 * _ROWS and not wide)):
        y = torch_attention(q, k, v, scale=scale)
        return y.transpose(1, 2).contiguous().transpose(1, 2) if out is None else out.copy_(y)
    scores = "" if fp16_scores else "s"
    if wide:
        return _launch(f"64w{scores}", q, k, v, scale=scale, rows=_WIDE, out=out)
    return _launch(f"{HEAD_DIM if fp16_scores else dim}{scores}", q, k, v, scale=scale, out=out)


def attention(  # noqa: PLR0913 - the kernel options
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    scale: float | None = None,
    fp16_scores: bool = False,
) -> torch.Tensor:
    """`softmax(q k^T * scale + bias) v` for fp16 `[B, H, N, d]` tensors (any batch/head/token strides, d contiguous).

    `d`: a multiple of 8 up to 256 (64 with `fp16_scores`). `scale`: default `d ** -0.5`. `bias`: fp16
    `[B or 1, H or 1, Nq or 1, Nk]`, its rows readable up to a multiple of 8 keys (`_rows` pads them).
    Returns a new `[B, H, Nq, d]` tensor laid out `[B, Nq, H, d]` in memory (a transposed view), as the caller's
    `[B, Nq, H * d]` output projection wants.
    """
    if not _fits(q, k, v) or k.shape[2] == 0 or (fp16_scores and (bias is not None or q.shape[-1] > HEAD_DIM)):
        msg = f"Expected fp16 [B, H, N, d] tensors, d = 8 n <= {DIMS[-1]}, contiguous 16-byte aligned head dims"
        raise ValueError(msg)
    return _attention(q, k, v, bias=bias, scale=scale, fp16_scores=fp16_scores)


def attention_into(out: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> None:
    """`out[:] = attention(q, k, v, scale=scale)` for a view `out` of any layout with contiguous aligned heads, any B.

    A block that attends over one axis and then another keeps its tokens in one layout: only the views differ.
    """
    fits = out.dtype is q.dtype and out.shape == q.shape and out.stride(3) == 1 and not out.data_ptr() % 16
    if not fits or any(s % 8 for s in out.stride()[:3]) or not k.shape[2] or not _fits(q[:1], k[:1], v[:1]):
        msg = f"Expected fp16 [B, H, N, d] views, d = 8 n <= {DIMS[-1]}, contiguous 16-byte aligned head dims"
        raise ValueError(msg)
    if len(q) <= _MAX_GRID:
        _attention(q, k, v, scale=scale, out=out)
        return
    for o, *qkv in zip(*(t.split(_MAX_GRID) for t in (out, q, k, v)), strict=True):
        _attention(*qkv, scale=scale, out=o)


FLASH_PROBE = 64  # launches per `Flash64` whose output is checked for overflow
_log = logging.getLogger(__name__)


class Flash64:
    """The attention of one model with 64-wide heads: `[B, N, heads, 64]` in and out, with fp16 scores while they fit.

    Fp16 scores are 10 % faster, but past 65504 they are inf and the softmax gives NaN (DINOv3 ViT-S / B: |q k^T| up to
    36 times that). The first `probe` eager launches sum their output into an fp32 slot on the device
    (`kernels.defer_check`, no sync); after a non-finite sum the model call (`kernels.checked`: one sync per call) runs
    again with fp32 scores, which are kept for every later call unless they are not finite either (NaN inputs). A rerun
    gives the other launchers their launches back, so their probes still cover a whole call. Called outside a model
    call, a launch is checked alone. After the probe launches, and while a CUDA graph is captured, nothing is checked.
    The outliers that overflow come from the weights (fixed channels), so the first images of a model show them.
    """

    def __init__(self, *, fp16_scores: bool = True, probe: int = FLASH_PROBE) -> None:
        """`fp16_scores`: whether the model's accuracy allows them; `probe`: checked launches."""
        self.fp16_scores, self.probe, self.window = fp16_scores, probe if fp16_scores else 0, probe

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        """softmax(q k^T * scale) v of fp16 CUDA `[B, N, heads, 64]` views (unit last stride) -> `[B, N, heads, 64]`."""
        fp16 = half_rate_fp32_acc(q.device)  # elsewhere fp32 scores are as fast (6 % faster on an L4)
        if self.probe <= 0 or not fp16 or torch.cuda.is_current_stream_capturing():
            return self._run(q, k, v, scale, fp16_scores=fp16 and self.fp16_scores)
        if not checking():  # outside a model call: this launch alone
            return checked(self, q, k, v, scale)
        self.probe -= 1
        o = self._run(q, k, v, scale, fp16_scores=self.fp16_scores)
        defer_check(o, self._widen, self._refund)
        # The check is queued first on the same stream, so it sees the original output. Keep a provisional overflow
        # from breaking data-dependent operations before checked() can retry the whole model call. Fp32 scores must
        # preserve non-finite inputs: there is no further fallback.
        if self.fp16_scores:
            o.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        return o

    def _refund(self) -> None:
        self.probe += 1

    def _widen(self) -> Callable[[], None] | None:
        """`kernels.defer_check`'s fallback: fp32 scores with a new probe window; its undo, or None with fp32 scores."""
        if not self.fp16_scores:
            return None
        undo = partial(self._set, self.probe, fp16_scores=True)
        _log.info("flash64: non-finite output with fp16 scores (overflow), running with fp32 scores")
        self._set(self.window, fp16_scores=False)
        return undo

    def _set(self, probe: int, *, fp16_scores: bool) -> None:
        self.fp16_scores, self.probe = fp16_scores, probe

    @staticmethod
    def _run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, *, fp16_scores: bool) -> torch.Tensor:
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        return attention(q, k, v, scale=scale, fp16_scores=fp16_scores).transpose(1, 2)


def _rows(mask: torch.Tensor, keys: int) -> torch.Tensor:
    """An SDPA mask (bool or float, 4-D) as `attention`'s `bias`: one copy of what broadcasts, whole vectors of keys."""
    mask = mask[tuple(slice(1) if s == 0 else slice(None) for s in mask.stride()[:3])]
    if mask.dtype is torch.bool:
        mask = mask.half().log_()  # 0 where it attends, else -inf
    mask = mask.half()
    s = mask.stride()
    if mask.shape[3] == keys and s[3] == 1 and not ((s[0] | s[1] | s[2]) % 2 or mask.data_ptr() % 4):
        # The kernel ignores what it reads after the last key: the rest of a longer row or the next row, but nothing
        # after the end of the memory.
        last = sum((n - 1) * step for n, step in zip(mask.shape[:3], s[:3], strict=True)) + keys + -keys % 8
        if mask.untyped_storage().nbytes() >= (mask.storage_offset() + last) * mask.itemsize:
            return mask
    return F.pad(mask.expand(-1, -1, -1, keys).contiguous(), (0, -keys % 8))


def _worth(q: torch.Tensor, keys: int, *, masked: bool, every: bool) -> bool:
    """Whether a kernel takes this head dim and is faster than PyTorch's, its host time included unless `every`."""
    b, h, nq, d = q.shape
    blocks = b * h * -(-nq // _ROWS)
    if d % 8 or d > DIMS[-1] or blocks * keys == 0:
        return False
    if torch.version.hip and not masked:
        rows, dim = b * h * nq // _simds(q.device), _AMD_DIM[d // 8]
        if _amd_group(d, nq):
            if rows >= _AMD_WORTH_GROUP[dim] and (dim != 96 or keys <= _AMD_KEYS_96):  # noqa: PLR2004
                return True
        elif dim == HEAD_DIM:
            return rows >= _AMD_WORTH
        return rows >= _AMD_WORTH_WINDOWS and keys <= _AMD_WINDOW and d <= 2 * HEAD_DIM
    if not masked:
        sms, integrated = _gpu(q.device)
        # PyTorch's flash kernel splits long keys over idle SMs: faster if over a quarter are (1536 keys on 36 SMs,
        # 24 blocks: 22.2 vs 26.4 us, 32 blocks: 29.5 vs 26.5 us)
        if (4 * blocks < 3 * sms and keys > 8 * _ROWS) or (integrated and keys >= 2 * _ROWS):
            return False
    # PyTorch's takes 15 us less host time, 30 with a mask
    return every or blocks * (keys + 512) * d >= (1 << 22 if masked else 1 << 24)


def _attend(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, scale: float | None
) -> torch.Tensor | None:
    """The attention of `[B, H, N, d]` tensors, or None if the kernels do not take it."""
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") is torch.float16:
        q, k, v = q.half(), k.half(), v.half()
    if q.dtype is not torch.float16:
        return None
    if not _fits(q, k, v):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        if not _fits(q, k, v):
            return None
    if mask is not None:
        mask = mask[(None,) * (4 - mask.ndim)]
        if any(m not in {1, n} for m, n in zip(mask.shape, (*q.shape[:3], k.shape[2]), strict=True)):
            return None  # the mask has more images or heads
        mask = _rows(mask, k.shape[2])
    return _attention(q, k, v, bias=mask, scale=scale)


def _few(q: torch.Tensor, k: torch.Tensor, *, every: bool) -> bool:
    """Whether float32 attention of a few queries or keys is faster as matrix products (SAM's mask decoders).

    PyTorch's kernel runs a block of 64 queries over all the keys on one SM: 8 x 8 queries and 4096 keys take it 330 us
    and the products 20.
    """
    few, many = sorted((q.shape[2], k.shape[2]))
    if q.dtype is not torch.float32 or torch.is_autocast_enabled("cuda") or not 0 < few <= _ROWS or many < 8 * _ROWS:
        return False
    return every or few == q.shape[2]  # few keys gain less than the launches cost


def scaled_dot_product_attention(  # noqa: PLR0913, PLR0917 - PyTorch's signature
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,  # noqa: FBT001, FBT002
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
    every: bool = False,
) -> torch.Tensor:
    """`torch.nn.functional.scaled_dot_product_attention`."""
    if query.is_cuda and torch.is_inference_mode_enabled() and not (dropout_p or is_causal or enable_gqa):
        q, k, v, mask = query, key, value, attn_mask
        if one := query.ndim == 3:  # noqa: PLR2004 - one head; the mask per image
            q, k, v = q[:, None], k[:, None], v[:, None]
            mask = mask[:, None] if mask is not None and mask.ndim == 3 else mask  # noqa: PLR2004
        fits = q.ndim == k.ndim == v.ndim == 4  # noqa: PLR2004
        if fits and _worth(q, k.shape[2], masked=mask is not None, every=every):
            out = _attend(q, k, v, mask, scale)
            if out is not None:
                return out[:, 0] if one else out
        if fits and mask is None and _few(q, k, every=every):
            scores = (q * (q.shape[-1] ** -0.5 if scale is None else scale)) @ k.transpose(-2, -1)
            out = scores.softmax(-1) @ v
            return out[:, 0] if one else out
    return torch_attention(query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)


def attention_rp(  # noqa: PLR0913, PLR0917
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    kw: int,
    *,
    fp16_scores: bool = False,
) -> torch.Tensor:
    """`softmax(q k^T / sqrt(d) + rel_h[:, :, :, key // kw] + rel_w[:, :, :, key % kw]) v`, d one of `RP_DIMS`.

    `rel_h` / `rel_w` are fp16 `[B, H, Nq, table width]` (the decomposed relative-position terms, unscaled),
    key `j` sits at row `j // kw`, column `j % kw` of the key grid; `kw` and the width of `rel_w` are even.
    Returns the layout of `attention`.
    """
    rows, d = q.shape[:3], q.shape[-1]
    if (
        not _fits(q, k, v)
        or d not in RP_DIMS
        or kw % 2
        or rel_w.shape[-1] % 2
        or rel_h.shape[:3] != rows
        or rel_w.shape[:3] != rows
        or any(t.dtype != torch.float16 or t.stride(-1) != 1 or t.data_ptr() % 4 for t in (rel_h, rel_w))
        or any(s % 2 for s in rel_w.stride()[:3])
    ):
        msg = f"Expected fp16 [B, H, N, d in {RP_DIMS}] q/k/v and fp16 [B, H, Nq, width] tables with even key width"
        raise ValueError(msg)
    extra = (rel_h, rel_w, *rel_h.stride()[:3], *rel_w.stride()[:3], kw)
    if torch.version.hip:
        m = _AMD_GROUP[d][0]
        waves = 8 if rows[2] >= _AMD_RP_LONG else 4 if rows[2] >= 64 * m else 1
        name = f"{d}s_rp_{m}" + (f"x{waves}" if waves > 1 else "")
        return _launch(name, q, k, v, *extra, scale=d**-0.5, rows=16 * m * waves, threads=32 * waves)
    return _launch(f"64{'' if fp16_scores else 's'}_rp", q, k, v, *extra, scale=d**-0.5)


def attention_table(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, table: torch.Tensor, grid_w: int
) -> torch.Tensor:
    """`softmax(q k^T / 8 + bias) v` for a class token and a `grid_h x grid_w` grid of tokens (BEiT), d = 64.

    `table` is the fp16 `[H, (2 grid_h - 1) * (2 grid_w - 1) + 3]` relative position bias per head: the grid offsets
    query - key (rows, then columns, from the most negative), then class -> any, any -> class and class -> class. The
    kernel looks each entry up, so the `[H, N, N]` bias is never formed. Scores accumulate in fp32. Returns the layout
    of `attention`.
    """
    h, n = q.shape[1:3]
    grid_h = (n - 1) // grid_w
    if (
        not _fits(q, k, v)
        or q.shape[-1] != HEAD_DIM
        or n != grid_h * grid_w + 1
        or k.shape != q.shape
        or table.shape != (h, (2 * grid_h - 1) * (2 * grid_w - 1) + 3)
        or table.dtype != torch.float16
        or table.stride(-1) != 1
        or table.device != q.device
    ):
        msg = "Expected fp16 [B, H, 1 + grid_h * grid_w, 64] q/k/v and an fp16 [H, entries] bias table of that grid"
        raise ValueError(msg)
    rows = _AMD_ROWS if torch.version.hip else _ROWS
    return _launch("64s_table", q, k, v, table, table.stride(0), grid_w, scale=HEAD_DIM**-0.5, rows=rows)


def varlen(  # noqa: PLR0913, PLR0917 - the packed layout
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu: torch.Tensor,
    kstart: torch.Tensor,
    klen: torch.Tensor,
    max_len: int,
) -> torch.Tensor:
    """`softmax(q k^T / 8) v` per packed segment of token-major fp16 `[T, H, 64]` tensors.

    Segment `s` has its queries at rows `cu[s] ... cu[s + 1] - 1` of `q` and its keys / values at rows
    `kstart[s] ... kstart[s] + klen[s] - 1` of `k` / `v` (int32 device tensors; `max_len` >= every segment's query
    count). Any row and head strides (head dim contiguous, 16-byte aligned rows). Returns a new contiguous `[T, H, 64]`
    tensor; rows outside the segments and segments without keys are not written.
    """
    t, h, d = q.shape
    s = kstart.shape[0]
    qs, ks, vs = q.stride(), k.stride(), v.stride()
    # called per layer by packed matchers: plain comparisons, no generators (half the host time)
    if (
        d != HEAD_DIM
        or k.shape[1:] != (h, d)
        or v.shape[1:] != (h, d)
        or not q.dtype == k.dtype == v.dtype == torch.float16
        or (qs[2], ks[2], vs[2]) != (1, 1, 1)
        or (q.data_ptr() | k.data_ptr() | v.data_ptr()) % 16
        or (qs[0] | qs[1] | ks[0] | ks[1] | vs[0] | vs[1]) % 8
        or cu.shape != (s + 1,)
        or klen.shape != (s,)
        or not cu.dtype == kstart.dtype == klen.dtype == torch.int32
        or not (cu.is_contiguous() and kstart.is_contiguous() and klen.is_contiguous())
    ):
        msg = "flash_hacc.varlen: fp16 [T, H, 64] q, k, v (unit head-dim stride, 16-byte rows), int32 [S + 1] cu, [S]"
        raise ValueError(msg + " kstart, klen")
    out = q.new_empty((t, h, d))
    if s and max_len:
        strides = (qs[1], qs[0], ks[1], ks[0], vs[1], vs[0], d, h * d)  # head, row strides; out is contiguous
        rows, threads = (_AMD_ROWS, 32) if torch.version.hip else (_ROWS, 128)
        load(q.device).launch(
            "varlen64s",
            (-(-max_len // rows), h, s),
            (threads, 1, 1),
            q,
            k,
            v,
            out,
            cu,
            kstart,
            klen,
            *strides,
            _LOG2E / math.sqrt(HEAD_DIM),
        )
    return out


TORCH_OPS = {"scaled_dot_product_attention": scaled_dot_product_attention}  # `_core.torch_ops`: during a `kernels` call
