"""Window attention on raster tokens (`fastforks.kernels.dat_interaction.window_attention`), for the kernels runners.

The kernel reads the QKV projection of the un-windowed tokens. It rolls, partitions, adds the position bias, masks the
shifted zones (-100, SwinIR's `calculate_mask`) and rolls back inside the attention. The SDPA path copies the tokens
into windows and back. At shifted blocks of large inputs it also attends the border windows a second time
(`_border_attention`).

- `position_table` reads a gathered `[nH, N, N]` bias back into its table by relative offset.
- `supported` holds the kernel's limits.
- `attach(block)` keeps the table of a Swin block (SwinIR, HAT, DRCT's first per group) where the kernel covers it;
  `attached(block)` says whether it did.
- `residual_attention(block, normalized, x, size)` returns the new tokens `x + proj(attention(qkv(normalized)))`.
- Swin V2 cosine attention (Swin2SR, after its `_fold`): q and k are normalised in place after the QKV projection
  (`qk_cosine`, q times the per-head logit scale), the kernel then runs at scale 1.
- `attach_overlap` / `overlap_attention`: HAT's overlapping cross-attention (OCAB) by the same kernel, without its zero
  padding, unfolded key / value copies and window reverse.
- 180 input channels (rows of 360 bytes): the QKV weight is kept zero-padded to 16-byte rows (K 192, N to a multiple
  of 8; the module's weight a view of it); a 192-wide `normalized` (`aligned_norm`) then runs on the
  fused GEMM without a padded copy.

HAT-S 512 x 512: 517 -> 485 ms, 826 / 1066 -> 757 / 926 MB allocated / reserved.
"""

from __future__ import annotations

from typing import cast

import torch
from torch import nn

from fastforks._core.errors import WeightsError
from fastforks._optimize.conv_ops import linear
from fastforks.kernels import dat_interaction, qk_cosine, torch_ln

_ATTR = "_token_table"
_COSINE = "_token_cosine"  # Swin V2: the fp16 per-head logit scales
_PADDED_QKV = "_token_qkv"  # (weight [N, K], bias [N]) zero-padded to 16-byte rows; `attn.qkv`'s are views of them. And
# the padded N with the K of `attn.qkv`: one tensor for all calls, since `linear` keeps the pairs it makes of it on it
# Large images: QKV, attention and projection in bands of window rows of at most `_BAND_BYTES` of QKV once the whole
# image's would exceed `_ONE_PASS_BYTES` (HAT 1024 x 1024: 1.2 GB of QKV)
_ONE_PASS_BYTES = 512 << 20
_BAND_BYTES = 32 << 20  # QKV per band, in L2 (32 MB here): 128 MB is 4-6 % slower, one window row reserves +29 % (q7)


def supported(d: int, window: tuple[int, int]) -> bool:
    """Whether the kernel covers head size `d`, windows `(hs, ws)`: even `d` <= 32, 64 to 256 tokens, `ws % 8 == 0`."""
    n = window[0] * window[1]
    return d % 2 == 0 and 0 < d <= 32 and n % 64 == 0 and n <= 256 and window[1] % 8 == 0  # noqa: PLR2004 - kernel limits


def position_table(bias: torch.Tensor, window: tuple[int, int], keys: tuple[int, int] | None = None) -> torch.Tensor:
    """The float32 `[heads, (hs + kh - 1) (ws + kw - 1)]` position bias by relative offset of a `[heads, N, Nk]` bias.

    `keys` `(kh, kw)`: the key window where it differs from the query window `(hs, ws)` (HAT's OCAB).
    """
    (hs, ws), (kh, kw) = window, keys or window
    t, s = torch.arange(hs * ws, device=bias.device), torch.arange(kh * kw, device=bias.device)
    row, col = t[:, None] // ws - s[None] // kw + kh - 1, t[:, None] % ws - s[None] % kw + kw - 1
    rel = row * (ws + kw - 1) + col
    table = bias.new_zeros((bias.shape[0], (hs + kh - 1) * (ws + kw - 1)), dtype=torch.float32)
    table[:, rel.flatten()] = bias.flatten(1).float()
    if not torch.equal(table[:, rel], bias.float()):  # the bias depends on the offset only (upstream's index)
        msg = "Window position bias is not a function of the relative offset"
        raise WeightsError(msg)
    return table


def attach(block: nn.Module) -> bool:
    """Keep the position table of `block` for `residual_attention`; False (nothing attached) where the kernel misses it.

    The block needs fp16 CUDA `attn.qkv` / `attn.proj` and the gathered `attn.bias` (`relative_bias`); cosine attention
    (Swin V2) only folded, with its per-head logit scales as `attn.cosine` (Swin2SR).
    """
    attn = getattr(block, "attn", None)
    qkv, proj = getattr(attn, "qkv", None), getattr(attn, "proj", None)
    bias = getattr(attn, "bias", None)
    window, shift = getattr(block, "window_size", None), getattr(block, "shift_size", None)
    cosine = getattr(attn, "cosine", None)
    if not (
        isinstance(qkv, nn.Linear)
        and isinstance(proj, nn.Linear)
        and qkv.bias is not None  # the banded large-image GEMMs add them
        and proj.bias is not None
        and isinstance(bias, torch.Tensor)
        and isinstance(window, int)
        and isinstance(shift, int)
        and getattr(attn, "logit_scale", None) is None
        and qkv.weight.is_cuda
        and qkv.weight.dtype == torch.float16
    ):
        return False
    heads, c = bias.shape[0], proj.in_features
    if not (
        qkv.out_features == 3 * c
        and c % heads == 0
        and supported(c // heads, (window, window))
        and 0 <= shift < window
        and bias.shape == (heads, window**2, window**2)
        and (cosine is None or (isinstance(cosine, torch.Tensor) and cosine.numel() == heads))
        and (cosine is None or c // heads in qk_cosine.HEAD_DIMS)
    ):
        return False
    dat_interaction.load(qkv.weight.device)
    setattr(block, _ATTR, position_table(bias, (window, window)))
    if cosine is None:
        _pad_qkv(block, qkv)
    else:
        qk_cosine.load(qkv.weight.device)
        setattr(block, _COSINE, cosine.to(torch.float16).flatten().contiguous())
    return True


def aligned(channels: int) -> int:
    """The channel count of 16-byte fp16 rows that a GEMM or convolution over `channels` channels reads fastest."""
    return channels if channels % 8 == 0 else -(-channels // 16) * 16


def aligned_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`norm(x)` with zero channels up to `aligned` ones (the rows `_pad_qkv` made the QKV weight for)."""
    c = x.shape[-1]
    if aligned(c) == c or not isinstance(norm, nn.LayerNorm):
        return norm(x)
    return torch_ln.padded_layer_norm(x, (norm.weight, norm.bias, norm.eps), aligned(c))


def _pad_qkv(block: nn.Module, qkv: nn.Linear) -> None:
    """Keep the QKV weight and bias zero-padded to 16-byte GEMM rows; the module's become views of them."""
    k, n = qkv.in_features, qkv.out_features
    if k == aligned(k):
        return
    weight = qkv.weight.new_zeros((-(-n // 8) * 8, aligned(k)))
    weight[:n, :k] = qkv.weight
    bias = qkv.bias.new_zeros(weight.shape[0])
    bias[:n] = qkv.bias
    qkv.weight.data, qkv.bias.data = weight[:n, :k], bias[:n]
    setattr(block, _PADDED_QKV, (weight, bias, weight[:, :k]))


def _project_qkv(
    block: nn.Module, qkv: nn.Linear, normalized: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """`qkv(normalized)` as `[tokens, N]` rows; `normalized` may be wider with zero extra channels after `_pad_qkv`.

    `out`: rows of the padded N.

    2-D tokens: a strided `normalized` (HAT's padded norm, a view) keeps the bias in the GEMM (3-D: a separate add).
    """
    padded: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = getattr(block, _PADDED_QKV, None)
    if padded is None:
        return linear(normalized[..., : qkv.in_features].flatten(0, -2), qkv.weight, qkv.bias, out=out)
    wide, bias, narrow = padded  # rows of 16 bytes (K 192 with a padded norm): an aligned kernel
    weight = narrow if normalized.shape[-1] == qkv.in_features else wide
    return linear(normalized.flatten(0, -2), weight, bias, out=out)[:, : qkv.out_features]


def attached(block: nn.Module) -> bool:
    """Whether `attach` / `attach_overlap` kept a table for `block`."""
    return hasattr(block, _ATTR)


def attach_overlap(block: nn.Module) -> bool:
    """`attach` for an overlapping cross-attention block (HAT's OCAB) and `overlap_attention`; False where it misses.

    The block holds fp16 CUDA `qkv` / `proj`, the gathered `bias` `[heads, window², overlap²]`, `window_size` and
    `overlap_win_size`.
    """
    qkv, proj, bias = getattr(block, "qkv", None), getattr(block, "proj", None), getattr(block, "bias", None)
    window, overlap = getattr(block, "window_size", None), getattr(block, "overlap_win_size", None)
    if not (
        isinstance(qkv, nn.Linear)
        and isinstance(proj, nn.Linear)
        and qkv.bias is not None
        and isinstance(bias, torch.Tensor)
        and isinstance(window, int)
        and isinstance(overlap, int)
        and qkv.weight.is_cuda
        and qkv.weight.dtype == torch.float16
    ):
        return False
    heads, c = bias.shape[0], proj.in_features
    if not (
        qkv.out_features == 3 * c
        and c % heads == 0
        and dat_interaction.overlap_supported(c // heads, window, overlap, qkv.weight.device)
        and bias.shape == (heads, window**2, overlap**2)
    ):
        return False
    dat_interaction.load(qkv.weight.device)
    setattr(block, _ATTR, position_table(bias, (window, window), (overlap, overlap)))
    _pad_qkv(block, qkv)
    return True


def overlap_attention(
    block: nn.Module, normalized: torch.Tensor, size: tuple[int, int], *, first: int = 0, rows: int | None = None
) -> torch.Tensor:
    """`proj(overlapping window attention(qkv(normalized)))` `[B, rows W, C]` of an `attach_overlap` block.

    `normalized` `[B, H W, C]` (or wider with zero extra channels, as `residual_attention`) holds the `size` `(H, W)`
    rows of an image or of a stripe with its neighbor rows; the result covers its rows `first .. first + rows - 1` (by
    default all).
    """
    qkv, proj = cast("nn.Linear", block.qkv), cast("nn.Linear", block.proj)
    (h, w), b, c = size, normalized.shape[0], proj.in_features
    rows = h if rows is None else rows
    packed = _project_qkv(block, qkv, normalized).view(b, h, w, 3, c).permute(3, 0, 1, 2, 4)
    out = normalized.new_empty((b, rows, w, c))
    window, overlap = getattr(block, "window_size"), getattr(block, "overlap_win_size")  # noqa: B009 - ints
    scale = getattr(block, "scale")  # noqa: B009 - a float, not a submodule
    dat_interaction.overlap_attention(packed, getattr(block, _ATTR), out, window, overlap, scale, first=first)
    return linear(out.view(b, rows * w, c), proj.weight, proj.bias)


def residual_attention(  # noqa: PLR0913 - the block, its tokens, an optional output buffer and post norm
    block: nn.Module,
    normalized: torch.Tensor,
    x: torch.Tensor,
    size: tuple[int, int],
    *,
    into: torch.Tensor | None = None,
    add_into: torch.Tensor | None = None,
    post_norm: nn.Module | None = None,
    residual: bool = True,
) -> torch.Tensor:
    """New fp16 tokens `x + proj(window_attention(qkv(normalized)))` `[B, H W, C]`; `size` `(H, W)` in whole windows.

    `normalized` may be wider than the QKV input with zero extra channels (`aligned_norm`).

    `into`: a contiguous buffer of `x`'s shape that the caller gives up: `normalized` itself, or with `add_into`
    (`[B, C]` channel scales) a residual term added as `+ add_into * into` (HAT's convolution and its channel gate).
    Large images (`bands`) then run in bands of window rows and write the result there, with no full-size QKV, output
    or gated term. `x` is never written: the residual group adds it again.
    `post_norm`: `x + post_norm(proj(...))` (Swin V2's res-post-norm). `residual=False` (one pass only, no `into`):
    without `x`, for a caller that adds it with its MLP (`fused_mlp.residual_mlp_(add=)`).
    """
    table: torch.Tensor = getattr(block, _ATTR)
    attn = block.get_submodule("attn")
    qkv, proj = cast("nn.Linear", attn.qkv), cast("nn.Linear", attn.proj)
    (h, w), b, c = size, x.shape[0], proj.in_features
    window, shift = getattr(block, "window_size"), getattr(block, "shift_size")  # noqa: B009 - ints, not submodules
    row_bytes = b * window * w * qkv.out_features * x.element_size()  # one window row of QKV
    if not residual and into is not None:
        msg = "`residual=False` returns the attention half of one pass: no `into`"
        raise ValueError(msg)
    banded = into is not None and into.is_contiguous() and bands(block, x, size)
    if banded:
        assert into is not None  # noqa: S101 - narrowed by `banded`
        rows = max(1, _BAND_BYTES // row_bytes)
        return _banded(block, normalized, x, size, rows, into, add_into, post_norm)
    flat = _project_qkv(block, qkv, normalized)
    scale = _cosine_(block, attn, flat)
    packed = flat.view(b, h, w, 3, c).permute(3, 0, 1, 2, 4)
    out = normalized.new_empty((b, h, w, c))
    dat_interaction.window_attention(packed, table, out, (window, window), (shift, shift), scale)
    # `packed` held through the projection: its output carved from the freed QKV block left HAT 512 x 512 at
    # 1498 MB reserved instead of 1390
    result = linear(out.view(b, h * w, c), proj.weight, proj.bias)
    result = result if post_norm is None else post_norm(result)
    if not residual:
        return result
    result = result.add_(x)
    return result if into is None or add_into is None else result.addcmul_(into, add_into.unsqueeze(1))


def _cosine_(block: nn.Module, attn: nn.Module, qkv: torch.Tensor) -> float:
    """The kernel's scale; Swin V2 cosine attention first normalises q (times its logit scale) and k in place."""
    cosine: torch.Tensor | None = getattr(block, _COSINE, None)
    if cosine is None:
        return getattr(attn, "scale")  # noqa: B009 - a float, not a submodule
    heads = cosine.numel()
    qk_cosine.normalize(qkv, cosine, heads, qkv.shape[-1] // (3 * heads))
    return 1.0


def bands(block: nn.Module, x: torch.Tensor, size: tuple[int, int]) -> bool:
    """Whether `residual_attention` with `into` runs in bands: a QKV over 512 MB, without autograd (`linear(out=)`)."""
    qkv = cast("nn.Linear", block.get_submodule("attn").qkv)
    qkv_bytes = x.shape[0] * size[0] * size[1] * qkv.out_features * x.element_size()
    return qkv_bytes > _ONE_PASS_BYTES and not torch.is_grad_enabled()


def _banded(  # noqa: PLR0913, PLR0917 - `residual_attention`'s arguments and the band height
    block: nn.Module,
    normalized: torch.Tensor,
    x: torch.Tensor,
    size: tuple[int, int],
    rows: int,
    into: torch.Tensor,
    add_into: torch.Tensor | None,
    post_norm: nn.Module | None,
) -> torch.Tensor:
    """`residual_attention` in bands of `rows` window rows: QKV, the window kernel and the projection per band.

    The same GEMMs per token as one pass (on fewer rows) and the same kernel; the last band of a shifted grid wraps to
    the image's first `shift` rows, so its QKV and projection run on two row ranges. A band's QKV is computed before its
    rows of `into` are written (`into` may be `normalized`); the projection lands in the band's spent QKV block, and
    the sums run in one pass's order: `(proj + x) + add_into * into`.
    """
    table: torch.Tensor = getattr(block, _ATTR)
    attn = block.get_submodule("attn")
    qkv, proj = cast("nn.Linear", attn.qkv), cast("nn.Linear", attn.proj)
    (h, w), b, c = size, x.shape[0], proj.in_features
    window, shift = getattr(block, "window_size"), getattr(block, "shift_size")  # noqa: B009 - ints, not submodules
    tokens, image, target = normalized.unflatten(1, (h, w)), x.view(b, h, w, -1), into.view(b, h, w, -1)
    width = len(getattr(block, _PADDED_QKV)[0]) if hasattr(block, _PADDED_QKV) else qkv.out_features
    q_size = b * min(rows, h // window) * window * w * width
    work = normalized.new_empty(q_size + q_size // width * c)  # every band's QKV and attention output
    for r0 in range(0, h // window, rows):
        height = min(rows, h // window - r0) * window
        y0 = (r0 * window + shift) % h
        spans = [(y0, min(h, y0 + height))] + ([(0, y0 + height - h)] if y0 + height > h else [])
        packed = work[: b * height * w * width].view(b, height, w, width)
        for i in range(b):
            k = 0
            for start, end in spans:
                _project_qkv(block, qkv, tokens[i, start:end], packed[i, k : k + end - start].flatten(0, 1))
                k += end - start
        scale = _cosine_(block, attn, packed)
        out = work[q_size : q_size + b * height * w * c].view(b, height, w, c)
        qkv_view = packed[..., : 3 * c].view(b, height, w, 3, c).permute(3, 0, 1, 2, 4)
        dat_interaction.window_attention(
            qkv_view,
            table,
            out,
            (window, window),
            (shift, shift),
            scale,
            band=(h, r0),
        )
        for i in range(b):
            k = 0
            for start, end in spans:
                spent = work[: (end - start) * w * proj.out_features].view(-1, proj.out_features)  # the spent QKV
                linear(out[i, k : k + end - start].flatten(0, 1), proj.weight, proj.bias, out=spent)
                spent = spent if post_norm is None else post_norm(spent)
                residual, dst = image[i, start:end].flatten(0, 1), target[i, start:end].flatten(0, 1)
                if add_into is None:
                    torch.add(spent, residual, out=dst)
                else:
                    torch.addcmul(spent.add_(residual), dst, add_into[i], out=dst)
                k += end - start
    return into
