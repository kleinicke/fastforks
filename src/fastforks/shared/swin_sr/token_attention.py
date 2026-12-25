"""Window attention on raster tokens (`fastforks.kernels.dat_interaction.window_attention`), for the kernels runners.

The kernel reads the QKV projection of the un-windowed tokens. It rolls, partitions, adds the position bias, masks the
shifted zones (-100, SwinIR's `calculate_mask`) and rolls back inside the attention. The SDPA path copies the tokens
into windows and back. At shifted blocks of large inputs it also attends the border windows a second time
(`_border_attention`).

- `position_table` reads a gathered `[nH, N, N]` bias back into its table by relative offset.
- `supported` holds the kernel's limits.
- `attach(block)` keeps the table of a Swin block (SwinIR, HAT, DRCT's first per group) where the kernel covers it;
  `attached(block)` says whether it did.
- `attention(block, x, size)` returns the attention half `proj(attention(qkv(norm1(x))))` for the block's MLP to add.
- Swin V2 cosine attention (Swin2SR, after its `_fold`): the kernel normalises q and k (q times the per-head logit
  scale) as it loads them.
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
from fastforks.kernels import dat_interaction, torch_ln

_ATTR = "_token_table"
_COSINE = "_token_cosine"  # Swin V2: the fp16 per-head logit scales
_PADDED_QKV = "_token_qkv"  # (weight [N, K], bias [N]) zero-padded to 16-byte rows; `attn.qkv`'s are views of them. And
# the padded N with the K of `attn.qkv`: one tensor for all calls, since `linear` keeps the pairs it makes of it on it
# A QKV over `_ONE_PASS_BYTES` goes through attention and projection in bands of about `_BAND_BYTES`, so that it stays
# in the L2 cache; a single window row per band leaves the GPU waiting for launches.
_ONE_PASS_BYTES = 128 << 20
_BAND_BYTES = 24 << 20
_BAND_ROWS = 2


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
    """Keep the position table of `block` for `attention`; False (nothing attached) where the kernel misses it.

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
        and (cosine is None or c // heads in dat_interaction.COSINE_HEADS)
    ):
        return False
    dat_interaction.load(qkv.weight.device)
    setattr(block, _ATTR, position_table(bias, (window, window)))
    if cosine is None:
        _pad_qkv(block, qkv)
    else:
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

    `normalized` `[B, H W, C]` (or wider with zero extra channels, as `attention`) holds the `size` `(H, W)`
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


def attention(
    block: nn.Module,
    x: torch.Tensor,
    size: tuple[int, int],
    *,
    normalized: torch.Tensor | None = None,
    post: bool = False,
) -> torch.Tensor:
    """New fp16 tokens `proj(window_attention(qkv(norm1(x))))` `[B, H W, C]`; `size` `(H, W)` in whole windows.

    The caller adds them to `x` with its MLP (`fused_mlp.residual_mlp_(add=)`). `post`: `norm1(proj(window_attention(
    qkv(x))))` (Swin V2's res-post-norm).

    A QKV over `_ONE_PASS_BYTES` runs in bands of window rows (`_banded`); not with `normalized`, the caller's
    `aligned_norm(norm1, x)`.
    """
    norm, window = block.get_submodule("norm1"), getattr(block, "window_size")  # noqa: B009 - an int, not a submodule
    qkv, proj = _projections(block)
    (h, w), b, c = size, x.shape[0], proj.in_features
    if normalized is None:
        row_bytes = window * w * _qkv_width(block, qkv) * x.element_size()  # one window row of QKV
        if b * (h // window) * row_bytes > _ONE_PASS_BYTES and not torch.is_grad_enabled():  # no autograd in `out=`
            rows = min(h // window, max(_BAND_ROWS, _BAND_BYTES // row_bytes))
            return _banded(block, x, size, rows, pre=None if post else norm, post=norm if post else None)
        normalized = x if post else aligned_norm(norm, x)
    packed = _project_qkv(block, qkv, normalized)
    out = x.new_empty((b, h, w, c))
    _attend(block, packed.view(b, h, w, -1), out)
    # `packed` held through the projection: its output carved from the freed QKV block left HAT 512 x 512 at
    # 1498 MB reserved instead of 1390
    result = linear(out.view(b, h * w, c), proj.weight, proj.bias)
    return norm(result) if post else result


def _projections(block: nn.Module) -> tuple[nn.Linear, nn.Linear]:
    return cast("nn.Linear", block.get_submodule("attn.qkv")), cast("nn.Linear", block.get_submodule("attn.proj"))


def _qkv_width(block: nn.Module, qkv: nn.Linear) -> int:
    """The channels of the rows that `_project_qkv` writes."""
    return len(getattr(block, _PADDED_QKV)[0]) if hasattr(block, _PADDED_QKV) else qkv.out_features


def _attend(block: nn.Module, packed: torch.Tensor, out: torch.Tensor, band: tuple[int, int] | None = None) -> None:
    """The window kernel from QKV rows `[B, H, W, >= 3 C]` into `out` `[B, H, W, C]`; `band` as the kernel's."""
    window, shift = getattr(block, "window_size"), getattr(block, "shift_size")  # noqa: B009 - ints, not submodules
    cosine: torch.Tensor | None = getattr(block, _COSINE, None)
    scale = getattr(block.get_submodule("attn"), "scale") if cosine is None else 1.0  # noqa: B009 - a float
    c = out.shape[-1]
    qkv = packed[..., : 3 * c].unflatten(-1, (3, c)).permute(3, 0, 1, 2, 4)
    dat_interaction.window_attention(
        qkv, getattr(block, _ATTR), out, (window, window), (shift, shift), scale, band=band, cosine=cosine
    )


def _banded(  # noqa: PLR0913 - the block, its tokens, the band height and the norms
    block: nn.Module,
    x: torch.Tensor,
    size: tuple[int, int],
    rows: int,
    *,
    pre: nn.Module | None,
    post: nn.Module | None,
) -> torch.Tensor:
    """`attention` in equal bands of at most `rows` window rows, image by image: the same kernels on fewer rows.

    The last band of a shifted grid goes on at the image's first `shift` rows. It is still one product: `linear` keeps
    other copies of the weight for few rows.
    """
    qkv, proj = _projections(block)
    (h, w), c, width = size, proj.in_features, _qkv_width(block, qkv)
    window, shift = getattr(block, "window_size"), getattr(block, "shift_size")  # noqa: B009 - ints, not submodules
    result = x.new_empty((len(x), h * w, proj.out_features))
    q_size = rows * window * w * width
    work = x.new_empty(q_size + rows * window * w * c)  # every band's QKV and attention output
    count = h // window
    bands = -(-count // rows)
    for image, to in zip(x, result, strict=True):
        for i in range(bands):
            first, last = i * count // bands, (i + 1) * count // bands
            height = (last - first) * window
            start = (first * window + shift) * w
            end = start + height * w
            wrapped = max(0, end - h * w)
            y = torch.cat((image[start:], image[:wrapped])) if wrapped else image[start:end]
            packed, out = work[: height * w * width].view(-1, width), work[q_size:][: height * w * c].view(-1, c)
            _project_qkv(block, qkv, y if pre is None else aligned_norm(pre, y), packed)
            _attend(block, packed.view(1, height, w, width), out.view(1, height, w, c), (h, first))
            if post is None and not wrapped:
                linear(out, proj.weight, proj.bias, out=to[start:end])
                continue
            y = linear(out, proj.weight, proj.bias)
            y = y if post is None else post(y)
            to[start:end] = y[: len(y) - wrapped]
            to[:wrapped] = y[len(y) - wrapped :]
    return result
