"""Stereo building blocks (`stereo_ops.cu`): cost volume, line convs, soft-argmax, superpixel upsampling, image norm."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core.kernels import cubin_library, linear
from fastforks.kernels.cudnn_hacc import first_channels

if TYPE_CHECKING:
    from fastforks._core.kernels import CubinModule

# p: pointer, i: int32, l: int64, f: float32 (must match the extern "C" kernels in stereo_ops.cu)
SIGNATURES = {
    "corr_volume": "pppiiiillllf",
    "dw_line": "pppppliiiiii",
    "soft_argmax": "ppliiilllli",
    "spx_upsample": "pppliiillllf",
    "spx_deconv_upsample": "pppppliiiiiif",
    "norm_pad_pair": "ppppliiiiiifi",
    "hypotheses": "ppppppiiiiil",
    "refine_input": "ppppiifl",
}

load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)

CL = torch.channels_last
_TILE = 32  # corr_volume: pixels x disparities per block (stereo_ops.cu CT)
_MAX_ROWS = 65535  # corr_volume: one grid row per feature row
_TOPK_MAX = 8  # soft_argmax (stereo_ops.cu TOPK_MAX)
_SPX_J = 4  # spx_deconv_upsample: outputs per thread (stereo_ops.cu SPX_J)


def _nhwc(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.float16 or x.dim() != 4:  # noqa: PLR2004 - NCHW
        msg = f"stereo_ops: expected a 4-D fp16 tensor, got {x.dtype} {tuple(x.shape)}"
        raise RuntimeError(msg)
    return x.contiguous(memory_format=CL)


def corr_volume(
    k: CubinModule,
    left: torch.Tensor,
    right: torch.Tensor,
    out: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """`out[n, d, y, x] = scale * sum_c left[n, c, y, x] * right[n, c, y, x - d]` (0 for x < d), one kernel.

    `left` / `right`: fp16 `[N, C, H, W]` (made channels-last); `out`: any fp16 `[N, D, H, W]` view (its strides are
    used as they are, e.g. a squeezed `[N, 1, D, H, W]` volume).

    Raises:
        RuntimeError: Not fp16, shapes differ, or more than 65535 feature rows (`H`; batches with `N * H` above
            that run one launch per image).
    """
    left, right = _nhwc(left), _nhwc(right)
    n, c, h, w = left.shape
    if right.shape != left.shape or out.dtype != torch.float16 or out.shape[0] != n or tuple(out.shape[2:]) != (h, w):
        msg = f"corr_volume: views {tuple(left.shape)} / {tuple(right.shape)}, output {tuple(out.shape)} {out.dtype}"
        raise RuntimeError(msg)
    if h > _MAX_ROWS:
        msg = f"corr_volume: H = {h} feature rows, at most {_MAX_ROWS}"
        raise RuntimeError(msg)
    if n * h > _MAX_ROWS:  # one grid row per feature row: one launch per image
        for i in range(n):
            corr_volume(k, left[i : i + 1], right[i : i + 1], out[i : i + 1], scale)
        return out
    d = out.shape[1]
    sn, sd, sy, sx = out.stride()
    blocks = -(-w // _TILE) * -(-d // _TILE)
    k.launch("corr_volume", (blocks, n * h, 1), (256, 1, 1), left, right, out, h, w, c, d, sn, sy, sx, sd, scale)
    return out


def dw_line(  # noqa: PLR0913 - input, the conv's weights, axis and the optional residual / destination
    k: CubinModule,
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    axis: int,
    *,
    res: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Depthwise 1xK (`axis` 0) / Kx1 (`axis` 1) conv, zero padding K // 2 (odd K), plus `res`; `w` fp32 `[K, C]`.

    `x` fp16 (made channels-last); `res` / `out` dense channels-last tensors of `x`'s shape, `out` may be `res`
    (accumulate in place).
    """
    x = _nhwc(x)
    n, c, h, wd = x.shape
    y = torch.empty_like(x, memory_format=CL) if out is None else out
    for t in (y, res):
        if t is not None and (t.shape != x.shape or t.dtype != x.dtype or not t.is_contiguous(memory_format=CL)):
            msg = f"dw_line: residual / output must be dense channels-last {tuple(x.shape)} fp16"
            raise RuntimeError(msg)
    if w.dim() != 2 or w.shape[1] != c or not w.is_contiguous() or w.dtype != torch.float32:  # noqa: PLR2004 - [K, C]
        msg = f"dw_line: weights must be dense fp32 [K, {c}], got {w.dtype} {tuple(w.shape)}"
        raise RuntimeError(msg)
    vec = c % 8 == 0 and all(t is None or t.data_ptr() % 16 == 0 for t in (x, w, res, y))
    g = 8 if vec else 1
    k.launch("dw_line", *linear(n * h * wd * c // g), x, w, b, res, y, n * h * wd, h, wd, c, w.shape[0], axis, int(vec))
    return y


def hypotheses(
    k: CubinModule,
    maps: tuple[torch.Tensor, torch.Tensor],
    groups: tuple[torch.Tensor, torch.Tensor],
    disp: torch.Tensor,
) -> torch.Tensor:
    """The features of `n` disparity hypotheses a pixel: fp16 `[N, H, W, n, 2C + G]` (NMRF's, BridgeDepth's).

    `left(x) | right(x - d) | mean of left(x) * right(x - d) over each of the G = 32 groups`, linear along the row,
    zeros outside. `maps`, `groups`: fp16 `[N, C, H, W]` and `[N, 32 K, H, W]` pairs (made channels-last), C and K
    multiples of 8; `disp`: fp32 `[N * H * W, n]`.

    Raises:
        RuntimeError: Not fp16, or shapes that do not fit.
    """
    left, right, gl, gr = (_nhwc(t) for t in (*maps, *groups))
    b, c, h, w = left.shape
    n, g = disp.shape[-1], 32
    fits = left.shape == right.shape and gl.shape == gr.shape == (b, gl.shape[1], h, w) and disp.dtype is torch.float32
    if not fits or c % 8 or gl.shape[1] % (8 * g) or disp.numel() != b * h * w * n:
        msg = f"hypotheses: maps {tuple(left.shape)}, groups {tuple(gl.shape)}, disparities {tuple(disp.shape)}"
        raise RuntimeError(msg)
    out = torch.empty((b, h, w, n, 2 * c + g), device=disp.device, dtype=torch.float16)
    total = out.numel() // 8
    at = w, n, c, g, gl.shape[1] // g, total
    k.launch("hypotheses", *linear(total), left, right, gl, gr, disp.contiguous(), out, *at)
    return out


def refine_input(
    k: CubinModule, left: torch.Tensor, right: torch.Tensor, disp: torch.Tensor, mul: float = 1.0
) -> torch.Tensor:
    """The inputs of a refinement network's convolutions of the images and of the disparity: fp16 `[N, 16, H, W]`.

    The first 8 channels are `disp_warp(right, disp) - left | left | 0 0` (DLNR's, AANet's warp), the others
    `m | disp * mul - m | m | 0 ...` with `m` the fp16 `disp * mul`. `left`, `right`: fp32 `[N, 3, H, W]`, `disp`: fp32
    `[N, 1, H, W]`.

    Raises:
        RuntimeError: Not fp32, or shapes that do not fit.
    """
    n, _, h, w = left.shape
    fits = left.shape == right.shape == (n, 3, h, w) and disp.shape == (n, 1, h, w) and min(h, w) > 1
    if not fits or any(t.dtype != torch.float32 for t in (left, right, disp)):
        msg = f"refine_input: fp32 images {tuple(left.shape)} {tuple(right.shape)}, disparity {tuple(disp.shape)}"
        raise RuntimeError(msg)
    out = torch.empty((n, 16, h, w), device=disp.device, dtype=torch.float16, memory_format=CL)
    maps = left.contiguous(), right.contiguous(), disp.contiguous()
    k.launch("refine_input", *linear(disp.numel()), *maps, out, h, w, mul, disp.numel())
    return out


def soft_argmax(k: CubinModule, cost: torch.Tensor, topk: int = 0) -> torch.Tensor:
    """`sum_d softmax_d(cost) * d` over dim 1 of fp16 `cost` `[N, D, H, W]` (any strides), float32 `[N, 1, H, W]`.

    `topk` 1..8: only the `topk` largest costs per pixel take part (top-k regression; lower `d` first on ties).

    Raises:
        RuntimeError: Not a 4-D fp16 tensor, no disparities, or `topk` above 8.
    """
    if cost.dtype != torch.float16 or cost.dim() != 4 or topk > _TOPK_MAX or cost.shape[1] < 1:  # noqa: PLR2004 - NCHW
        msg = (
            f"soft_argmax: expected a 4-D fp16 cost with D >= 1 and topk <= {_TOPK_MAX}, "
            f"got {cost.dtype} {tuple(cost.shape)}"
        )
        raise RuntimeError(msg)
    n, d, h, w = cost.shape
    out = torch.empty(n, 1, h, w, device=cost.device, dtype=torch.float32)
    sn, sd, sy, sx = cost.stride()
    k.launch("soft_argmax", *linear(n * h * w), cost, out, n * h * w, h, w, d, sn, sd, sy, sx, topk)
    return out


def spx_upsample(k: CubinModule, low: torch.Tensor, logits: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Superpixel upsampling: each output pixel mixes the 3x3 neighbourhood (zero padded) of its coarse pixel.

    `out[n, Y, X] = scale * sum_k softmax_k(logits[n, k, Y, X]) * low[n, Y // f + k // 3 - 1, X // f + k % 3 - 1]`,
    i.e. `context_upsample(low * scale, softmax(logits))` of LAS2 in one pass, without the
    unfolded and upsampled float32 intermediates. `low` float32 `[N, 1, h, w]`; `logits` fp16 `[N, 9, h f, w f]`
    (any strides, e.g. a channel slice); returns float32 `[N, h f, w f]`.

    Raises:
        RuntimeError: Wrong dtypes, not 9 logits, or the logits are not an integer multiple of `low`'s size.
    """
    n, _, h, w = low.shape
    f = logits.shape[2] // h if h else 0
    if (
        low.dtype != torch.float32
        or low.shape[1] != 1
        or logits.dtype != torch.float16
        or logits.shape[:2] != (n, 9)
        or f < 1
        or tuple(logits.shape[2:]) != (h * f, w * f)
    ):
        msg = f"spx_upsample: low {tuple(low.shape)} {low.dtype}, logits {tuple(logits.shape)} {logits.dtype}"
        raise RuntimeError(msg)
    low = low.contiguous()
    out = torch.empty(n, h * f, w * f, device=low.device, dtype=torch.float32)
    sn, sk, sy, sx = logits.stride()
    p = out.numel()
    k.launch("spx_upsample", *linear(p), low, logits, out, p, h, w, f, sn, sk, sy, sx, scale)
    return out


def spx_deconv_weights(deconv: torch.nn.ConvTranspose2d) -> tuple[torch.Tensor, torch.Tensor]:
    """`spx_deconv_upsample`'s float32 `[4, 4, C, 9]` weight and `[9]` bias of a `ConvTranspose2d(C, 9, 4, 2, 1)`.

    A transposed conv without a bias gets zeros.

    Raises:
        RuntimeError: Not a 4 x 4, stride-2, padding-1 transposed conv to 9 channels with `C % 8 == 0`.
    """
    w, b = deconv.weight.detach(), deconv.bias
    if (
        deconv.groups != 1
        or tuple(w.shape[1:]) != (9, 4, 4)
        or w.shape[0] % 8
        or (deconv.stride, deconv.padding, deconv.output_padding, deconv.dilation) != ((2, 2), (1, 1), (0, 0), (1, 1))
    ):
        msg = f"spx_deconv_weights: unsupported {deconv}"
        raise RuntimeError(msg)
    bias = w.new_zeros(9) if b is None else b.detach()
    return w.float().permute(2, 3, 0, 1).contiguous(), bias.float().contiguous()


def spx_deconv_upsample(
    k: CubinModule, low: torch.Tensor, x: torch.Tensor, weights: tuple[torch.Tensor, torch.Tensor], scale: float = 1.0
) -> torch.Tensor:
    """`spx_upsample(low, deconv(x), scale)` in one pass: the 9 logits made per output pixel, never stored.

    `x` fp16 `[N, C, h2, w2]` (made channels-last), `weights` from `spx_deconv_weights`, `low` float32 `[N, 1, h, w]`
    with `2 h2` and `2 w2` the same multiple of `h` and `w`; returns float32 `[N, 2 h2, 2 w2]`.

    Raises:
        RuntimeError: Wrong dtypes or shapes.
    """
    x = _nhwc(x)
    wt, bias = weights
    n, c, h2, w2 = x.shape
    h, w = low.shape[-2:]
    f = 2 * h2 // h if h else 0
    if (
        low.dtype != torch.float32
        or tuple(low.shape[:2]) != (n, 1)
        or tuple(wt.shape) != (4, 4, c, 9)
        or f < 1
        or (2 * h2, 2 * w2) != (h * f, w * f)
        or x.data_ptr() % 16
    ):
        msg = f"spx_deconv_upsample: low {tuple(low.shape)} {low.dtype}, x {tuple(x.shape)}, weight {tuple(wt.shape)}"
        raise RuntimeError(msg)
    low = low.contiguous()
    out = torch.empty(n, 2 * h2, 2 * w2, device=x.device, dtype=torch.float32)
    p = n * 2 * h2 * 2 * -(-w2 // _SPX_J)  # work items: one per row, column parity and group of `_SPX_J` columns
    (blocks, _, _), block = linear(p)
    smem = wt.numel() * 4
    k.launch(
        "spx_deconv_upsample",
        (min(blocks, 1024), 1, 1),
        block,
        x,
        wt,
        bias,
        low,
        out,
        p,
        c,
        h2,
        w2,
        h,
        w,
        f,
        scale,
        smem=smem,
    )
    return out


def convex_upsample(disp: torch.Tensor, logits: torch.Tensor, scale: float = 4.0) -> torch.Tensor:
    """IGEV-style final upsampling `context_upsample(disp * scale, softmax(logits, 1))` as one `spx_upsample`.

    `disp` `[N, 1, h, w]` (cast to float32), `logits` `[N, 9, h f, w f]` (cast to fp16); returns float32
    `[N, 1, h f, w f]`. The library is loaded for `disp`'s device.
    """
    return spx_upsample(load(disp.device), disp.float(), logits.half(), scale).unsqueeze(1)


def norm_pad_pair(  # noqa: PLR0913 - images, statistics, padding and scale
    k: CubinModule,
    left: torch.Tensor,
    right: torch.Tensor,
    ms: torch.Tensor,
    *,
    pads: tuple[int, int, int, int] = (0, 0, 0, 0),
    mul: float = 1.0,
    fill: str = "replicate",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pad, scale and normalize both fp32 `[N, 3, H, W]` images into one fp16 channels-last batch `[2N, 3, H', W']`.

    The result is the first 3 of 8 channels, the others zero, as the first convolution reads them (`pad8`).

    `(img * mul - mean) / std`, padded by `pads` (`F.pad` order: left, right, top, bottom) with `fill` `"replicate"`
    or `"zero"` (zeros after the normalisation); `ms`: fp32 `[2, 3]` (mean, std) on the images' device. Left images
    come first. `out`: an earlier result's 8 channels (`pad8`) to write into.

    Raises:
        RuntimeError: Not two fp32 RGB batches of one shape, `ms` not fp32 `[2, 3]`, negative padding, an unknown
            `fill` or an `out` that does not fit.
    """
    if fill not in {"replicate", "zero"}:
        msg = f"norm_pad_pair: fill must be 'replicate' or 'zero', got {fill!r}"
        raise RuntimeError(msg)
    if left.shape != right.shape or left.dim() != 4 or left.shape[1] != 3 or ms.shape != (2, 3) or min(pads) < 0:  # noqa: PLR2004
        got = f"{tuple(left.shape)} {tuple(right.shape)} {tuple(ms.shape)} {pads}"
        msg = f"norm_pad_pair: expected two [N, 3, H, W] images, [2, 3] statistics and padding >= 0, got {got}"
        raise RuntimeError(msg)
    if any(t.dtype != torch.float32 for t in (left, right, ms)):
        msg = f"norm_pad_pair: expected fp32, got {left.dtype} {right.dtype} {ms.dtype}"
        raise RuntimeError(msg)
    n, _, h, w = left.shape
    pl, pr, pt, pb = pads
    hp, wp = h + pt + pb, w + pl + pr
    if out is None:
        out = torch.empty(2 * n, 8, hp, wp, device=left.device, dtype=torch.float16, memory_format=CL)
    elif out.shape != (2 * n, 8, hp, wp) or out.dtype != torch.float16 or not out.is_contiguous(memory_format=CL):
        msg = f"norm_pad_pair: out must be fp16 channels-last {(2 * n, 8, hp, wp)}, got {out.dtype} {tuple(out.shape)}"
        raise RuntimeError(msg)
    lc, rc = left.contiguous(), right.contiguous()
    k.launch(
        "norm_pad_pair",
        *linear(2 * n * hp * wp),
        lc,
        rc,
        ms.contiguous(),
        out,
        n,
        h,
        w,
        hp,
        wp,
        pt,
        pl,
        mul,
        int(fill == "zero"),
    )
    return first_channels(out, 3)
