"""OCR kernels: BGR bytes, detector input, depthwise 9x9, fp16 1x1 epilogues, SE blocks, crops, components, lines."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library, linear
from fastforks._core.upload import device_tensor

_WAVE = 2048  # bias_act blocks per launch (planes x HW blocks)
_EPILOGUES = ("none", "relu", "gelu", "residual")
_DW = {  # (K, row stride, column stride): kernel, output rows per thread (levels.cu DW_NHWC)
    (3, 1, 1): ("dw_nhwc3_f16", 4),
    (5, 1, 1): ("dw_nhwc5_f16", 2),
    (5, 2, 1): ("dw_nhwc5s2_f16", 2),
    (7, 1, 1): ("dw_nhwc7_f16", 2),
    (9, 1, 1): ("dw_nhwc9_f16", 2),
}
DW_TAPS = frozenset(_DW)  # the (K, row stride, column stride) `depthwise_nhwc` runs
_SMALL_W = 4096  # conv_small_f16's shared-memory weight (floats)
_SMALL_VECS = {(3, 3, 3): (32, 24, 16, 8), (2, 2, 12): (24, 8), (2, 2, 24): (12, 8)}  # (R, S, Ci): channels / thread
SIGNATURES = (
    {
        "bgr_bytes": "ppll",
        "dw_nchw_k9": "ppppiii",
        "warp_crops": "pppppiiii",
        "cc_runs": "ppii",
        "cc_merge8": "ppii",
        "cc_flatten": "pppi",
        "rec_lines": "ppi",
        "rec_lines_f16": "ppi",
        "rec_lines_nhwc_f16": "ppi",
        "det_page_f16": "plllii" + "p" * 9 + "ii" + "f" * 6,
        "det_page_f32": "plllii" + "p" * 9 + "ii" + "f" * 6,
        "det_page_nhwc_f16": "plllii" + "p" * 9 + "ii" + "f" * 6,
        "se_fc_f16": "ppppiiiff",
        "se_scale_f16": "ppppliliii",
        "cat_nhwc_f16": "piiiil" + "pillli" * 4,
        "conv_small_f16": "pppp" + "i" * 15,
        "db_head_f16": "pppppp" + "i" * 4,
        "softmax_best_f16": "ppppi",
    }
    | {name: "ppppiiiiiiiiiffil" for name, _ in _DW.values()}
    | {f"bias_{e}": "ppppiii" for e in _EPILOGUES}
)
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def levels(image: torch.Tensor) -> torch.Tensor:
    """Reorder RGB planes and round normalized inputs to eight-bit levels."""
    if image.dtype == torch.uint8:
        return image.flip(1)
    x = image.float().contiguous()
    out = torch.empty_like(x, dtype=torch.uint8)
    load(x.device).launch("bgr_bytes", *linear(x.numel()), x, out, x.shape[2] * x.shape[3], x.numel())
    return out


def depthwise9(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """`conv2d(x, w, bias, padding=4, groups=C)` for fp16 NCHW `x` and depthwise 9x9 weights `[C, 1, 9, 9]`."""
    n, c, h, wd = x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    grid = ((wd + 63) // 64, (h + 31) // 32, n * c)
    b = None if bias is None else bias.reshape(c).contiguous()
    load(x.device).launch("dw_nchw_k9", grid, (256, 1, 1), x, w.contiguous(), b, out, c, h, wd)
    return out


def bias_act(
    y: torch.Tensor, bias: torch.Tensor, act: str = "none", residual: torch.Tensor | None = None
) -> torch.Tensor:
    """`act(y + bias[c])` in place on a contiguous fp16 `y` `[N, C, ...]` (act: none, relu, exact gelu, residual).

    Bit-equal to PyTorch's fp16 `y + bias.reshape(1, C, 1, ...)` followed by the activation (or `+ residual`, a
    contiguous tensor of `y`'s shape): the sum is rounded to fp16 first.
    """
    n, c = y.shape[:2]
    hw = y[0, 0].numel()
    planes = n * c
    blocks = min(max((hw // (8 if hw % 8 == 0 else 1) + 255) // 256, 1), max(1, _WAVE // planes))
    args = (y, bias.reshape(c), y if residual is None else residual, y, c, hw, planes)
    load(y.device).launch(f"bias_{act}", (blocks, min(planes, 65535), 1), (256, 1, 1), *args)
    return y


def se_gate(  # noqa: PLR0913, PLR0917 - the pooled map, both layers and the hardsigmoid
    m: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor, slope: float, offset: float
) -> torch.Tensor:
    """`clamp(z*slope+offset, 0, 1)`, `z = W2 relu(W1 m + b1) + b2`, of a pooled fp16 `[B, C, 1, 1]` map (2 launches).

    The squeeze-excitation gate: 1x1 conv weights `[R, C, 1, 1]` / `[C, R, 1, 1]`, biases of R / C elements. Sums in
    float32; each step rounds to fp16 as PyTorch's separate ops do.
    """
    b, c = m.shape[:2]
    r = w1.shape[0]
    h = torch.empty(b, r, dtype=m.dtype, device=m.device)
    s = torch.empty(b, c, 1, 1, dtype=m.dtype, device=m.device)
    lib = load(m.device)
    lib.launch("se_fc_f16", ((r + 7) // 8, b, 1), (256, 1, 1), m.contiguous(), w1, b1, h, c, r, 0, 0.0, 0.0)
    lib.launch("se_fc_f16", ((c + 7) // 8, b, 1), (256, 1, 1), h, w2, b2, s, r, c, 1, slope, offset)
    return s


def se_scale(x: torch.Tensor, s: torch.Tensor | None, r: torch.Tensor | None = None, shift: int = 0) -> torch.Tensor:
    """`x * s + r` of an fp16 map `[B, C, H, W]`, its gate `[B, C, 1, 1]` and a residual, both optional; bit-equal.

    `r` is read nearest-upsampled by `2**shift` (PyTorch's `nearest_interp` by a power of two, then the add). One launch
    for channels-last maps (C % 8 == 0) or a gate alone on NCHW maps; PyTorch's ops otherwise.
    """
    b, c, h, w = x.shape
    nhwc = x.is_contiguous(memory_format=torch.channels_last) and c % 8 == 0
    ok = (
        x.is_cuda
        and x.dtype == torch.float16
        and not x.data_ptr() % 16
        and (nhwc or (x.is_contiguous() and h * w % 8 == 0))
    )
    if s is not None:
        ok = ok and s.dtype == torch.float16 and s.shape == (b, c, 1, 1) and s.is_contiguous()
    if r is not None:
        ok = ok and nhwc and r.dtype == torch.float16 and r.shape == (b, c, h >> shift, w >> shift)
        ok = ok and (h, w) == (r.shape[2] << shift, r.shape[3] << shift) and not r.data_ptr() % 16
        ok = ok and r.is_contiguous(memory_format=torch.channels_last)
    if not ok:
        y = x if s is None else x * s
        if r is None:
            return y
        return y + (r.repeat_interleave(1 << shift, 2).repeat_interleave(1 << shift, 3) if shift else r)
    y = torch.empty_like(x)
    n = x.numel() // 8
    load(x.device).launch("se_scale_f16", *linear(n), x, s, r, y, n, c, h * w, w, shift, int(nhwc))
    return y


def depthwise_nhwc(  # noqa: PLR0913 - the conv's operands, geometry and epilogue
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    padding: tuple[int, int],
    act: int,
    *,
    stride: tuple[int, int] = (1, 1),
    affine: tuple[float, float] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """A depthwise K x K convolution of a channels-last fp16 map, weight `[K, K, C]`: fvm_conv's `dwconv` bit for bit.

    K 3, 5, 7 or 9 (`DW_TAPS`: stride 1, or (2, 1) at K 5). `act` 0 none / 1 relu / 4 hardswish, then `affine`
    (a, c): fp16(y * a + c) as fvm_conv's `affine_act`. `out` may be a channel slice of a wider channels-last buffer.
    None if unsupported.
    """
    b, c, h, wd = x.shape
    k = w.shape[0]
    ph, pw = padding
    p, q = (h + 2 * ph - k) // stride[0] + 1, (wd + 2 * pw - k) // stride[1] + 1
    ld = c if out is None else out.stride(3)
    if not (
        (k, *stride) in _DW and w.shape == (k, k, c) and c % 2 == 0 and act in {0, 1, 4} and x.is_cuda
        and x.dtype == w.dtype == torch.float16 and x.is_contiguous(memory_format=torch.channels_last)
        and w.is_contiguous() and (bias is None or (bias.dtype == torch.float16 and bias.is_contiguous()))
        and (out is None or (
            out.shape == (b, c, p, q) and out.dtype == x.dtype and out.stride() == (ld * p * q, 1, ld * q, ld)
            and ld % 2 == 0 and out.storage_offset() % 2 == 0
        ))
    ):  # fmt: skip
        return None
    if out is None:
        out = torch.empty(b, c, p, q, dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    name, rows = _DW[(k, *stride)]
    total = b * -(-p // rows) * ((q + 7) // 8) * (c // 2)
    fa, fc = affine or (1.0, 0.0)
    load(x.device).launch(
        name, *linear(total, 128), x, w, bias, out, h, wd, c // 2, p, q, ph, pw, act, int(affine is not None), fa, fc,
        ld // 2, total,
    )  # fmt: skip
    return out


def conv_small(  # noqa: PLR0913 - the conv's operands and geometry
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    stride: tuple[int, int],
    pad: tuple[int, int],
    out: tuple[int, int],
    act: int,
) -> torch.Tensor | None:
    """A direct convolution of a channels-last fp16 map with few channels (`Co * R * S * Ci <= 4096`, `Co % 4 == 0`).

    `w` is a channels-last `[Co, Ci, R, S]` weight, `pad` the zero rows / columns before (the far side by bounds), `out`
    the output size, `act` 0 none / 1 relu / 5 exact gelu; fp32 sums from the bias. None if unsupported.
    """
    b, ci, h, wd = x.shape
    co, _, r, s = w.shape
    wt = w.permute(0, 2, 3, 1)
    if not (
        co % 4 == 0 and co * r * s * ci <= _SMALL_W and act in {0, 1, 5} and b * out[0] * out[1] * co < 2**31
        and x.is_cuda and x.dtype == w.dtype == torch.float16
        and x.is_contiguous(memory_format=torch.channels_last) and wt.is_contiguous()
        and (bias is None or (bias.dtype == torch.float16 and bias.is_contiguous()))
    ):  # fmt: skip
        return None
    p, q = out
    y = torch.empty(b, co, p, q, dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    vec = next((v for v in _SMALL_VECS.get((r, s, ci), ()) if co % v == 0), 4)
    total = b * p * q * (co // vec)
    blocks = (total + 255) // 256
    grid = (-(-blocks // -(-blocks // 2048)), 1, 1)  # <= 2048 blocks (each stages the weight), equal work per thread
    load(x.device).launch(
        "conv_small_f16", grid, (256, 1, 1), x, wt, bias, y, h, wd, ci, co, r, s, *stride, *pad, p, q, act, total, vec
    )
    return y


def db_head(
    x: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor
) -> torch.Tensor | None:
    """PP-OCR's DB head tail in one launch, the 2x middle map never stored.

    Conv transpose 2x2/2 + bias + relu, conv transpose 2x2/2 to one map + bias, sigmoid. `x` channels-last fp16
    `[N, C, H, W]` (C 16 / 24 / 32 / 64), `w1` `[(i, j, m), C, 1, 1]` and `b1` `[(i, j, m)]` (`fvm_convt`'s), `w2`
    the second conv transpose's `[C, 1, 2, 2]`, `b2` one value. Returns `[N, 1, 4H, 4W]` (None if unsupported).
    """
    n, cin, h, wd = x.shape
    cmid = w1.shape[0] // 4
    if not (
        cin in {16, 24, 32, 64} and cmid == cin and w1.shape == (4 * cmid, cin, 1, 1)
        and w2.shape == (cmid, 1, 2, 2) and b1.numel() == 4 * cmid and b2.numel() == 1 and n * h * wd * 16 < 2**31
        and x.is_cuda and all(t.dtype == torch.float16 and t.is_contiguous() for t in (w1, b1, w2, b2))
        and x.dtype == torch.float16 and x.is_contiguous(memory_format=torch.channels_last)
    ):  # fmt: skip
        return None
    y = torch.empty(n, 1, 4 * h, 4 * wd, dtype=x.dtype, device=x.device)
    npix = n * h * wd
    grid = (min(-(-npix // 128), 144), 1, 1)  # 8 warps x 16 pixels per block; each block stages the weights once
    load(x.device).launch("db_head_f16", grid, (256, 1, 1), x, w1, b1, w2, b2, y, h, wd, cin, npix)
    return y


def softmax_best(x: torch.Tensor, bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """`F.softmax(x + bias, -1).max(-1)` of logits `[..., C]` (bias `[C]` or None), the values as float32.

    fp16 CUDA: one launch, no `[..., C]` map stored; a value may differ from PyTorch's in the last fp16 bit (another
    float32 sum order).
    """
    if x.dtype != torch.float16 or not x.is_cuda or (bias is not None and bias.dtype != x.dtype):
        p, k = F.softmax(x if bias is None else x + bias, -1).max(-1)
        return p.float(), k
    x = x.contiguous()
    p = torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device)
    k = torch.empty(x.shape[:-1], dtype=torch.int64, device=x.device)
    b = None if bias is None else bias.contiguous()
    load(x.device).launch("softmax_best_f16", (p.numel(), 1, 1), (256, 1, 1), x, b, p, k, x.shape[-1])
    return p, k


def cat_nhwc(xs: list[torch.Tensor], shifts: list[int], extra: int = 0) -> torch.Tensor:
    """`torch.cat` of fp16 maps along channels into a channels-last map, source k nearest-upsampled by `2**shifts[k]`.

    `shifts[k] == -1` takes source k's 2 x 2 stride-1 SAME max pool instead (the PP-HGNetV2 stem). One launch for up
    to 4 sources whose channel stride is 1 (channels-last, also views such as a cropped pool output) with 8-aligned
    channels and strides; otherwise PyTorch's upsampling and cat. `extra` more channels are left unwritten at the end
    (for a convolution to write in place).
    """
    up = [max(s, 0) for s in shifts]  # -1: 2 x 2 stride-1 SAME max pool (window right / down), same size
    b, h, w = xs[0].shape[0], xs[0].shape[2] << up[0], xs[0].shape[3] << up[0]
    ok = len(xs) <= 4 and extra % 8 == 0 and all(  # noqa: PLR2004 - kernel arguments
        x.is_cuda and x.dtype == torch.float16 and x.shape[0] == b and (x.shape[2] << s, x.shape[3] << s) == (h, w)
        and x.stride(1) == 1 and x.shape[1] % 8 == 0 and x.data_ptr() % 16 == 0
        and all(d % 8 == 0 for d in (x.stride(0), x.stride(2), x.stride(3)))
        for x, s in zip(xs, up, strict=True)
    )  # fmt: skip
    if not ok:
        ys = [
            F.max_pool2d(F.pad(x, (0, 1, 0, 1), value=-math.inf), 2, 1) if s < 0
            else x.repeat_interleave(1 << s, 2).repeat_interleave(1 << s, 3) if s else x
            for x, s in zip(xs, shifts, strict=True)
        ]  # fmt: skip
        y = torch.cat(ys, 1)
        cl = torch.channels_last
        out = torch.empty(b, y.shape[1] + extra, h, w, dtype=y.dtype, device=y.device, memory_format=cl)
        out[:, : y.shape[1]] = y
        return out
    c = sum(x.shape[1] for x in xs)
    ldo = c + extra
    out = torch.empty(b, ldo, h, w, dtype=xs[0].dtype, device=xs[0].device, memory_format=torch.channels_last)
    args = [
        a for x, s in zip(xs, shifts, strict=True) for a in (x, x.shape[1], x.stride(0), x.stride(2), x.stride(3), s)
    ]
    args += [xs[0], 0, 0, 0, 0, 0] * (4 - len(xs))
    vecs = b * h * w * c // 8
    load(out.device).launch("cat_nhwc_f16", *linear(vecs), out, h, w, c, ldo, vecs, *args)
    return out


def warp_crops(  # noqa: PLR0913, PLR0917 - the image, the per-crop tables and the output size
    image: torch.Tensor, mats: torch.Tensor, meta: torch.Tensor, table: torch.Tensor, total: int, pixels: int
) -> torch.Tensor:
    """OpenCV `warpPerspective` (cubic, replicate) crops of a contiguous uint8 `[C, H, W]` image in one launch.

    Args:
        image: Source image.
        mats: `[N, 9]` float64 crop-to-source maps (`fastforks.ocr._crop.perspective`).
        meta: `[N, 4]` int32 per crop: height, width, coordinate block width, first output pixel.
        table: `[1024, 16]` int16 bicubic weights (`fastforks.ocr._crop._cubic_table`).
        total: Output pixels (all crops).
        pixels: The largest crop's pixel count.

    Returns:
        `[C, total]` uint8: the crops concatenated, each row-major.
    """
    c, h, w = image.shape
    out = torch.empty(c, total, dtype=torch.uint8, device=image.device)
    grid = (min(max((pixels + 255) // 256, 1), 1024), mats.shape[0], 1)
    load(image.device).launch("warp_crops", grid, (256, 1, 1), image, mats, meta, table, out, c, h, w, total)
    return out


def min_labels(mask: torch.Tensor) -> torch.Tensor:
    """8-connected component labels of a `[h, w]` bool map, by union-find (three launches, no host sync).

    Returns:
        int64 `[h, w]`: each set pixel its component's smallest pixel index (raster order), `h * w` elsewhere.
    """
    h, w = mask.shape
    n = h * w
    mask = mask.contiguous()
    parent = torch.empty(n, dtype=torch.int32, device=mask.device)
    label = torch.empty(h, w, dtype=torch.int64, device=mask.device)
    lib, grid, block = load(mask.device), (min(max((n + 255) // 256, 1), 4096), 1, 1), (256, 1, 1)
    lib.launch("cc_runs", ((h + 7) // 8, 1, 1), block, mask, parent, h, w)
    lib.launch("cc_merge8", grid, block, mask, parent, h, w)
    lib.launch("cc_flatten", grid, block, mask, parent, label, n)
    return label


def rec_lines(
    lines: list[torch.Tensor],
    widths: list[int],
    width: int,
    dtype: torch.dtype = torch.float32,
    *,
    channels_last: bool = False,
) -> torch.Tensor:
    """`fastforks.ocr._runner.rec_batches`' input of uint8 `[3, h, w]` CUDA lines (any strides) in one launch.

    Each line resized to `48 x widths[i]` (OpenCV linear, bit-equal), scaled to [-1, 1], zero-padded to `width`:
    `[len(lines), 3, 48, width]` as `dtype` (float32, or float16 = `.to(torch.float16)` of the float32 result), in
    `channels_last` memory format if set (float16 only).
    """
    if channels_last and dtype != torch.float16:
        msg = f"channels-last recogniser lines are float16 only, not {dtype}"
        raise ValueError(msg)
    dev = lines[0].device
    meta = [(t.data_ptr(), *t.stride(), *t.shape[1:], rw) for t, rw in zip(lines, widths, strict=True)]
    b = len(lines)
    if channels_last:
        out = torch.empty(b, 48, width, 3, dtype=dtype, device=dev).permute(0, 3, 1, 2)
        name = "rec_lines_nhwc_f16"
    else:
        out = torch.empty(b, 3, 48, width, dtype=dtype, device=dev)
        name = "rec_lines_f16" if dtype == torch.float16 else "rec_lines"
    grid = ((width + 127) // 128, b, 1)  # one thread per output column
    load(dev).launch(name, grid, (128, 1, 1), device_tensor(meta, dtype=torch.int64, device=dev), out, width)
    return out


def det_page(  # noqa: PLR0913 - the page, its geometry and normalisation, and the output dtype and layout
    bgr: torch.Tensor,
    size: tuple[int, int],
    mean: tuple[float, ...],
    std: tuple[float, ...],
    dtype: torch.dtype,
    *,
    channels_last: bool = False,
) -> torch.Tensor:
    """`fastforks.ocr._runner.det_input(bgr).to(dtype)` of a uint8 `[1, 3, H, W]` CUDA page (any strides) in one launch.

    OpenCV's linear resize to `size` (bit-equal), then `x * (1 / 255 / std) + (-mean / std)` per channel in float32
    (two roundings), stored as `dtype` (float16 or float32): `[1, 3, h, w]`, channels-last with `channels_last`
    (float16 only).
    """
    if channels_last and dtype != torch.float16:
        msg = f"channels-last detector pages are float16 only, not {dtype}"
        raise ValueError(msg)
    from fastforks.detection._cv2_resize import _device_taps  # noqa: PLC0415 - the cached OpenCV taps

    h, w = size
    src = bgr[0]
    x0, x1, a0, a1 = _device_taps(src.shape[2], w, src.device, rows=False)
    y0, y1, b0, b1 = _device_taps(src.shape[1], h, src.device, rows=True)
    if channels_last:
        out = torch.empty(1, h, w, 3, dtype=dtype, device=src.device).permute(0, 3, 1, 2)
    else:
        out = torch.empty(1, 3, h, w, dtype=dtype, device=src.device)
    k = [1.0 / 255.0 / s for s in std]
    c = [-m / s for m, s in zip(mean, std, strict=True)]
    name = "det_page_nhwc_f16" if channels_last else "det_page_f16" if dtype == torch.float16 else "det_page_f32"
    args = (src, *src.stride(), *src.shape[1:], x0, x1, a0, a1, y0, y1, b0, b1, out, h, w, *k, *c)
    load(src.device).launch(name, *linear(out.numel()), *args)
    return out
