"""Segmentation networks built by Hugging Face transformers, and the upstream test-time protocols.

We extend transformers rather than re-implement it: a family's card names the model class (`[params] arch`, e.g.
`"SegformerForSemanticSegmentation"`), the variant's files are the checkpoint's `config.json` and weights from the
authors' Hugging Face repository (hash-checked by the core), and `pretrained` builds the class from them exactly as
`from_pretrained` does (including transformers' checkpoint key conversions).

The protocol helpers reproduce how each upstream evaluates on ADE20K, on `[B, 3, H, W]` float images:

- `target_size`: mmseg `Resize(scale=(long, short), keep_ratio=True)` or detectron2 `ResizeShortestEdge(short,
  max_size)`; `resize` is OpenCV's `INTER_LINEAR` (bilinear, half-pixel centres, no antialiasing) on the device.
- `upsample_argmax`: the per-pixel argmax of upsampled logits, class chunk by chunk (no full-resolution logits).
- `slide`: mmseg `slide_inference` (overlapping crops, logits averaged).
- `eomt_windows`: EoMT's semantic windowing (square windows along the longer side, overlap spread evenly).
- `mask_semantic`: detectron2 / Mask2Former `semantic_inference` (class softmax without the void class times the
  sigmoid of the mask logits); `class_probs` is its class softmax.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import re
import sys
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core import kernels
from fastforks._core.checkpoint import mismatch_details
from fastforks._core.errors import (
    BackendUnavailableError,
    CheckpointMismatchError,
    MissingDependencyError,
    install_hint,
)
from fastforks._core.kernels import note_fallback
from fastforks._core.model import eager_in_compile
from fastforks._core.tracing import in_onnx_export
from fastforks.shared.seg_size import eomt_windows, target_size

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from types import ModuleType

    from fastforks._core.runner import Context

__all__ = [
    "class_probs",
    "eomt_windows",
    "fused_semantic",
    "mask_semantic",
    "pad_bottom_right",
    "pretrained",
    "resize",
    "slide",
    "target_size",
    "transformers",
    "upsample",
    "upsample_argmax",
]


def transformers() -> ModuleType:
    """The installed `transformers`.

    Raises:
        BackendUnavailableError: transformers is not installed (MissingDependencyError) or is not 5.x.
    """
    try:
        import transformers  # noqa: PLC0415 - optional dependency (extra `transformers`)
    except ImportError as e:
        msg = (
            f"this model is built by transformers, which is not installed or cannot be imported ({e})"
            f": {install_hint('transformers')}"
        )
        raise MissingDependencyError(msg) from e
    if transformers.__version__.split(".", 1)[0] != "5":  # the patched Swin / Mask2Former call signatures are 5.x
        msg = f"needs transformers 5.x, found {transformers.__version__}: {install_hint('transformers')}"
        raise BackendUnavailableError(msg)
    return transformers


# The two tensor groups the Mask2Former / OneFormer Swin-L checkpoints legitimately differ in (matched in full):
# the backbone's final norm (the pixel decoder reads the per-stage norms instead; missing) and the relative-position
# index buffers (recomputed from the window size; unexpected). Any other key is a mismatch.
_UNUSED_MISSING = re.compile(r"model\.pixel_level_module\.encoder\.swin\.layernorm\.(?:weight|bias)")
_UNUSED_UNEXPECTED = re.compile(
    r"model\.pixel_level_module\.encoder\.swin\.encoder\.layers\.\d+\.blocks\.\d+\.attention\.self\.relative_position_index"
)


@contextlib.contextmanager
def _quiet(tf: ModuleType) -> Generator[None]:
    """No weight-loading progress bar and no load report (both restored afterwards).

    transformers logs a "LOAD REPORT" table of missing / unexpected keys as a warning; `pretrained` checks the same
    keys itself (raises on any but the known unused ones), so the table only repeated those.
    """
    log = tf.utils.logging
    was, level = log.is_progress_bar_enabled(), log.get_verbosity()
    log.disable_progress_bar()
    log.set_verbosity_error()
    try:
        yield
    finally:
        log.set_verbosity(level)
        if was:
            log.enable_progress_bar()


def _slot(net: torch.nn.Module, path: str) -> tuple[torch.nn.Module, str]:
    parent, _, name = path.rpartition(".")
    return net.get_submodule(parent), name


def _shared_slots(net: torch.nn.Module, sd: dict[str, torch.Tensor], bad: list[str]) -> list[str]:
    """Per differing key, the outermost module or tensor on its path that another name with other values shares."""
    names: dict[int, list[str]] = {}
    for n, x in [
        *net.named_modules(remove_duplicate=False),
        *net.named_parameters(remove_duplicate=False),
        *net.named_buffers(remove_duplicate=False),
    ]:
        names.setdefault(id(x), []).append(n)
    paths: dict[str, None] = {}
    for k in bad:
        parts = k.split(".")
        for i in range(1, len(parts) + 1):
            p, rest = ".".join(parts[:i]), "".join(f".{r}" for r in parts[i:])
            other = [sd.get(q + rest) for q in names[id(getattr(*_slot(net, p)))] if q != p]
            if any(v is not None and not torch.equal(v, sd[k]) for v in other):
                paths[p] = None
                break
    return list(paths)


def untie_to_checkpoint(net: torch.nn.Module, sd: dict[str, torch.Tensor]) -> list[str]:
    """Untie what transformers shares although the checkpoint holds different values for it; the untied paths.

    transformers ties some weights by key patterns regardless of the config (5.19: MM-Grounding-DINO's per-layer
    `bbox_embed.N` / `class_embed.N` parameters to layer 0, although `decoder_bbox_embed_share` is false), so
    `from_pretrained` silently drops the checkpoint's other values. For each differing tensor the outermost module
    or tensor whose aliases hold other checkpoint values gets its own copy, then the checkpoint is loaded again;
    aliases whose values agree (a decoder list shared with the top-level heads) stay shared. A tensor that no alias
    holds other checkpoint values for (grounding-dino-base: the checkpoint stores `model.decoder.bbox_embed`, the
    tie target is the top-level `bbox_embed`, which stays at its initial values) gets the checkpoint values copied in.

    Raises:
        CheckpointMismatchError: a tensor still differs from the checkpoint afterwards.
    """
    untied: list[str] = []
    copied: set[str] = set()
    while True:
        own = net.state_dict()
        bad = [k for k in sd if k in own and not torch.equal(own[k], sd[k].to(own[k].device, own[k].dtype))]
        if not bad:
            return untied
        paths = _shared_slots(net, sd, bad)
        if not paths and not copied.issuperset(bad):  # a tie overwrote the loaded values with initial ones
            copied.update(bad)
            with torch.no_grad():
                for k in bad:
                    own[k].copy_(sd[k])
            continue
        if not paths:
            what = "checkpoint"
            raise CheckpointMismatchError(what, f"{len(bad)} tensors differ after loading ({', '.join(bad[:3])})")
        done: set[tuple[int, str]] = set()  # one copy per slot, reached under several names when its holder is shared
        for p in paths:
            holder, name = _slot(net, p)
            if (id(holder), name) in done:
                continue
            done.add((id(holder), name))
            untied.append(p)
            x = getattr(holder, name)
            if isinstance(x, torch.nn.Parameter):
                setattr(holder, name, torch.nn.Parameter(x.detach().clone(), requires_grad=x.requires_grad))
            elif isinstance(x, torch.Tensor):
                holder.register_buffer(name, x.clone())  # in the state dict: persistent
            else:
                setattr(holder, name, copy.deepcopy(x))  # ModuleList children are "0", "1", ...
        net.load_state_dict({k: v for k, v in sd.items() if k in own}, strict=False)


def pretrained(ctx: Context, config: int = 0, weights: int = 1) -> torch.nn.Module:
    """`transformers.<ctx.params.arch>` with the variant's `config.json` (file `config`) and weights (file `weights`).

    CPU, float32, eval mode. transformers converts old checkpoint layouts on load (e.g. SegFormer's
    `encoder.block.*` keys), so this goes through `from_pretrained` with an in-memory state dict.

    Raises:
        BackendUnavailableError: transformers is not installed, has no such class, or misses a library to build it.
    """
    tf = transformers()
    cls = getattr(tf, ctx.params.arch, None)
    if cls is None:
        msg = f"transformers {tf.__version__} has no {ctx.params.arch}"
        raise BackendUnavailableError(msg)
    paths = ctx.weights()
    cfg = cls.config_class.from_json_file(str(paths[config]))
    sd = ctx.state_dict(weights, strip="")
    try:
        with _quiet(tf):
            net, info = cls.from_pretrained(
                None, config=cfg, state_dict=sd, output_loading_info=True, ignore_mismatched_sizes=True
            )
    except ImportError as e:  # e.g. Mask2Former / OneFormer build their training loss with scipy
        msg = f"transformers cannot build {ctx.params.arch}: {e} ({install_hint('transformers')})"
        raise MissingDependencyError(msg) from e
    missing = sorted(k for k in info.get("missing_keys", ()) if not _UNUSED_MISSING.fullmatch(k))
    unexpected = sorted(k for k in info.get("unexpected_keys", ()) if not _UNUSED_UNEXPECTED.fullmatch(k))
    shapes = [(k, str(list(a)), str(list(b))) for k, a, b in info.get("mismatched_keys", ())]
    if missing or unexpected or shapes:  # transformers only warns about these (and re-initialises reshaped tensors)
        what = f"{ctx.variant.ref} checkpoint"
        raise CheckpointMismatchError(what, mismatch_details(missing, unexpected, shapes))
    untie_to_checkpoint(net, sd)
    return net.float().eval().requires_grad_(requires_grad=False)


def resize(x: torch.Tensor, size: Sequence[int], *, pil: bool = False) -> torch.Tensor:
    """Bilinear resize with half-pixel centres, no-op at equal size.

    Default: OpenCV `INTER_LINEAR` (mmseg). `pil=True`: PIL `BILINEAR` (detectron2 `ResizeShortestEdge`, EoMT), which
    widens the filter when downscaling (torch `antialias`); upscaling is the same in both.
    """
    if tuple(x.shape[-2:]) == tuple(size):
        return x
    down = size[0] < x.shape[-2] or size[1] < x.shape[-1]
    return F.interpolate(x, tuple(size), mode="bilinear", align_corners=False, antialias=pil and down)


# measured: float32 elements per class chunk of `upsample_argmax` (256 MB; fp16 scores take twice the elements in the
# same bytes). The chunks are balanced (1024 x 2048, 150 fp16 classes: 3 x 50, not 2 x 64 + 22) and merged once at the
# end from per-chunk max values + uint8 indices: SegFormer-b0 1024 x 2048 6.83 ms / 262 MB transient vs 6.87 / 340 with
# unbalanced chunks and a running max, 2^25 7.12 / 174, 2^24 7.52 / 134 (each chunk ~0.15 ms more)
_ARGMAX_CHUNK = 1 << 26
# At high resolution, cap the CUDA resize at 128 MiB. SegFormer-B5 at 1024 x 2048 reduced peak allocation by 81 MiB
# with 0.33 ms added to the full portable call and identical labels.
_ARGMAX_CUDA_CHUNK = 1 << 25
_ARGMAX_CUDA_MIN_PIXELS = 1 << 20


def _fused(scores: torch.Tensor, sizes: Sequence[Sequence[int]]) -> bool:
    """`seg_up` covers the resize: fp16 / fp32 CUDA scores, one step, or two whose first does not shrink."""
    if len(sizes) > 1 and (scores.shape[-2] > sizes[0][0] or scores.shape[-1] > sizes[0][1]):
        note_fallback("seg_up", "a first resize step that shrinks")
        return False
    if not scores.is_cuda or scores.dtype not in {torch.float16, torch.float32} or len(sizes) not in {1, 2}:
        note_fallback("seg_up", f"{scores.dtype} {scores.device.type} scores, {len(sizes)} resize steps")
        return False
    return True


# measured: resize steps for which channels-last scores take the per-pixel argmax kernel (`up_argmax_p*`) instead of the
# tiled / rows ones (fp16, 150 classes, 1024 x 2048: one step 0.58-0.67 vs 0.89-1.03 ms; two steps from 128 x 256 via
# 512 x 1024 (SegFormer, mmseg) 1.29 vs 0.94 ms rows)
_PIX_ARGMAX = {1}


@functools.cache
def _prune(device: torch.device) -> bool:
    """Exact class pruning before the argmax (`up_prune_*`): integrated GPUs, where the full pass is ALU-bound.

    measured: Orin, SegFormer-b0 150 fp16 classes 128 x 228 -> 512 x 910 -> 720 x 1280: 2.37 vs 11.0 ms.
    """
    return torch.cuda.get_device_properties(device).is_integrated


# measured: output pixels per source pixel below which the pruning loses (Orin Nano, 150 fp16 classes, same labels).
# The pruning pass costs per source cell and pays off with peaked scores: SegFormer-b0 logits end to end 480 x 640 (14x)
# 21.4 vs 27.0 ms without it, 720 x 1280 (32x) and 1080 x 1920 (71x) equal; EoMT-L's summed query probabilities
# (flat, many near-equal classes) at its own 4x (512 x 1024 -> 1024 x 2048) 91.9 vs 20.2 ms, pooled to 16x 23.7 vs
# 17.4, to 64x 6.7 vs 15.2 ms
_PRUNE_MIN_UPSCALE = 8


def _launch(scores: torch.Tensor, sizes: Sequence[Sequence[int]], *, argmax: bool) -> torch.Tensor:
    from fastforks.kernels import seg_up  # noqa: PLC0415 - kernels backend only

    b, c, h, w = scores.shape
    if len(sizes) > 1 and tuple(sizes[0]) == tuple(sizes[1]):  # an identity second step: one step, the same values
        sizes = sizes[1:]
    (m, n), (oh, ow) = sizes[0], sizes[-1]
    shape = (b, oh, ow) if argmax else (b, c, oh, ow)
    out = torch.empty(shape, device=scores.device, dtype=torch.int64 if argmax else torch.float32)
    dt = "h" if scores.dtype == torch.float16 else "f"
    args = (scores, out, b, c, h, w, m, n, oh, ow, len(sizes), *scores.stride())
    sb, _, sy, sx = scores.stride()
    pairs = scores.stride(1) == 1 and (sb | sy | sx) % 2 == 0 and scores.data_ptr() % (2 * scores.element_size()) == 0
    prune = argmax and c > seg_up.PRUNE_K and oh * ow >= _PRUNE_MIN_UPSCALE * h * w and _prune(scores.device)
    lib = seg_up.load(scores.device)
    if prune and {"up_prune_" + dt, "up_argmax_c" + dt} <= lib.symbols:  # candidates per source cell, then their argmax
        cand = torch.empty((b * h * w, seg_up.PRUNE_K + 1), device=scores.device, dtype=torch.int16)
        lib.launch(
            "up_prune_" + dt, *kernels.linear(b * h * w * 32), scores, cand, b, c, h, w, len(sizes), *scores.stride()
        )
        lib.launch("up_argmax_c" + dt, *kernels.linear(b * oh * ow), scores, out, cand, *args[2:])
        return out
    if not argmax:  # one thread per pixel
        grid = kernels.linear(b * oh * ow)
        name = "up_" + dt
    elif pairs and len(sizes) in _PIX_ARGMAX:  # channels-last: one thread per pixel, class pairs from global memory
        grid = kernels.linear(b * oh * ow)
        name = "up_argmax_p" + dt
    elif len(sizes) > 1:  # two real steps: one 128-thread block per 128 x 8 tile
        grid = kernels.linear(b * -(-oh // 8) * -(-ow // 128) * 128, 128)
        name = "up_argmax_r" + dt
    else:  # one 256-thread block per 32 x 8 output tile (seg_up.cu)
        grid = kernels.linear(b * -(-oh // 8) * -(-ow // 32) * 256)
        name = "up_argmax_" + dt
    lib.launch(name, *grid, *args)
    return out


def _on_mlx() -> bool:
    """An `mlx_wrap.port` runner is computing: the resize and argmax of the logits run on MLX (`mlx_seg`)."""
    wrap = sys.modules.get("fastforks.shared.mlx_wrap")
    return wrap is not None and wrap.POST_ON_MLX.get()


def upsample(scores: torch.Tensor, sizes: Sequence[Sequence[int]], *, fused: bool = False) -> torch.Tensor:
    """`scores` resized through `sizes` (the first step `F.interpolate`, the later ones `resize`).

    Args:
        scores: Low-resolution logits `[B, C, h, w]` (any strides).
        sizes: The resize steps, the last one the output size `(H, W)`.
        fused: Kernels backends: the `seg_up` kernel, float32 math in one pass; `upsample_argmax(..., fused=True)` is
            its argmax up to near-ties (see `upsample_argmax`).

    Returns:
        Logits `[B, C, H, W]` (float32 if fused, else in the dtype of `scores`).
    """
    if fused and _fused(scores, sizes):
        return _launch(scores, sizes, argmax=False)
    y = F.interpolate(scores, tuple(sizes[0]), mode="bilinear", align_corners=False)
    for size in sizes[1:]:
        y = resize(y, size)
    return y


def upsample_argmax(scores: torch.Tensor, sizes: Sequence[Sequence[int]], *, fused: bool = False) -> torch.Tensor:
    """Per-pixel argmax of `scores` resized through `sizes`, without the full-resolution scores.

    The argmax of the resized `scores` up to near-ties: a pixel whose two best classes differ by about the rounding of
    the resize (a few ulp of its dtype; the fused kernel: of float32) may take either. Bilinear resizing treats every
    class on its own, so class chunks resize to the same values; exact ties keep the first index and NaN wins, as
    `argmax`. At most `_ARGMAX_CHUNK` float32-sized resized elements are alive (plus the per-chunk max values and
    indices). Plain PyTorch ops; the first step always resamples (`F.interpolate`, also at equal size), the later ones
    are `resize` (no-op at equal size).

    Args:
        scores: Low-resolution logits `[B, C, h, w]` (the resize runs in their dtype; NCHW-contiguous resizes 1.6x
            faster than channels-last).
        sizes: The `resize` steps, the last one the output size `(H, W)`.
        fused: Kernels backends: the `seg_up` kernel (one pass, no resized scores at all), the argmax of
            `upsample(scores, sizes, fused=True)` up to near-ties.

    Returns:
        Labels `[B, H, W]` int64.
    """
    return _argmax(scores, sizes, fused=fused)


# under `Model.compile()` eager: Inductor fuses each resize into the class max, 3x slower (segformer, 2026-11-06)
@eager_in_compile
def _argmax(scores: torch.Tensor, sizes: Sequence[Sequence[int]], *, fused: bool) -> torch.Tensor:
    if _on_mlx():
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - MLX runners only

        return mlx_seg.upsample_argmax(scores, sizes)
    if fused and _fused(scores, sizes):
        return _launch(scores, sizes, argmax=True)
    b, c = scores.shape[:2]
    pixels = b * max(int(h) * int(w) for h, w in sizes)
    budget = _ARGMAX_CHUNK
    if scores.is_cuda and pixels >= _ARGMAX_CUDA_MIN_PIXELS:
        budget = min(budget, _ARGMAX_CUDA_CHUNK)
    step = max(1, budget * 4 // (scores.element_size() * pixels))
    step = -(-c // -(-c // step))  # the same chunk count, balanced
    vals, idx = [], []
    for c0 in range(0, c, step):
        y = F.interpolate(scores[:, c0 : c0 + step], tuple(sizes[0]), mode="bilinear", align_corners=False)
        for size in sizes[1:]:
            y = resize(y, size)
        if step >= c:
            return y.argmax(1)
        v, i = y.max(1)
        del y
        vals.append(v)
        idx.append(i.to(torch.uint8 if step <= torch.iinfo(torch.uint8).max + 1 else torch.int32))
        del i
    k = torch.stack(vals).argmax(0)  # the first chunk with the largest max (NaN wins), as `argmax`
    return (k * step).add_(torch.stack(idx).gather(0, k[None])[0])


def pad_bottom_right(x: torch.Tensor, multiple: int) -> torch.Tensor:
    """Zero-pad height and width up to multiples of `multiple` (below and on the right, as detectron2 batching)."""
    ph, pw = (-x.shape[-2]) % multiple, (-x.shape[-1]) % multiple
    return F.pad(x, (0, pw, 0, ph)) if ph or pw else x


def slide(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    crop: Sequence[int],
    stride: Sequence[int],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """The mmseg `slide_inference`: logits of overlapping `crop` windows (at `stride`) averaged, at `x`'s size.

    `fn` maps a crop `[B, 3, h, w]` to logits `[B, C, h, w]` at the crop's size. Windows are batched per row; the
    sums and the result are in `dtype`. One window covering `x` returns `fn(x)` itself (its average; no sum buffers).
    """
    (ch, cw), (sh, sw) = crop, stride
    b, _, h, w = x.shape
    rows = max(h - ch + sh - 1, 0) // sh + 1
    cols = max(w - cw + sw - 1, 0) // sw + 1
    if rows == cols == 1:
        return fn(x).to(dtype)
    out: torch.Tensor | None = None
    count = torch.zeros((1, 1, h, w), device=x.device, dtype=dtype)
    for i in range(rows):
        boxes = []
        for j in range(cols):
            y1, x1 = i * sh, j * sw
            y2, x2 = min(y1 + ch, h), min(x1 + cw, w)
            boxes.append((max(y2 - ch, 0), y2, max(x2 - cw, 0), x2))
        crops = torch.cat([x[:, :, y1:y2, x1:x2] for y1, y2, x1, x2 in boxes]) if len(boxes) > 1 else None
        if crops is not None and len({(y2 - y1, x2 - x1) for y1, y2, x1, x2 in boxes}) == 1:
            logits = fn(crops).to(dtype).split(b)
        else:
            logits = [fn(x[:, :, y1:y2, x1:x2]).to(dtype) for y1, y2, x1, x2 in boxes]
        for (y1, y2, x1, x2), s in zip(boxes, logits, strict=True):
            if out is None:
                out = torch.zeros((b, s.shape[1], h, w), device=x.device, dtype=dtype)
            out[:, :, y1:y2, x1:x2] += s
            count[:, :, y1:y2, x1:x2] += 1
            del s
        # Split views keep the whole row's logits alive until their last reference is gone.
        del logits, crops
    assert out is not None  # noqa: S101 - at least one window
    if out.is_floating_point() and not out.requires_grad:
        return out.div_(count)  # the privately accumulated logits can hold their own average
    return out / count


def class_probs(class_logits: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Class probabilities `[B, Q, C]` without the void class (float32 softmax, then `dtype`).

    On CUDA (eager) the rows sit `C` rounded up to 8 apart: the class projection then takes the 16-byte aligned GEMM
    kernels (bit-identical, -20 % at 150 classes; kgap_trt/ofm_cls).
    """
    probs = class_logits.float().softmax(-1)[..., :-1]
    c = probs.shape[-1]
    if not probs.is_cuda or c % 8 == 0 or torch.compiler.is_compiling() or torch.jit.is_tracing() or in_onnx_export():
        return probs.to(dtype)
    out = probs.new_zeros((*probs.shape[:-1], c + -c % 8), dtype=dtype)[..., :c]
    return out.copy_(probs)


def mask_semantic(
    mask_logits: torch.Tensor,
    class_logits: torch.Tensor,
    dtype: torch.dtype | None = torch.float32,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Semantic logits `[B, C, h, w]` from mask logits `[B, Q, h, w]` and class logits `[B, Q, C + 1]`.

    The product runs in the dtype of `mask_logits`; the result is in `dtype` (`None`: that dtype, no copy).
    With `inplace=True`, the activation replaces the supplied mask logits.
    """
    probs = class_probs(class_logits, mask_logits.dtype)
    masks = mask_logits.sigmoid_() if inplace else mask_logits.sigmoid()
    out = torch.einsum("bqc,bqhw->bchw", probs, masks)
    return out if dtype is None else out.to(dtype)


def fused_semantic(  # noqa: PLR0913, PLR0917 - the masks, their classes and the three sizes
    masks: torch.Tensor,
    probs: torch.Tensor,
    mid: tuple[int, int],
    crop: tuple[int, int],
    size: tuple[int, int],
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Kernels backends: `sum_q probs[q] * sigmoid(resize(resize(masks, mid)[..., :crop], size))` in one kernel.

    The `mask_up` library forms the scores per output tile: both resizes and the sigmoid bit-identical to PyTorch, the
    class sums in fp32, no image-size masks. `masks` `[1, Q, h, w]` and `probs` (`class_probs`) `[1, Q, C]` in fp16.

    Returns:
        `out`: new fp16 scores `[1, C, H, W]` by default, or a given int64 `[H, W]` for their argmax. None where the
        kernel does not apply (autograd, compiling, a problem beyond its limits): take the PyTorch path.
    """
    if not masks.is_cuda or torch.is_grad_enabled() or torch.compiler.is_compiling():
        return None
    from fastforks.kernels import mask_up  # noqa: PLC0415 - kernels runners only

    masks = masks.contiguous()
    if probs.dtype != torch.float16 or not mask_up.classify_supported(masks, probs.shape[2], mid, crop, size):
        return None
    if out is None:
        out = masks.new_empty((1, probs.shape[2], *size))
    mask_up.classify(masks, probs, mid, crop, size, out)
    return out
