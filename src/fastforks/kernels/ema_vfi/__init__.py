"""EMA-VFI's glue around its convolutions, one pass each (`ema_vfi.cu`).

The inter-frame window attention, the flow heads' inputs, the flow update with the warp of both frames, the first U-Net
input and the final blend. Maps are channels-last: features float16, frames, flow and mask float32.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch

from fastforks._core.kernels import cubin_library, linear

if TYPE_CHECKING:
    from collections.abc import Sequence

WINDOW, HEAD_DIM, DEPTH = 7, 32, 4  # of the attention; the most motion maps of a head
SIGNATURES = dict.fromkeys(("attention_w7_8", "attention_w7_16"), "p" * 6 + "iiiif")
SIGNATURES |= {"head_input": "p" * 13 + "i" * 8, "flow_step": "p" * 7 + "i" * 5}
SIGNATURES |= {"refine_input": "p" * 8 + "i" * 4, "blend": "p" * 5 + "i" * 4}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_CL = torch.channels_last


class Flow(NamedTuple):
    """The state between the flow heads: float32 channels-last maps at full size."""

    flow: torch.Tensor  # [N, 4, H, W] in pixels, to the first and to the second frame
    mask: torch.Tensor  # [N, 1, H, W] logits of the first frame's weight
    warped0: torch.Tensor  # [N, 3, H, W]
    warped1: torch.Tensor


def _check(what: str, dtype: torch.dtype, **maps: tuple[torch.Tensor, tuple[int, ...]]) -> None:
    """Raise unless every map is a packed (4-D: channels-last) CUDA tensor of `dtype` and its shape at 16 bytes."""
    for name, (t, shape) in maps.items():
        packed = t.is_contiguous(memory_format=_CL) if t.ndim == 4 else t.is_contiguous()  # noqa: PLR2004
        if t.shape != shape or t.dtype != dtype or not t.is_cuda or not packed or t.data_ptr() % 16:
            msg = f"ema_vfi.{what}: {name} must be packed {dtype} {shape} on CUDA, got {tuple(t.shape)} {t.dtype}"
            raise ValueError(msg)


def _half(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.float16, device=device, memory_format=_CL)


def _pixels(device: torch.device, name: str, size: tuple[int, int, int], *args: torch.Tensor | int) -> None:
    n, h, w = size
    load(device).launch(name, (-(-w // 64), -(-h // 4), min(n, 65535)), (64, 4, 1), *args)


def attention(  # noqa: PLR0913, PLR0917 - three projections, the padding's and the geometry
    q: torch.Tensor, kv: torch.Tensor, cor: torch.Tensor, pad: torch.Tensor, size: tuple[int, int], shift: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """`InterFrameAttention` of 7 x 7 windows between its projections, all in image order.

    Args:
        q: `[2N, H * W, C]`, heads of 32 channels; the first frames, then the second ones.
        kv: `[2N, H * W, 2C]`: each frame's keys, then its values, which the other frame attends to.
        cor: `[H * W, M]`, the embedded positions, 8 or 16 channels per head.
        pad: `[3C + M]`, a padding token's q, k, v and position.
        size: `(H, W)`, padded to whole windows with the map in the centre.
        shift: Of the windows.

    Returns:
        `softmax(q k^T / sqrt(32) + mask) v` `[2N, H * W, C]` and the same of `cor`, less `cor`, `[2N, H * W, M]`.
    """
    (n, tokens, c), m, (h, w) = q.shape, cor.shape[-1], size
    heads = c // HEAD_DIM
    each = m // max(heads, 1)
    _check(
        "attention",
        torch.float16,
        q=(q, (n, h * w, heads * HEAD_DIM)),
        kv=(kv, (n, h * w, 2 * c)),
        cor=(cor, (h * w, heads * each)),
        pad=(pad, (3 * c + m,)),
    )
    if n % 2 or not tokens or each not in {8, 16} or not 0 <= shift < WINDOW:
        msg = f"ema_vfi.attention: {n} frames, {each} position channels per head, shift {shift}"
        raise ValueError(msg)
    out, motion = torch.empty_like(q), q.new_empty(n, tokens, m)
    grid = heads, n * -(-h // WINDOW) * -(-w // WINDOW), 1
    maps = q, kv, cor, pad, out, motion
    load(q.device).launch(f"attention_w7_{each}", grid, (128, 1, 1), *maps, n, h, w, shift, HEAD_DIM**-0.5)
    return out, motion


def head_input(  # noqa: PLR0913, PLR0917 - the features, the time, the images and the head's geometry
    motions: Sequence[torch.Tensor],
    features: torch.Tensor,
    time: torch.Tensor,
    frames: tuple[torch.Tensor, torch.Tensor],
    state: Flow | None,
    scale: int,
) -> torch.Tensor:
    """The input of a flow head for maps at 1 / `scale`, `[N, 8 i, 4h, 4w]` with zeros at the end.

    `motions`: up to 4 token maps `[2N, h * w, M]`; `features`: `[2N, C, h, w]`; `time`: float32 `[N, 1, 1, 1]`. As
    upstream's `Head` makes it: `cat(t * motion0, (1 - t) * motion1, features0, features1)` shuffled up by 4, then the
    frames, the warped frames, the mask and the flow (in the head's pixels) resized to that size.
    """
    n2, c, h, w = features.shape
    n, m, full = n2 // 2, motions[0].shape[-1], (h * scale, w * scale)
    shift = scale.bit_length() - 3
    each = {f"motion{i}": (t, (n2, h * w, m)) for i, t in enumerate(motions)}
    _check("head_input", torch.float16, features=(features, (2 * n, c, h, w)), **each)
    _check("head_input", torch.float32, first=(frames[0], (n, 3, *full)), second=(frames[1], (n, 3, *full)))
    if (
        len(motions) > DEPTH
        or scale != 4 << max(shift, 0)
        or m % 16
        or c % 128
        or m * len(motions) % 128
        or time.shape != (n, 1, 1, 1)
        or time.dtype != torch.float32
    ):
        msg = f"ema_vfi.head_input: {len(motions)} motion maps of {m} channels, features of {c}, scale {scale}"
        raise ValueError(msg)
    channels = (m * len(motions) + c) // 8 + (6 if state is None else 17)
    out = _half((n, channels + -channels % 8, 4 * h, 4 * w), features.device)
    flow, mask, *warped = (None,) * 4 if state is None else state
    maps = *motions, *(None,) * (DEPTH - len(motions)), features, time.contiguous(), *frames, *warped, mask, flow, out
    packs = out.shape[1] // 8
    grid = linear(out.numel() // 8)
    load(out.device).launch("head_input", *grid, *maps, n, h, w, m, len(motions), c, packs, shift)
    return out


def flow_step(update: torch.Tensor, frames: tuple[torch.Tensor, torch.Tensor], state: Flow | None) -> Flow:
    """Add a head's output (float16 `[N, 8, h, w]`: flow, mask, 3 unused) to `state`, in place, and warp both frames."""
    (n, _, h, w), (height, width) = update.shape, frames[0].shape[2:]
    factor = height // h
    _check("flow_step", torch.float16, update=(update, (n, 8, h, w)))
    shape = n, 3, h * factor, w * factor
    _check("flow_step", torch.float32, first=(frames[0], shape), second=(frames[1], shape))
    if factor & (factor - 1):
        msg = f"ema_vfi.flow_step: {factor} is not a power of two"
        raise ValueError(msg)
    new = state or Flow(
        *(torch.empty((n, c, height, width), device=update.device, memory_format=_CL) for c in (4, 1, 3, 3))
    )
    args = n, h, w, factor.bit_length() - 1, int(state is not None)
    maps = new.flow, new.mask, new.warped0, new.warped1
    _pixels(update.device, "flow_step", (n, height, width), update, *frames, *maps, *args)
    return new


REFINE_PAD = 15  # zero channels between the mask and the flow in `refine_input`


def refine_input(frames: tuple[torch.Tensor, torch.Tensor], state: Flow, features: torch.Tensor) -> torch.Tensor:
    """The U-Net's first input `[N, 32 + 2C, H, W]`: frames, warped frames, mask, `REFINE_PAD` zeros, flow, features.

    `features`: float16 `[2N, C, H, W]`, C a multiple of 8, warped by the flow.
    """
    n2, c, h, w = features.shape
    n = n2 // 2
    _check("refine_input", torch.float16, features=(features, (2 * n, c - c % 8, h, w)))
    images = {f"image{i}": (t, (n, 3, h, w)) for i, t in enumerate((*frames, state.warped0, state.warped1))}
    _check("refine_input", torch.float32, mask=(state.mask, (n, 1, h, w)), flow=(state.flow, (n, 4, h, w)), **images)
    out = _half((n, 32 + 2 * c, h, w), features.device)
    maps = *frames, state.warped0, state.warped1, state.mask, state.flow, features, out
    _pixels(out.device, "refine_input", (n, h, w), *maps, n, h, w, c)
    return out


def blend(residual: torch.Tensor, state: Flow) -> torch.Tensor:
    """The float32 frame `[N, 3, H, W]` from the U-Net's output (before its sigmoid), the warped frames and the mask."""
    n, _, h, w = residual.shape
    if residual.dtype != torch.float16 or residual.stride(1) != 1 or residual.stride(2) != w * residual.stride(3):
        msg = "ema_vfi.blend: the residual must be a channels-last float16 map"
        raise ValueError(msg)
    warped = {"warped0": (state.warped0, (n, 3, h, w)), "warped1": (state.warped1, (n, 3, h, w))}
    _check("blend", torch.float32, mask=(state.mask, (n, 1, h, w)), **warped)
    out = state.mask.new_empty(n, 3, h, w)
    maps = residual, state.mask, state.warped0, state.warped1, out
    _pixels(out.device, "blend", (n, h, w), *maps, n, h, w, residual.stride(3))
    return out
