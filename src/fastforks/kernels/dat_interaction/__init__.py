"""DAT: the two gated features fused into the projection's input; the rectangle-window attention in one pass.

`overlap_attention`: HAT's overlapping cross-attention (keys / values from a larger window) by the same kernel.
`pixel_shuffle`: the Swin super-resolution upsamplers' bias add and shuffle in one pass.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "interaction": "pppppiilllllll",
    "win_heads16": "pppllllllliiiiiiiiifiiii",
    "win_heads32": "pppllllllliiiiiiiiifiiii",
    "win_heads16v": "pppllllllliiiiiiiiifiiii",
    "win_heads32v": "pppllllllliiiiiiiiifiiii",
    "overlap_heads32v": "pppllllllliiiiiiifi",
    "shuffle_bias2": "pppiil",
    "shuffle_bias3": "pppiil",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def interaction(
    channel_features: torch.Tensor,
    spatial_features: torch.Tensor,
    channel_logits: torch.Tensor,
    spatial_logits: torch.Tensor,
) -> torch.Tensor:
    """Combine BNC features under per-channel and per-pixel sigmoid gates."""
    b, n, c = channel_features.shape
    if spatial_features.shape != (b, n, c) or channel_logits.shape != (b, 1, c) or spatial_logits.shape != (b, n, 1):
        msg = "Expected BNC features with B1C channel gates and BN1 spatial gates"
        raise ValueError(msg)
    tensors = (channel_features, spatial_features, channel_logits, spatial_logits)
    if any(t.dtype != torch.float16 or t.device != channel_features.device for t in tensors):
        msg = "DAT interactions require fp16 tensors on the same device"
        raise ValueError(msg)
    out = channel_features.new_empty((b, n, c))
    load(out.device).launch(
        "interaction",
        *linear(out.numel()),
        channel_features,
        spatial_features,
        channel_logits.sigmoid().contiguous(),
        spatial_logits.sigmoid().contiguous(),
        out,
        n,
        c,
        *channel_features.stride(),
        *spatial_features.stride(),
        out.numel(),
    )
    return out


def window_attention(  # noqa: PLR0913, PLR0917 - the window geometry
    qkv: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    window: tuple[int, int],
    shift: tuple[int, int],
    scale: float,
    *,
    band: tuple[int, int] | None = None,
) -> None:
    """DAT's window attention of `roll(qkv, -shift)` rolled back by `shift`, written into `out`.

    `qkv` `[3, B, H, W, C]` and `out` `[B, H, W, C]` are float16 views (any strides, channels dense) with `H`, `W`
    multiples of the window `(hs, ws)`; `table` `[heads, (2 hs - 1) (2 ws - 1)]` float32 is the position bias by
    relative offset `(qi - ki + hs - 1) (2 ws - 1) + qj - kj + ws - 1`. Scores `q k^T scale + bias`, with upstream's
    -100 between the zones of the last window row / column when shifted (`Adaptive_Spatial_Attention.calculate_mask`).

    `band` `(image height, first window row)`: `qkv` and `out` hold only `H` rows of a taller image, the window rows
    `first .. first + H / hs - 1` of the rolled grid, starting at image row `(first hs + shift[0]) mod height`.
    """
    _, b, h, w, c = qkv.shape
    hs, ws = window
    heads, n = table.shape[0], hs * ws
    d = c // heads
    hp, r0 = band if band is not None else (h, 0)
    if (
        hp % hs
        or not 0 <= r0 <= hp // hs - h // hs  # the band's window rows inside the image's
        or qkv.dtype != torch.float16
        or out.dtype != torch.float16
        or table.dtype != torch.float32
        or not table.is_contiguous()
        or table.shape != (heads, (2 * hs - 1) * (2 * ws - 1))
        or out.shape != (b, h, w, c)
        or c != heads * d
        or d % 2
        or d > 32  # noqa: PLR2004 - the largest shared-memory head
        or n % 64
        or n > 256  # noqa: PLR2004 - one window per block
        or ws % 8
        or h % hs
        or w % ws
        or not 0 <= shift[0] < hs
        or not 0 <= shift[1] < ws
        or qkv.stride(-1) != 1
        or out.stride(-1) != 1
        or any(s % 2 for s in (*qkv.stride()[:-1], *out.stride()[:-1]))  # half2 loads / stores
        or qkv.data_ptr() % 4
        or out.data_ptr() % 4
        or len({qkv.device, out.device, table.device}) != 1
    ):
        msg = "Expected float16 [3, B, H, W, C] / [B, H, W, C] views, a float32 table and a supported window"
        raise ValueError(msg)
    dd = 16 if d <= 16 else 32  # noqa: PLR2004 - the zero-padded head size
    wide = d % 8 == 0 and qkv.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in qkv.stride()[:4])  # 16-byte K / V loads
    gh, gw, ghb = hp // hs, w // ws, h // hs
    load(out.device).launch(
        f"win_heads{dd}{'v' if wide else ''}",
        (b * ghb * gw * heads, 1, 1),
        (32 * min(8, n // 16), 1, 1),  # a warp per 16 queries
        qkv,
        out,
        table,
        *qkv.stride()[:4],
        *out.stride()[:3],
        d,
        hs,
        ws,
        hp,  # the image's height (the buffers hold `h` rows of it with a band)
        w,
        gh,
        gw,
        *shift,
        float(scale),
        heads,
        r0,
        ghb,
        (r0 * hs + shift[0]) % hp if band is not None else 0,
        smem=2 * n * (dd + 8) * 2 + table.shape[1] * 4,  # K, V and the table
    )


def overlap_supported(d: int, window: int, overlap: int) -> bool:
    """Whether `overlap_attention` covers head size `d`, `window`² queries and `overlap`² keys (99 KB shared memory)."""
    return (
        d % 8 == 0
        and 0 < d <= 32  # noqa: PLR2004 - the largest shared-memory head
        and window in {8, 16}
        and window <= overlap <= 24  # noqa: PLR2004 - K, V and the table in shared memory
        and overlap % 8 == 0
    )


def overlap_attention(  # noqa: PLR0913, PLR0917 - the window geometry
    qkv: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    window: int,
    overlap: int,
    scale: float,
    *,
    first: int = 0,
) -> None:
    """HAT's overlapping cross-attention: each `window`² query window over the `overlap`² keys and values around it.

    `qkv` `[3, B, Hk, W, C]` and `out` `[B, H, W, C]` are float16 views (channels dense, 16-byte aligned base and
    strides) with `H`, `W` multiples of `window`; `out` row 0 is `qkv` row `first`. Keys and values outside `qkv` are
    zero (upstream's zero-padded `nn.Unfold`), with their position bias in the softmax: a stripe of a taller image
    needs its `(overlap - window) / 2` neighbor rows. `table` `[heads, (window + overlap - 1)²]` float32 by offset
    `(qi - ki + overlap - 1) (window + overlap - 1) + qj - kj + overlap - 1`.
    """
    _, b, hk, w, c = qkv.shape
    h, heads = out.shape[1], table.shape[0]
    d = c // heads
    if (
        qkv.dtype != torch.float16
        or out.dtype != torch.float16
        or table.dtype != torch.float32
        or not table.is_contiguous()
        or table.shape != (heads, (window + overlap - 1) ** 2)
        or out.shape != (b, h, w, c)
        or c != heads * d
        or not overlap_supported(d, window, overlap)
        or h % window
        or w % window
        or not 0 <= first <= hk - h
        or qkv.stride(-1) != 1
        or out.stride(-1) != 1
        or any(s % 8 for s in qkv.stride()[:-1])
        or any(s % 2 for s in out.stride()[:-1])
        or qkv.data_ptr() % 16
        or out.data_ptr() % 4
        or len({qkv.device, out.device, table.device}) != 1
    ):
        msg = "Expected aligned float16 [3, B, Hk, W, C] / [B, H, W, C] views, a float32 table and a supported window"
        raise ValueError(msg)
    load(out.device).launch(
        "overlap_heads32v",
        (b * (h // window) * (w // window) * heads, 1, 1),
        (2 * window**2, 1, 1),  # a warp per 16 queries (HAT 512 x 512: 3.57 ms, 256 threads 3.78, 128 5.10)
        qkv,
        out,
        table,
        *qkv.stride()[:4],
        *out.stride()[:3],
        d,
        window,
        overlap,
        h,
        w,
        hk,
        first,
        float(scale),
        heads,
        smem=2 * overlap**2 * (32 + 8) * 2 + table.shape[1] * 4,  # K, V and the table
    )


def pixel_shuffle(x: torch.Tensor, scale: int, bias: torch.Tensor | None = None) -> torch.Tensor:
    """`nn.PixelShuffle(scale)(x + bias)` of a channels-last fp16 map in one pass, the result channels-last."""
    n, k, h, w = x.shape
    c = k // scale**2
    if (
        scale not in {2, 3}
        or k != c * scale**2
        or c % 8
        or x.dtype != torch.float16
        or not x.is_contiguous(memory_format=torch.channels_last)
        or x.data_ptr() % 16
        or (
            bias is not None
            and (
                bias.shape != (k,)
                or bias.dtype != x.dtype
                or bias.device != x.device
                or not bias.is_contiguous()
                or bias.data_ptr() % 16
            )
        )
    ):
        msg = "Expected a channels-last fp16 map of 8n * scale² channels (scale 2 or 3) and its aligned bias"
        raise ValueError(msg)
    y = torch.empty((n, c, h * scale, w * scale), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    count = n * h * w * (c // 8)
    load(x.device).launch(f"shuffle_bias{scale}", *linear(count), x, y, bias, w, c, count)
    return y
