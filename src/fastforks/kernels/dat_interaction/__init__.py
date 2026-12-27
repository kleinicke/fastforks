"""DAT: the two gated features fused into the projection's input; the rectangle-window attention in one pass.

`overlap_attention`: HAT's overlapping cross-attention (keys / values from a larger window) by the same kernel.
`pixel_shuffle`: the shuffle of the Swin super-resolution upsamplers without layout copies.
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear, shared_memory

SIGNATURES = {
    "interaction": "pppppiilllllll",
    "interaction8": "pppppiilllli",
    "win_heads16": "pppllllllliiiiiiiiifiiii",
    "win_heads32": "pppllllllliiiiiiiiifiiii",
    "win_heads16v": "pppllllllliiiiiiiiifiiii",
    "win_heads32v": "pppllllllliiiiiiiiifiiii",
    "cos_heads16v": "pppllllllliiiiiiiiifiiiip",
    "cos_heads32v": "pppllllllliiiiiiiiifiiiip",
    "overlap_heads32v": "pppllllllliiiiiiifi",
    "shuffle2": "ppiil",
    "shuffle3": "ppiil",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
COSINE_HEADS = (16, 32)  # head sizes of `window_attention(cosine=)`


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
    gates = channel_logits.sigmoid().contiguous(), spatial_logits.sigmoid().contiguous()
    (cb, cn, cc), (sb, sn, sc) = channel_features.stride(), spatial_features.stride()
    lib, packs = load(out.device), b * n * -(-c // 8)
    aligned = channel_features.data_ptr() % 8 == spatial_features.data_ptr() % 8 == 0
    if cc == sc == 1 and aligned and not any(s % 4 for s in (c, cb, cn, sb, sn)) and packs < 2**31:  # 8 at a time
        sizes = n, c, cb, cn, sb, sn, packs
        lib.launch("interaction8", *linear(packs), channel_features, spatial_features, *gates, out, *sizes)
    else:
        sizes = n, c, cb, cn, cc, sb, sn, sc, out.numel()
        lib.launch("interaction", *linear(out.numel()), channel_features, spatial_features, *gates, out, *sizes)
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
    cosine: torch.Tensor | None = None,
) -> None:
    """DAT's window attention of `roll(qkv, -shift)` rolled back by `shift`, written into `out`.

    `qkv` `[3, B, H, W, C]` and `out` `[B, H, W, C]` are float16 views (any strides, channels dense) with `H`, `W`
    multiples of the window `(hs, ws)`; `table` `[heads, (2 hs - 1) (2 ws - 1)]` float32 is the position bias by
    relative offset `(qi - ki + hs - 1) (2 ws - 1) + qj - kj + ws - 1`. Scores `q k^T scale + bias`, with upstream's
    -100 between the zones of the last window row / column when shifted (`Adaptive_Spatial_Attention.calculate_mask`).

    `band` `(image height, first window row)`: `qkv` and `out` hold only `H` rows of a taller image, the window rows
    `first .. first + H / hs - 1` of the rolled grid, starting at image row `(first hs + shift[0]) mod height`.

    `cosine` (fp16 `[heads]`; a head size of 16 to 32 in 16-byte aligned rows): Swin V2's cosine attention, q and k over
    their L2 norms (rounded to fp16) and q times its head's factor.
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
    if cosine is not None and not (
        wide
        and d in COSINE_HEADS
        and cosine.dtype == torch.float16
        and cosine.shape == (heads,)
        and cosine.is_contiguous()
    ):
        msg = f"Cosine attention needs a head size in {COSINE_HEADS}, 16-byte aligned rows and [heads] fp16 factors"
        raise ValueError(msg)
    gh, gw, ghb = hp // hs, w // ws, h // hs
    amd = torch.version.hip and wide and cosine is None  # `interaction.hip.cu`: 32 queries a wave
    load(out.device).launch(
        f"win_heads{dd}{'v' if wide else ''}" if cosine is None else f"cos_heads{dd}v",
        (b * ghb * gw * heads, 1, 1),
        (n if amd else 32 * min(8, n // 16), 1, 1),  # a warp per 16 queries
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
        *(() if cosine is None else (cosine,)),
        # K, V, table, q factors
        smem=(0 if amd else 2 * n * (dd + 8) * 2) + table.shape[1] * 4 + (0 if cosine is None else n * 4),
    )


def _overlap_smem(window: int, overlap: int) -> int:
    rows = 0 if torch.version.hip else 2 * overlap**2 * (32 + 8) * 2  # K and V
    return rows + (window + overlap - 1) ** 2 * 4  # and the table


def overlap_supported(d: int, window: int, overlap: int, device: torch.device) -> bool:
    """Whether `overlap_attention` covers head size `d`, `window`² queries and `overlap`² keys on `device`."""
    return (
        d % 8 == 0
        and 0 < d <= 32  # noqa: PLR2004 - the largest shared-memory head
        and window in {8, 16}
        and window <= overlap <= 24  # noqa: PLR2004 - the kernel's largest table
        and overlap % 8 == 0
        and _overlap_smem(window, overlap) <= shared_memory(device)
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
        or not overlap_supported(d, window, overlap, qkv.device)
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
        (
            (1 if torch.version.hip else 2) * window**2,
            1,
            1,
        ),  # a warp per 16 queries (HAT 512 x 512: 3.57 ms, 256 threads 3.78, 128 5.10)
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
        smem=_overlap_smem(window, overlap),
    )


def pixel_shuffle(x: torch.Tensor, scale: int) -> torch.Tensor:
    """`nn.PixelShuffle(scale)(x)` of a channels-last fp16 map in one pass, the result channels-last."""
    n, k, h, w = x.shape
    c = k // scale**2
    if (
        scale not in {2, 3}
        or k != c * scale**2
        or c % 8
        or x.dtype != torch.float16
        or not x.is_contiguous(memory_format=torch.channels_last)
        or x.data_ptr() % 16
    ):
        msg = "Expected a channels-last fp16 map of 8n * scale² channels (scale 2 or 3)"
        raise ValueError(msg)
    y = torch.empty((n, c, h * scale, w * scale), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    count = n * h * w * (c // 8)
    load(x.device).launch(f"shuffle{scale}", *linear(count), x, y, w, c, count)
    return y
