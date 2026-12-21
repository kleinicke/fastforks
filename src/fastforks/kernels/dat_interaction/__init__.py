"""DAT: the two gated features fused into the projection's input; the rectangle-window attention in one pass."""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "interaction": "pppppiilllllll",
    "win_heads16": "pppllllllliiiiiiiiifi",
    "win_heads32": "pppllllllliiiiiiiiifi",
    "win_heads16v": "pppllllllliiiiiiiiifi",
    "win_heads32v": "pppllllllliiiiiiiiifi",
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
) -> None:
    """DAT's window attention of `roll(qkv, -shift)` rolled back by `shift`, written into `out`.

    `qkv` `[3, B, H, W, C]` and `out` `[B, H, W, C]` are float16 views (any strides, channels dense) with `H`, `W`
    multiples of the window `(hs, ws)`; `table` `[heads, (2 hs - 1) (2 ws - 1)]` float32 is the position bias by
    relative offset `(qi - ki + hs - 1) (2 ws - 1) + qj - kj + ws - 1`. Scores `q k^T scale + bias`, with upstream's
    -100 between the zones of the last window row / column when shifted (`Adaptive_Spatial_Attention.calculate_mask`).
    """
    _, b, h, w, c = qkv.shape
    hs, ws = window
    heads, n = table.shape[0], hs * ws
    d = c // heads
    if (
        qkv.dtype != torch.float16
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
    gh, gw = h // hs, w // ws
    load(out.device).launch(
        f"win_heads{dd}{'v' if wide else ''}",
        (b * gh * gw * heads, 1, 1),
        (32 * min(8, n // 16), 1, 1),  # a warp per 16 queries
        qkv,
        out,
        table,
        *qkv.stride()[:4],
        *out.stride()[:3],
        d,
        hs,
        ws,
        h,
        w,
        gh,
        gw,
        *shift,
        float(scale),
        heads,
        smem=2 * n * (dd + 8) * 2 + table.shape[1] * 4,  # K, V and the table
    )
