"""LocoTrack's 7 x 7 local sampling into correlation layout, its fused initial estimate, CMDTop's GroupNorm + ReLU.

Also TAPIR's temporal mixing (`temporal_mix`) and cost lookup (`map_points`), and AllTracker's (`windows`).
"""

from pathlib import Path

import torch

from fastforks._core.kernels import cubin_library, linear

SIGNATURES = {
    "sample_float": "pppiiiiillllll",
    "sample_half": "pppiiiiillllll",
    "sample_half_xy32": "pppiiiiillllll",
    "sample_half8d_xy32": "pppiiiiillllll",
    "initial_heat": "pppppii",
    "group_norm_relu": "ppppliiiif",
    "group_norm_relu_v8": "ppppliiif",
    "in_partial": "ppiiii",
    "in_finish": "ppppp" + "iiif",
    "in_apply": "pppiil",
    "add_layer_norm_half": "pppppiif",
    "temporal_mix": "pppplii",
    "windows": "ppp" + "liii" + "f",
    "map_points": "ppp" + "liii",
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def _vec8(grid: torch.Tensor) -> bool:
    """Whether `sample_half8_xy32` can read `grid`: channels contiguous, rows of 8-channel groups, 16-byte aligned."""
    sb, st, sy, sx, sc = grid.stride()
    aligned = all(s % 8 == 0 for s in (sb, st, sy, sx)) and grid.data_ptr() % 16 == 0
    return sc == 1 and grid.shape[-1] % 8 == 0 and aligned


def neighborhood(grid: torch.Tensor, points: torch.Tensor, *, round_xy: bool = True) -> torch.Tensor:
    """Sample NHWC frame grids at 256-raster (x, y) track coordinates.

    `round_xy=False` keeps float32 coordinates on a float16 grid (`grid_sample` rounds them to the grid dtype).
    """
    b, t, h, w, c = grid.shape
    n = points.shape[1]
    if points.shape != (b, n, t, 2) or points.dtype != torch.float32 or grid.device != points.device:
        msg = "Expected float32 (B, N, T, 2) coordinates on the feature grid device"
        raise ValueError(msg)
    name = {torch.float32: "sample_float", torch.float16: "sample_half" if round_xy else "sample_half_xy32"}.get(
        grid.dtype
    )
    if name is None:
        msg = "Expected a float32 or float16 feature grid"
        raise ValueError(msg)
    out = grid.new_empty((b, n, t, 49, c), dtype=torch.float16)
    k = load(grid.device) if out.numel() else None
    grid_dims, block = (7, min(b * n * t, 65535), 1), (32, 8, 1)
    if name == "sample_half_xy32" and k is not None and _vec8(grid):  # 16-byte loads, bit-identical
        name, grid_dims, block = "sample_half8d_xy32", (1, min(b * n * t, 65535), 1), (256, 1, 1)
    if k is not None:
        k.launch(
            name,
            grid_dims,
            block,
            grid,
            points.contiguous(),
            out,
            t,
            h,
            w,
            c,
            n,
            *grid.stride(),
            b * n * t,
        )
    return out


def initial_heat(
    cost_hi: torch.Tensor, cost_lo: torch.Tensor, weight: torch.Tensor, t: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Points `[B * N, T, 2]` (256 raster) and the occlusion head's statistics `[T * B * N, 6]` of fp16 cost maps.

    `cost_hi` `[T * B * N, 64, 64]` and `cost_lo` `[T * B * N, 32, 32]` in `(t, b, n)` order; `weight` holds the
    float32 3 x 3 conv weights `[2, 3, 3]` followed by its bias (19 values).
    """
    maps = cost_hi.shape[0]
    if (
        cost_hi.shape[1:] != (64, 64)
        or cost_lo.shape != (maps, 32, 32)
        or cost_hi.dtype != torch.float16
        or cost_lo.dtype != torch.float16
        or weight.shape != (19,)
        or weight.dtype != torch.float32
        or maps % t
    ):
        msg = "Expected fp16 [M, 64, 64] / [M, 32, 32] cost maps, M divisible by T, and 19 float32 conv values"
        raise ValueError(msg)
    points = cost_hi.new_empty((maps // t, t, 2), dtype=torch.float32)
    stats = cost_hi.new_empty((maps, 6), dtype=torch.float32)
    if maps:
        load(cost_hi.device).launch(
            "initial_heat",
            (maps, 1, 1),
            (256, 1, 1),
            cost_hi.contiguous(),
            cost_lo.contiguous(),
            weight,
            points,
            stats,
            t,
            maps // t,
        )
    return points, stats


def instance_norm_relu(
    x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float, *, inplace: bool = False
) -> torch.Tensor:
    """`relu(instance_norm(x))` of a channels-last fp16 map `[N, C, H, W]`, float32 statistics.

    C / 8 must divide 256 (C in 8, 16, 32, 64, 128, 256): the statistics pass gives each pixel row 256 / (C / 8) lanes.

    `gamma` / `beta` are contiguous float32 `[C]`. `inplace` overwrites `x` (only when the caller owns it).
    """
    n, c, h, w = x.shape
    spatial = h * w
    if (
        x.dtype != torch.float16
        or c % 8
        or c > 256  # noqa: PLR2004 - 256 threads, one uint4 of channels each
        or 256 % (c // 8)  # 96 channels: 12 lanes, 4 threads past the last full row
        or gamma.shape != (c,)
        or beta.shape != (c,)
        or gamma.dtype != torch.float32
        or beta.dtype != torch.float32
        or not x.is_contiguous(memory_format=torch.channels_last)
        or x.data_ptr() % 16
    ):
        msg = "Expected a channels-last fp16 map with C in 8, 16, ..., 256 and float32 gamma / beta [C]"
        raise ValueError(msg)
    out = x if inplace else torch.empty_like(x)
    if not x.numel():
        return out
    v = c // 8
    r = 256 // v
    rows = max(16 * r, 64)
    blocks = -(-spatial // rows)
    part = x.new_empty((n, blocks, c * 2), dtype=torch.float32)
    ss = x.new_empty((n, c * 2), dtype=torch.float32)
    lib = load(x.device)
    lib.launch("in_partial", (blocks, n, 1), (256, 1, 1), x, part, c, spatial, rows, blocks, smem=r * c * 8)
    lib.launch("in_finish", (n, 1, 1), (c, 1, 1), part, x, gamma, beta, ss, c, spatial, blocks, eps)
    count = n * spatial * v
    lib.launch("in_apply", ((count + 255) // 256, 1, 1), (256, 1, 1), x, ss, out, c, spatial, count)
    return out


Norm = tuple[int, torch.Tensor, torch.Tensor, float]  # GroupNorm (groups, gamma, beta, eps)


def group_norm_relu(x: torch.Tensor, norm: Norm, *, a: int = 1) -> torch.Tensor:
    """`relu(group_norm(x))` of fp16 `x` `[S, a * C * b]` (channel the middle index), in place.

    `norm` is `(groups, gamma, beta, eps)` with fp16 `gamma` / `beta` `[C]`; groups of up to 256 values, float32
    statistics.
    """
    groups, gamma, beta, eps = norm
    c = gamma.numel()
    s = x.shape[0]
    n = x.numel() // max(s, 1)
    if (
        x.dtype != torch.float16
        or gamma.dtype != torch.float16
        or beta.shape != gamma.shape
        or c % groups
        or n % (a * c)
        or n // groups > 256  # noqa: PLR2004 - GN_MAX values per lane in sample.cu
        or not x.is_contiguous()
    ):
        msg = "Expected a contiguous fp16 [S, a * C * b] map, fp16 gamma / beta [C] and groups of at most 256 values"
        raise ValueError(msg)
    if s:
        lib = load(x.device)
        inner = n // groups
        if (
            a == 1
            and n <= 256  # noqa: PLR2004 - a warp of 16-byte vectors
            and inner % 8 == 0
            and (inner // 8) & (inner // 8 - 1) == 0
            and x.data_ptr() % 16 == 0
        ):
            lib.launch(
                "group_norm_relu_v8",
                ((s + 7) // 8, 1, 1),
                (256, 1, 1),
                x,
                gamma.contiguous(),
                beta.contiguous(),
                x,
                s,
                groups,
                c,
                n // c,
                eps,
            )
            return x
        lib.launch(
            "group_norm_relu",
            ((s * groups + 7) // 8, 1, 1),
            (256, 1, 1),
            x,
            gamma.contiguous(),
            beta.contiguous(),
            x,
            s,
            groups,
            a,
            c,
            n // (a * c),
            eps,
        )
    return x


def add_layer_norm(h: torch.Tensor, y: torch.Tensor | None, ln: torch.nn.LayerNorm) -> torch.Tensor:
    """`h += y` in place (float32 `[..., C]`, fp16 `y`), then `ln(h)` in fp16: the pre-LayerNorm residual step.

    C a multiple of 128 and at most 1024; `ln` with float32 affine parameters.
    """
    if ln.bias is None or ln.normalized_shape != h.shape[-1:]:
        msg = f"Expected a LayerNorm of {h.shape[-1]} channels with a bias, got {ln}"
        raise ValueError(msg)
    return _add_norm(h, y, ln.weight, ln.bias, ln.eps)


def add_rms_norm(h: torch.Tensor, y: torch.Tensor | None, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """`add_layer_norm` with an RMSNorm of the float32 `weight` `[C]`."""
    return _add_norm(h, y, weight, None, eps)


def _add_norm(
    h: torch.Tensor, y: torch.Tensor | None, weight: torch.Tensor, bias: torch.Tensor | None, eps: float
) -> torch.Tensor:
    c = h.shape[-1]
    if (
        h.dtype != torch.float32
        or not h.is_contiguous()
        or c % 128
        or c > 1024  # noqa: PLR2004 - 32 values a lane
        or (y is not None and (y.dtype != torch.float16 or y.shape != h.shape or not y.is_contiguous()))
        or any(p is not None and (p.dtype != torch.float32 or p.shape != (c,)) for p in (weight, bias))
    ):
        msg = "Expected float32 h [..., C] (C % 128 == 0, C <= 1024), fp16 y like h, float32 affine parameters [C]"
        raise ValueError(msg)
    out = torch.empty(h.shape, dtype=torch.float16, device=h.device)
    rows = h.numel() // c
    if rows:
        args = h, y, weight.detach(), None if bias is None else bias.detach(), out, rows, c, eps
        load(h.device).launch("add_layer_norm_half", ((rows + 7) // 8, 1, 1), (256, 1, 1), *args)
    return out


def temporal_mix(x: torch.Tensor, z: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """`x + sum_i conv(gelu(conv(z, w1_i) + b1_i), w2_i) + b2_i`, 4 depthwise 3-tap chains a channel along T.

    fp16 `[N, T, C]` maps, the GELU in its tanh form, zero padding, one rounding. `taps` `[29, C]` fp16: `w1_i` (3),
    `b1_i`, `w2_i` (3) for each chain, then the sum of the `b2_i`.
    """
    n, t, c = x.shape
    if (
        any(a.dtype != torch.float16 or not a.is_contiguous() or a.data_ptr() % 8 for a in (x, z, taps))
        or z.shape != x.shape
        or taps.shape != (29, c)
        or c % 4
    ):
        msg = "Expected contiguous fp16 [N, T, C] maps, C % 4 == 0, and fp16 taps [29, C]"
        raise ValueError(msg)
    y = torch.empty_like(x)
    if x.numel():
        count = n * (c // 4)
        load(x.device).launch("temporal_mix", (-(-count // 256), 1, 1), (256, 1, 1), x, z, taps, y, count, t, c)
    return y


def windows(levels: list[torch.Tensor], centres: torch.Tensor, channels: int) -> torch.Tensor:
    """The 9 x 9 bilinear samples, x offset first, of the fp16 maps `[P, 1, h, w]` around `[P, 2]` fp32 (x, y) centres.

    Samples outside a map take its edge. Level `i` is at `centres / 2**i`; `[P, channels]` with zeros behind the levels.
    """
    count = centres.shape[0]
    out = centres.new_empty((count, channels), dtype=torch.float16)
    k = load(centres.device)
    centres = centres.contiguous()
    for i, maps in enumerate(levels):
        size = (count, *maps.shape[-2:], channels, 0.5**i)
        k.launch("windows", (-(-count // 28), 1, 1), (9, 28, 1), maps.contiguous(), centres, out[:, 81 * i :], *size)
    out[:, 81 * len(levels) :] = 0
    return out


def map_points(maps: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """`grid_sample(align_corners=False)` of fp16 maps `[N, h, w]` at fp32 points `[N, P, 2]`: fp16 `[N, P]`."""
    out = maps.new_empty(grid.shape[:2])
    if out.numel():
        size = out.numel(), out.shape[1], *maps.shape[1:]
        load(maps.device).launch("map_points", *linear(out.numel()), maps.contiguous(), grid.contiguous(), out, *size)
    return out
