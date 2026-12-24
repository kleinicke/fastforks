"""TAPIR / BootsTAPIR runners: weights -> network and the offline forward pass.

TAPIR sees the whole video at once. Frames are resized to 256 x 256 (bilinear, antialiased; the TAP-Vid protocol
resizes before, so the eval feeds 256 x 256 frames), scaled to `[-1, 1]` and encoded `FRAME_CHUNK` at a time; the
queries run `QUERY_CHUNK` at a time (upstream: 64, in a random order; each query is computed on its own). A query
`(t, x, y)` in input pixels becomes the point `(t, y, x)` in the continuous 256 x 256 frame; the tracks come back the
same way. The visibility is upstream's `(1 - sigmoid(occlusion)) * (1 - sigmoid(expected_dist))` (visible where it is
> 0.5).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.patch import base_type, override
from fastforks._core.upload import device_tensor
from fastforks.kernels import cudnn_hacc
from fastforks.kernels.locotrack_sample import map_points, temporal_mix
from fastforks.kernels.torch_ln import norm_rows
from fastforks.tracking import _resnet
from fastforks.tracking._mlx import port as mlx_port
from fastforks.tracking._runner import Forward, NoParams, Runner

from .net.tapir import SIZE, TAPIR, BlockV2, ExtraConvBlock, Features, PIPsConvBlock

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.tracking._runner import Context

FRAME_CHUNK = 16  # fixed: memory chunking of the feature pass, not an architecture value
QUERY_CHUNK = 64  # fixed: as upstream offline: half the peak memory of 256 at the same speed


def build(ctx: Context) -> TAPIR:
    """The variant's network: BootsTAPIR (pyramid level 1, extra convs) or TAPIR (level 0, none), from the weights."""
    sd = ctx.state_dict(strip="")
    extra = any(k.startswith("extra_convs.") for k in sd)
    net = TAPIR(pyramid_level=1 if extra else 0, extra_convs=extra)
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net


def track(  # noqa: PLR0913, PLR0917 - the runner call's arguments plus the autocast dtype
    net: TAPIR,
    frames: Callable[[int], torch.Tensor],
    n: int,
    size: tuple[int, int],
    queries: torch.Tensor,
    amp: torch.dtype | None,
    chunks: tuple[int, int | None] = (QUERY_CHUNK, None),
) -> dict[str, torch.Tensor]:
    """`{"tracks": [T, Q, 2], "visibility": [T, Q]}` of frames `frames(t)` `[1, 3, H, W]` in `[0, 1]`.

    `chunks`: queries per tracking pass and per initialisation within it (None: all of the pass).
    """
    h, w = size
    scale = device_tensor((SIZE / w, SIZE / h), device=queries.device)  # (x, y)
    region = torch.autocast(queries.device.type, amp) if amp is not None else contextlib.nullcontext()
    hires, lowres = [], []
    with region:
        for s in range(0, n, FRAME_CHUNK):
            video = torch.cat([frames(t) for t in range(s, min(n, s + FRAME_CHUNK))])
            if video.shape[-2:] != (SIZE, SIZE):
                video = F.interpolate(video, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
            a, b = net.frame_features(video * 2 - 1)
            hires.append(a)
            lowres.append(b)
            del a, b, video
        q = torch.cat([queries[:, :1], ((queries[:, 1:] + 0.5) * scale).flip(-1)], 1)[None]  # (t, y, x)
        f = net.features(torch.cat(hires), torch.cat(lowres), q)
        del hires, lowres  # the per-chunk copies
        pyramid = net.pyramid(f)
        points, vis = [], []
        for s in range(0, q.shape[1], chunks[0]):
            c = slice(s, s + chunks[0])
            fc = f._replace(query_hires=f.query_hires[:, c], query_lowres=f.query_lowres[:, c])
            p, occ, expd = net.track(fc, q[:, c], pyramid=pyramid, initial_chunk=chunks[1])
            points.append(p[0])
            vis.append(((1 - occ.float().sigmoid()) * (1 - expd.float().sigmoid()))[0])
    tracks = torch.cat(points).float().transpose(0, 1) / scale - 0.5
    return {"tracks": tracks, "visibility": torch.cat(vis).T}


class Portable(Runner):
    """Plain PyTorch."""

    dtypes = ("float32", "float16")
    Params = NoParams

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = build(ctx).eval().requires_grad_(requires_grad=False).to(ctx.device)
        self.amp = torch.float16 if ctx.dtype == "float16" else None
        if self.amp is not None:
            half_weights(self.net, channels_last=False)

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        return track(self.net, frames, n, size, queries, self.amp, self.chunks(n))

    def chunks(self, n: int) -> tuple[int, int | None]:  # noqa: ARG002 - the kernels runner's chunks depend on `n`
        """`track`'s query chunks for `n` frames."""
        return QUERY_CHUNK, None

    def module(self) -> torch.nn.Module:
        """The network with the resizing; `forward(video [T, 3, H, W], queries [Q, 3])`."""
        amp = self.amp

        def fn(net: TAPIR, video: torch.Tensor, queries: torch.Tensor) -> dict[str, torch.Tensor]:
            size = (video.shape[-2], video.shape[-1])
            return track(net, lambda t: video[t : t + 1], video.shape[0], size, queries, amp)

        return Forward(self.net, fn)


def _w4(w: torch.Tensor) -> torch.Tensor:
    """A Linear weight `[out, in]` as the fused GEMM's fp16 `[out, in, 1, 1]` channels-last filter."""
    return w.detach().half().reshape(*w.shape, 1, 1).contiguous(memory_format=torch.channels_last)


def _taps(up: torch.nn.Conv1d, last: torch.nn.Conv1d) -> torch.Tensor:
    """The weights of the block's two temporal convs, as `temporal_mix` reads them."""
    chains = [
        torch.cat([up.weight[i::4, 0].T, up.bias[None, i::4], last.weight[i::4, 0].T])  # ty: ignore[not-subscriptable]
        for i in range(4)
    ]
    return torch.cat([*chains, last.bias.unflatten(0, (-1, 4)).sum(1)[None]]).detach().half().contiguous()  # ty: ignore[unresolved-attribute]


def _block(m: PIPsConvBlock) -> Callable[[torch.Tensor], torch.Tensor]:
    """`PIPsConvBlock.forward` in fp16: the temporal convs in one pass, the channel MLP as two fused GEMMs."""
    from fastforks._optimize.conv_ops import GELU_TANH, lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    (g0, eps0), (g1, eps1) = ((ln.weight.detach().half(), ln.eps) for ln in (m.layer_norm, m.layer_norm_1))
    taps, mix = _taps(m.mlp1_up, m.mlp1_up_1), m.conv_channels_mixer
    wu, bu = _w4(mix.mlp2_up.weight), mix.mlp2_up.bias.detach().half()
    wd, bd = _w4(mix.mlp2_down.weight), mix.mlp2_down.bias.detach().half()

    def forward(x: torch.Tensor) -> torch.Tensor:
        x = temporal_mix(x, norm_rows(x, g0, None, eps0), taps)
        y = lin(norm_rows(x, g1, None, eps1), wu, bu, act=GELU_TANH, exact=True)
        return lin(y, wd, bd, res=x, exact=True)

    return forward


def _features(net: TAPIR, *args: torch.Tensor) -> Features:
    """`TAPIR.features` with the frame grids in fp16, which every product with them reads."""
    f = base_type(net).features(net, *args)
    return f._replace(hires=f.hires.half(), lowres=f.lowres.half())


def _cost_correlate(grid: torch.Tensor, coords: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """`net.tapir.correlate` from cost volumes (bilinear sampling is linear, zero outside: commutes with the product).

    Each query's dot products with its frames' grids in one batched GEMM, then samples of that one-channel map, instead
    of samples of the whole fp32 feature grid at every neighbour.
    """
    b, t, h, w, c = grid.shape
    _, p, _, s, _ = coords.shape
    qt = q.transpose(1, 2) if q.ndim == coords.ndim - 1 else q[:, None].expand(b, t, p, c)  # [B, T, P, C]
    cost = torch.matmul(qt.reshape(b * t, p, c), grid.reshape(b * t, h * w, c).transpose(1, 2))  # [B * T, P, H * W]
    y = coords.transpose(1, 2).reshape(b * t * p, s, 2)
    y = (2 * (y / h) - 1).flip(-1)  # as `map_coordinates_2d` (normalised by the height)
    return map_points(cost.view(b * t * p, h, w), y).view(b, t, p, s).transpose(1, 2)


def _extra_block(m: ExtraConvBlock, x: torch.Tensor) -> torch.Tensor:
    """`ExtraConvBlock.forward`: the GELU and the sum in the passes of the convs."""
    from fastforks._optimize.conv_ops import GELU_TANH  # noqa: PLC0415 - as in `_block`

    x = m.layer_norm(x).permute(0, 3, 1, 2)
    y = cudnn_hacc.module_conv(m.conv, x, act=GELU_TANH)
    return cudnn_hacc.module_conv(m.conv_1, y, res=x).permute(0, 2, 3, 1)


def _first_conv(m: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """One channel's strides are also those of an NCHW map: as channels-last, for a channels-last output."""
    return cudnn_hacc.module_conv(m, x[:, 0, ..., None].permute(0, 3, 1, 2))


class Kernels(Portable):
    """The fp16 portable pass, the PIPs mixer blocks on depthwise / fused-GEMM kernels.

    The refinement's local correlations come from cost volumes (`_cost_correlate`); the queries are initialised 16 at
    a time and tracked about 6144 / frames at a time (`chunks`).
    """

    def __init__(self, ctx: Context) -> None:
        """The portable network with the kernel forwards of the mixer blocks (fp16 filters captured in closures)."""
        super().__init__(ctx)
        self.net.correlate = _cost_correlate
        override(self.net, _features, "features")
        cudnn_hacc.route_convs(
            [self.net.resnet_torch.initial_conv, *self.net.torch_cost_volume_track_mods.children()], exact=True
        )
        override(self.net.torch_cost_volume_track_mods["hid1"], _first_conv)
        for m in self.net.modules():
            if isinstance(m, BlockV2):
                override(m, _resnet.block)
            elif isinstance(m, ExtraConvBlock):
                cudnn_hacc.route_convs([m.conv, m.conv_1], exact=True)
                override(m, _extra_block)
            elif isinstance(m, PIPsConvBlock):
                m.forward = _block(m)  # ty: ignore[invalid-assignment]  # per-instance override

    def chunks(self, n: int) -> tuple[int, int | None]:
        """64 to 256 tracks a pass (6144 mixer rows: fastest from 24 to 96 frames), initialised 16 at a time.

        RTX 5060 Ti, 480 x 854, 256 queries, against (64, all): 24 frames 101.8 -> 90.5 ms, 48 frames 200.1 -> 190.4 ms
        (peak 489 -> 379 MiB), 96 frames 405.1 -> 399.5 ms (peak 946 -> 609 MiB).
        """
        return max(64, min(256, 6144 // n)), 16

    def module(self) -> torch.nn.Module:
        """No exportable module: the mixer runs kernel launches."""
        return Runner.module(self)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced.
# BootsTAPIR's graph checkpoints every 64 MB of new activations instead of 256 MB, fewer of the per-chunk transients
# live at once (24 frames at 480 x 854, float32, same session: 2110 ms / 2612 MB -> 2049 ms / 1960 MB). TAPIR keeps
# 256 MB: at 64 it saves 217 MB but runs 1492 -> 1946 ms.
GRAPH_RUNNERS = {"portable_mlx": mlx_port(Portable, chunk_mb={"bootstapir": 64})}
