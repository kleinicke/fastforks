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
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import fp16_accumulate, half_weights
from fastforks._core.upload import device_tensor
from fastforks.tracking._mlx import port as mlx_port
from fastforks.tracking._runner import Forward, NoParams, Runner

from .net.tapir import SIZE, TAPIR, PIPsConvBlock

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


GELU_TANH = 6  # fixed: fused-epilogue activation code (fastforks._optimize.conv_ops)


def _w4(w: torch.Tensor) -> torch.Tensor:
    """A Linear weight `[out, in]` as the fused GEMM's fp16 `[out, in, 1, 1]` channels-last filter."""
    return w.detach().half().reshape(*w.shape, 1, 1).contiguous(memory_format=torch.channels_last)


def _rsc(w: torch.Tensor) -> torch.Tensor:
    """A depthwise Conv1d filter `[C, 1, R]` as the depthwise kernel's fp16 `[R, 1, C]`."""
    return w.detach()[:, 0].T.half().contiguous()[:, None]


def _block(m: PIPsConvBlock) -> Callable[[torch.Tensor], torch.Tensor]:
    """`PIPsConvBlock.forward` in fp16 on the depthwise and fused-GEMM kernels.

    Both temporal convs run over `[N, 4C, T, 1]` (the input channels repeated 4x for the channel multiplier; GELU-tanh
    epilogue on the first), the channel MLP as fused GEMMs (GELU-tanh epilogue); the residual stream stays float32.
    """
    from fastforks._optimize.conv_ops import dwconv, lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    ln0, ln1, mix = m.layer_norm, m.layer_norm_1, m.conv_channels_mixer
    w1, b1 = _rsc(m.mlp1_up.weight), cast("torch.Tensor", m.mlp1_up.bias).detach().half()
    w2, b2 = _rsc(m.mlp1_up_1.weight), cast("torch.Tensor", m.mlp1_up_1.bias).detach().half()
    wu, bu = _w4(mix.mlp2_up.weight), mix.mlp2_up.bias.detach().half()
    wd, bd = _w4(mix.mlp2_down.weight), mix.mlp2_down.bias.detach().half()

    def forward(x: torch.Tensor) -> torch.Tensor:
        n, t, c = x.shape
        y = ln0(x).half().repeat_interleave(4, -1).view(n, t, 1, 4 * c).permute(0, 3, 1, 2)
        y = dwconv(dwconv(y, w1, b1, [1, 1], [1, 0], GELU_TANH), w2, b2, [1, 1], [1, 0], 0)
        # the 4 channels of each input channel summed as a 4-wide mean x 4 (the mean rounded to fp16; half the time of
        # `.sum(-1)`)
        x = torch.add(x, F.avg_pool1d(y.permute(0, 2, 3, 1).view(n * t, 1, 4 * c), 4, 4).view(n, t, c), alpha=4)
        return x + lin(lin(ln1(x).half(), wu, bu, act=GELU_TANH), wd, bd)  # fp32 residual stream

    return forward


def _cost_correlate(grid: torch.Tensor, coords: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """`net.tapir.correlate` from cost volumes (bilinear sampling is linear, zero outside: commutes with the product).

    Each query's dot products with its frames' grids in one batched GEMM, then samples of that one-channel map, instead
    of samples of the whole fp32 feature grid at every neighbour.
    """
    b, t, h, w, c = grid.shape
    _, p, _, s, _ = coords.shape
    qt = q.transpose(1, 2) if q.ndim == coords.ndim - 1 else q[:, None].expand(b, t, p, c)  # [B, T, P, C]
    cost = torch.matmul(qt.reshape(b * t, p, c), grid.reshape(b * t, h * w, c).transpose(1, 2))  # [B * T, P, H * W]
    y = coords.transpose(1, 2).reshape(b * t * p, 1, s, 2)
    y = (2 * (y / h) - 1).flip(-1).to(grid.dtype)  # as `map_coordinates_2d` (normalised by the height, grid dtype)
    out = F.grid_sample(cost.view(b * t * p, 1, h, w), y, mode="bilinear", align_corners=False, padding_mode="zeros")
    return out.view(b, t, p, s).transpose(1, 2)


class Kernels(Portable):
    """The fp16 portable pass, fp16 accumulation, the PIPs mixer blocks on depthwise / fused-GEMM kernels.

    The refinement's local correlations come from cost volumes (`_cost_correlate`); the queries are initialised 16 at
    a time and tracked about 6144 / frames at a time (`chunks`).
    """

    def __init__(self, ctx: Context) -> None:
        """The portable network with the kernel forwards of the mixer blocks (fp16 filters captured in closures)."""
        super().__init__(ctx)
        self.net.correlate = _cost_correlate
        # Channels-last cost-volume convs: hid1 writes NHWC, so cuDNN runs hid2 / hid3 without layout transposes
        # (480 x 854, 24 frames: tapir 90.4 -> 87.4 ms, BootsTAPIR 121.0 -> 118.1 ms). hid1 then runs another cuDNN
        # kernel (Cin 1): tracks move by 6e-4 px on average (kgap_trt/tapir_cl). The ResNet stays NCHW: channels-last,
        # it runs slower (tapir +5 ms).
        for k in ("hid1", "hid2", "hid3"):
            self.net.torch_cost_volume_track_mods[k].to(memory_format=torch.channels_last)
        for m in self.net.modules():
            if isinstance(m, PIPsConvBlock):
                m.forward = _block(m)  # ty: ignore[invalid-assignment]  # per-instance override

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        with fp16_accumulate():
            return super().__call__(frames, n, size, queries)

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
