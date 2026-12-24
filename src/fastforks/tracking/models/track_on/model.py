"""Track-On2 / Track-On-R runners: weights -> network and the online pass (upstream `Predictor.forward`).

The frames are resized to the card's `height x width` (bilinear) and encoded `FRAME_CHUNK` at a time. The user's
queries plus a `support_grid x support_grid` grid on frame 0 (upstream's support points, in input pixels with a
margin of `W / 64`) are tracked online: a query starts at its frame with the fused-feature sample at its position,
then every frame decodes the active queries against the frame and their memory of the last `memory` frames
(upstream inference memory 72: the trained temporal embedding interpolated to it). Query and track coordinates
follow upstream (pixel edges at integers) inside, pixel centres at integers outside. The visibility is
`sigmoid(logit - ln 4)`, so that > 0.5 is upstream's 0.8 threshold; frames before a query's frame give the query
position with visibility 0. `Kernels` runs the ViT blocks on fastbb / dpt_fused (fp16, fused RoPE, flash attention)
and the rest in float16.
"""

from __future__ import annotations

import contextlib
import math
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_batchnorms
from fastforks.tracking._runner import Forward, Runner

from .net.track_on import D, Frame, TrackOn2
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from fastforks.tracking._runner import Context


_COMPACT_PROFILE = ((12, 0), 20, 72)  # measured CUDA capability, support grid and memory length
FRAME_CHUNK = 8  # fixed: memory chunking of the feature pass, not an architecture value
MPS_FRAME_CHUNK = 4  # fixed: on MPS, 22 % less peak memory for about 1 % more time
VIS_SHIFT = math.log(0.8 / 0.2)  # fixed: maps upstream's 0.8 visibility threshold to 0.5
GRID_MARGIN = 64  # fixed: upstream get_points_on_a_grid margin W / 64


def load_weights(ctx: Context) -> dict[str, torch.Tensor]:
    """The Track-On2 checkpoint (flat) + the DINOv3 ViT (HF safetensors) under the network's names (raw time table)."""
    sd = ctx.state_dict(0, strip="")
    sd.update({f"backbone.vit_encoder.dinov3.{k}": v for k, v in ctx.state_dict(1, strip="").items()})
    return sd


def build(ctx: Context) -> TrackOn2:
    """The variant's network from its weights: the Track-On2 checkpoint (flat) + the DINOv3 ViT (HF safetensors)."""
    p = ctx.params
    sd = load_weights(ctx)
    if "t_embedding" in sd:
        sd["t_embedding"] = TrackOn2.extend_memory(sd["t_embedding"].float(), p.memory)
    net = TrackOn2(p.arch, p.vit_scale, (p.height, p.width), p.memory)
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net


def grid(n: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Upstream `get_points_on_a_grid(n, (h, w))`: `[n^2, 2]` (x, y), edge-aligned pixels."""
    if n == 1:
        return device_tensor([[w / 2, h / 2]], device=device)
    m = w / GRID_MARGIN
    ys, xs = torch.meshgrid(
        torch.linspace(m, h - m, n, device=device), torch.linspace(m, w - m, n, device=device), indexing="ij"
    )
    return torch.stack([xs, ys], -1).reshape(-1, 2)


def track(  # noqa: PLR0913, PLR0917 - the runner call's arguments plus params and the autocast dtype
    net: TrackOn2,
    frames: Callable[[int], torch.Tensor],
    n: int,
    size: tuple[int, int],
    queries: torch.Tensor,
    params: Params,
    amp: torch.dtype | None,
    *,
    features: Callable[[torch.Tensor], Iterable[Frame]],
    compact_history: bool = False,
    state: torch.dtype = torch.float32,
    step: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, Frame], tuple[torch.Tensor, ...]] | None = None,
) -> dict[str, torch.Tensor]:
    """`{"tracks": [T, Q, 2], "visibility": [T, Q]}` of frames `frames(t)` `[1, 3, H, W]` in `[0, 1]`."""
    h, w = size
    dev = queries.device
    nq = queries.shape[0]
    qt = queries[:, 0].long()
    xy = queries[:, 1:].float() + 0.5
    if params.support_grid > 0:
        g = grid(params.support_grid, h, w, dev)
        qt = torch.cat([qt, qt.new_zeros(g.shape[0])])
        xy = torch.cat([xy, g])
    order = torch.sort(qt, stable=True).indices
    qt_sorted = qt[order].tolist()
    xy_sorted = xy[order] / device_tensor((w, h), device=xy.device, dtype=xy.dtype)
    total = len(qt_sorted)
    scale = device_tensor((w / params.width, h / params.height), device=xy.device, dtype=xy.dtype)
    tracks = queries.new_zeros(n, total, 2)
    logits = queries.new_full((n, total), -math.inf)
    q_init = queries.new_zeros(total, D, dtype=state)
    # No point can have a history before the first prompt. While the window fills, append in place.
    slots = min(params.memory, n - 1) if compact_history else params.memory
    memory = queries.new_zeros(total, slots, D, dtype=state)
    mask = torch.ones(total, slots, dtype=torch.bool, device=dev)
    region = torch.autocast(dev.type, amp) if amp is not None else contextlib.nullcontext()
    active = 0
    step = step or net.step
    with region:
        chunk = MPS_FRAME_CHUNK if dev.type == "mps" else FRAME_CHUNK
        for s in range(qt_sorted[0] if total else n, n, chunk):
            feats = features(torch.cat([frames(t) for t in range(s, min(n, s + chunk))]))
            for t, frame in enumerate(feats, s):
                new = active
                while new < total and qt_sorted[new] <= t:
                    new += 1
                if new > active:
                    q_init[active:new] = net.sample(frame, xy_sorted[active:new])
                    active = new
                used = min(t - qt_sorted[0], slots) if compact_history else slots
                p, v, q = step(q_init[:active], mask[:active, :used], memory[:active, :used], frame)
                tracks[t, :active], logits[t, :active] = p.float() * scale, v.float()
                if used < slots:
                    memory[:active, used] = q
                    mask[:active, used] = False
                elif t + 1 < n:
                    memory[:active] = torch.cat([memory[:active, 1:], q[:, None].to(state)], 1)
                    mask[:active] = torch.cat([mask[:active, 1:], mask.new_zeros(active, 1)], 1)
                del frame
            # Release the current features before the next encoder call allocates its workspace.
            del feats
    inv = torch.empty_like(order)
    inv[order] = torch.arange(total, device=dev)
    sel = inv[:nq]
    tracks, logits = tracks[:, sel] - 0.5, logits[:, sel]
    before = torch.arange(n, device=dev)[:, None] < queries[None, :, 0]
    tracks = torch.where(before[..., None], queries[None, :, 1:].float(), tracks)
    return {"tracks": tracks, "visibility": (logits - VIS_SHIFT).sigmoid()}


class Portable(Runner):
    """Plain PyTorch."""

    dtypes = ("float32", "float16")
    Params = Params
    compiled_methods = ("_features",)
    _compact_history = False
    _state = torch.float32  # of the queries and their memory between two frames

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = build(ctx).eval().requires_grad_(requires_grad=False).to(ctx.device)
        self.amp = torch.float16 if ctx.dtype == "float16" else None

    def _features(self, video: torch.Tensor) -> Iterable[Frame]:
        return self.net.features(video)

    def _step(  # `TrackOn2.step` with the frame's tensors as arguments: an exportable call
        self,
        q_init: torch.Tensor,
        mask: torch.Tensor,
        memory: torch.Tensor,
        value: torch.Tensor,
        fused: torch.Tensor,
        *unit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.net.step(q_init, mask, memory, Frame([], value, list(unit), fused))

    def _frame_step(
        self, q_init: torch.Tensor, mask: torch.Tensor, memory: torch.Tensor, frame: Frame
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._step(q_init, mask, memory, frame.value, frame.fused, *frame.unit)

    @host
    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        return track(
            self.net,
            frames,
            n,
            size,
            queries,
            self.ctx.params,
            self.amp,
            features=self._features,
            step=self._frame_step,
            compact_history=self._compact_history,
            state=self._state,
        )

    def module(self) -> torch.nn.Module:
        """The network with the online loop; `forward(video [T, 3, H, W], queries [Q, 3])`."""
        amp, params = self.amp, self.ctx.params

        def fn(net: TrackOn2, video: torch.Tensor, queries: torch.Tensor) -> dict[str, torch.Tensor]:
            size = (video.shape[-2], video.shape[-1])
            return track(
                net, lambda t: video[t : t + 1], video.shape[0], size, queries, params, amp, features=net.features
            )

        return Forward(self.net, fn)


class Kernels(Portable):
    """The fp16 pass; the ViT blocks on the flash_hacc / dpt_fused kernels."""

    compiled_methods = ("__call__",)  # keep the kernel checks around the full tracking call
    _state = torch.float16

    def __init__(self, ctx: Context) -> None:
        """The portable network in fp16 autocast with kernel ViT blocks (weights repacked once)."""
        super().__init__(ctx)
        self.amp = torch.float16
        from .kernels import install, install_convs  # noqa: PLC0415 - loads the kernel libraries (kernels mode only)

        fold_batchnorms(self.net.backbone.vit_encoder.spm)
        install(self.net)
        # Attending only to the filled history changes the GEMMs' shapes and with them their rounding: where measured.
        profile = (torch.cuda.get_device_capability(ctx.device), ctx.params.support_grid, ctx.params.memory)
        self._compact_history = profile == _COMPACT_PROFILE
        # the rest of the network kept fp32 weights (requires_grad=False: no autocast weight cache), cast to fp16 by
        # every conv / Linear of every frame; stored in fp16 the outputs are bit-identical (480 x 854: 1128 -> 1101 ms)
        half_weights(self.net, channels_last=False)
        install_convs(self.net)

    def _features(self, video: torch.Tensor) -> Iterable[Frame]:
        # The deformable-attention value in fp16 once per frame: the six blocks' `value_proj` each cast it (same bits).
        return self.net.iter_features(video, torch.float16)

    @torch.autocast("cuda", enabled=False)  # the decoder is fp16; what needs fp32 says so
    def _frame_step(
        self, q_init: torch.Tensor, mask: torch.Tensor, memory: torch.Tensor, frame: Frame
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if memory.shape[1] == self.ctx.params.memory:
            return self.net.step(q_init, mask, memory, frame)
        from .kernels import compact_step  # noqa: PLC0415 - only the CUDA runner needs the kernel module

        return compact_step(self.net, q_init, mask, memory, frame)

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""

        def resized(t: int) -> torch.Tensor:
            return F.interpolate(frames(t), self.net.size, mode="bilinear", align_corners=False)

        # Reduce each large frame before concatenating the encoder batch. Track coordinates still use the input size.
        h, w = size
        hn, wn = self.net.size
        source = resized if h > hn or w > wn else frames
        return super().__call__(source, n, size, queries)

    def module(self) -> torch.nn.Module:
        """No exportable module: the blocks run kernel launches."""
        return Runner.module(self)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
# (the per-frame loop is data-dependent: eager; the backbone and the per-frame step are graphs).
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=("net.backbone",), methods=("_step",))}
