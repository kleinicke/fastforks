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
import itertools
import math
from typing import TYPE_CHECKING

import torch

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.kernels import compute_capability
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_batchnorms
from fastforks.shared.frame_prefetch import prefetch_tensors, stepped
from fastforks.tracking._clip import read_frames
from fastforks.tracking._runner import Forward, Runner

from .net.track_on import D, Frame, TrackOn2
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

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


class _Clip:
    """The queries of a clip in the order of their frames, with their memory; `run` tracks them through the frames."""

    def __init__(  # noqa: PLR0913 - the runner call's arguments and the memory's size and dtype
        self,
        net: TrackOn2,
        size: tuple[int, int],
        queries: torch.Tensor,
        params: Params,
        *,
        slots: int,
        compact: bool,
        state: torch.dtype,
    ) -> None:
        h, w = size
        dev = queries.device
        self.net, self.queries, self.slots, self.compact, self.state = net, queries, slots, compact, state
        qt = queries[:, 0].long()
        xy = queries[:, 1:].float() + 0.5
        if params.support_grid > 0:
            g = grid(params.support_grid, h, w, dev)
            qt = torch.cat([qt, qt.new_zeros(g.shape[0])])
            xy = torch.cat([xy, g])
        self.order = torch.sort(qt, stable=True).indices
        self.qt = qt[self.order].tolist()
        self.xy = xy[self.order] / device_tensor((w, h), device=xy.device, dtype=xy.dtype)
        self.scale = device_tensor((w / params.width, h / params.height), device=xy.device, dtype=xy.dtype)

    def run(
        self,
        feats: Iterable[tuple[int, Frame]],
        n: int,
        step: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, Frame], tuple[torch.Tensor, ...]],
    ) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
        """`(t, tracks [A, 2], logits [A])` of the `A` queries of `order` that have started, from the first one on."""
        queries, slots, total = self.queries, self.slots, len(self.qt)
        q_init = queries.new_zeros(total, D, dtype=self.state)
        # No point can have a history before the first prompt. While the window fills, append in place.
        memory = queries.new_zeros(total, slots, D, dtype=self.state)
        mask = torch.ones(total, slots, dtype=torch.bool, device=queries.device)
        active = 0
        for t, frame in feats:
            new = active
            while new < total and self.qt[new] <= t:
                new += 1
            if new > active:
                q_init[active:new] = self.net.sample(frame, self.xy[active:new])
                active = new
            used = min(t - self.qt[0], slots) if self.compact else slots
            p, v, q = step(q_init[:active], mask[:active, :used], memory[:active, :used], frame)
            yield t, p.float() * self.scale, v.float()
            if used < slots:
                memory[:active, used] = q
                mask[:active, used] = False
            elif t + 1 < n:
                memory[:active] = torch.cat([memory[:active, 1:], q[:, None].to(self.state)], 1)
                mask[:active] = torch.cat([mask[:active, 1:], mask.new_zeros(active, 1)], 1)
            del frame

    def result(self, tracks: torch.Tensor, logits: torch.Tensor, first: int) -> dict[str, torch.Tensor]:
        """The user's queries of `[T, total, 2]` tracks and `[T, total]` logits of the frames from `first` on."""
        inv = torch.empty_like(self.order)
        inv[self.order] = torch.arange(len(self.order), device=inv.device)
        sel = inv[: self.queries.shape[0]]
        tracks, logits = tracks[:, sel] - 0.5, logits[:, sel]
        t = torch.arange(first, first + len(tracks), device=inv.device)
        before = t[:, None] < self.queries[None, :, 0]
        tracks = torch.where(before[..., None], self.queries[None, :, 1:].float(), tracks)
        return {"tracks": tracks, "visibility": (logits - VIS_SHIFT).sigmoid()}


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
    slots = min(params.memory, n - 1) if compact_history else params.memory
    clip = _Clip(net, size, queries, params, slots=slots, compact=compact_history, state=state)
    total = len(clip.qt)
    chunk = MPS_FRAME_CHUNK if queries.device.type == "mps" else FRAME_CHUNK

    def feats() -> Iterator[tuple[int, Frame]]:
        for s in range(clip.qt[0], n, chunk):
            # Not named: a chunk's features are released before the next encoder call allocates its workspace.
            yield from enumerate(features(read_frames(frames, range(s, min(n, s + chunk)), net.size)), s)

    tracks = queries.new_zeros(n, total, 2)
    logits = queries.new_full((n, total), -math.inf)
    with _region(queries.device, amp):
        for t, p, v in clip.run(feats(), n, step or net.step):
            tracks[t, : len(p)], logits[t, : len(v)] = p, v
    return clip.result(tracks, logits, 0)


def _region(device: torch.device, amp: torch.dtype | None) -> contextlib.AbstractContextManager[object]:
    return torch.autocast(device.type, amp) if amp is not None else contextlib.nullcontext()


class Portable(Runner):
    """Plain PyTorch."""

    dtypes = ("float32", "float16")
    Params = Params
    streams_video = True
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

    @host
    def track_frames(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Tracks and visibility of the queries, frame by frame (the features one frame at a time)."""
        params, dev = self.ctx.params, queries.device
        compact = self._compact_history
        clip = _Clip(self.net, size, queries, params, slots=params.memory, compact=compact, state=self._state)
        total, first = len(clip.qt), clip.qt[0]
        video = enumerate(prefetch_tensors(frames, n, dev))
        for t, _ in itertools.islice(video, first):  # no query has started
            row = clip.result(queries.new_zeros(1, total, 2), queries.new_full((1, total), -math.inf), t)
            yield {k: v[0] for k, v in row.items()}
        feats = (
            (t, f) for t, x in video for f in self._features(read_frames(lambda _, x=x: x, range(1), self.net.size))
        )
        for t, p, v in stepped(clip.run(feats, n, self._frame_step), lambda: _region(dev, self.amp)):
            tracks = p.new_zeros(1, total, 2)
            logits = v.new_full((1, total), -math.inf)
            tracks[0, : len(p)], logits[0, : len(v)] = p, v
            yield {k: v[0] for k, v in clip.result(tracks, logits, t).items()}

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

    replays = False  # no CUDA graphs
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
        profile = (compute_capability(ctx.device), ctx.params.support_grid, ctx.params.memory)
        self._compact_history = profile == _COMPACT_PROFILE
        # the rest of the network kept fp32 weights (requires_grad=False: no autocast weight cache), cast to fp16 by
        # every conv / Linear of every frame; stored in fp16 the outputs are bit-identical (480 x 854: 1128 -> 1101 ms)
        half_weights(self.net, channels_last=False)
        install_convs(self.net)

    def _features(self, video: torch.Tensor) -> Iterable[Frame]:
        from .kernels import iter_features  # noqa: PLC0415 - only the CUDA runner needs the kernel module

        return iter_features(self.net, video)

    @torch.autocast("cuda", enabled=False)  # the decoder is fp16; what needs fp32 says so
    def _frame_step(
        self, q_init: torch.Tensor, mask: torch.Tensor, memory: torch.Tensor, frame: Frame
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if memory.shape[1] == self.ctx.params.memory:
            return self.net.step(q_init, mask, memory, frame)
        from .kernels import compact_step  # noqa: PLC0415 - only the CUDA runner needs the kernel module

        return compact_step(self.net, q_init, mask, memory, frame)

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
