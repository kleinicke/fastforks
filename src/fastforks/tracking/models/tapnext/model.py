"""TAPNext runners: weights -> network and the online forward pass.

TAPNext runs online as upstream, one frame at a time, carrying the RG-LRU and temporal-conv state (faster and
smaller than several frames per pass on an RTX 5060 Ti: 24 frames, 256 queries, fp16 portable 517 ms one frame per
pass, 717 ms 16 frames per pass). Frames are resized to
256 x 256 (bilinear, antialiased; the TAP-Vid protocol resizes before, so the eval feeds 256 x 256 frames) and scaled
to `[-1, 1]`. A query `(t, x, y)` in input pixels becomes a point at `(y, x)` in the continuous 256 x 256 frame; the
tracks come back the same way and the visibility is the sigmoid of upstream's visible logit (upstream: visible where
the logit is > 0).

On CUDA the validated dtype is float16 as upstream's evaluation (`torch.autocast("cuda", torch.float16)` around the
model): the linear / conv / attention GEMMs in fp16, the residual stream, the norms, the temporal conv and the RG-LRU
scan in float32. The GEMM weights are stored in fp16 (autocast would cast them on every call).
"""

from __future__ import annotations

import contextlib
import math
import struct
import sys
import threading
import weakref
import zipfile
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import check_fits, load_strict
from fastforks._core.deferred_init import skipped_init
from fastforks._core.errors import WeightsError
from fastforks._core.model import eager_in_compile
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks.kernels import locotrack_sample, tapnext_state
from fastforks.kernels.locotrack_sample import add_layer_norm, add_rms_norm
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.shared.frame_prefetch import prefetch_tensors
from fastforks.tracking._runner import Forward, Runner

from .net.tapnext import (
    CONV_WIDTH,
    DEPTH,
    PATCH,
    SIZE,
    WIDTH,
    BlockDiagonalLinear,
    MLPBlock,
    RecurrentBlock,
    TAPNext,
    TRecViTBlock,
    from_jax,
    posemb_sincos_2d,
)
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from fastforks.tracking._runner import Context

    Step = Callable[..., tuple[torch.Tensor, torch.Tensor, list]]

_ZIP_LOCAL_HEADER = struct.Struct("<4s22xHH")  # signature, unused fields, filename and extra field lengths


def _map_bootstapnext(path: Path) -> dict[str, torch.Tensor]:
    """Map the verified JAX archive's stored float32 arrays until `from_jax` has copied them."""
    out = {}
    storage = np.memmap(path, mode="c", dtype=np.uint8)
    with zipfile.ZipFile(path) as archive:
        for part in archive.infolist():
            msg = f"{path.name}: {part.filename!r} is not a stored little-endian float32 NumPy array"
            if part.compress_type != zipfile.ZIP_STORED or not part.filename.endswith(".npy"):
                raise WeightsError(msg)
            with archive.open(part) as entry:
                if np.lib.format.read_magic(entry) != (1, 0):
                    raise WeightsError(msg)
                shape, fortran, dtype = np.lib.format.read_array_header_1_0(entry)
                header_size = entry.tell()
            if fortran or dtype != np.dtype("<f4") or header_size + math.prod(shape) * dtype.itemsize != part.file_size:
                raise WeightsError(msg)
            signature, name_size, extra_size = _ZIP_LOCAL_HEADER.unpack_from(storage, part.header_offset)
            if signature != b"PK\x03\x04":
                raise WeightsError(msg)
            offset = part.header_offset + _ZIP_LOCAL_HEADER.size + name_size + extra_size + header_size
            out[part.filename.removesuffix(".npy")] = torch.from_numpy(np.ndarray(shape, dtype, storage, offset))
    return out


def load_weights(ctx: Context, *, query_table: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Read BootsTAPNext from the JAX archive or converted tensors, or TAPNext++ from Lightning."""
    if ctx.variant.weights[0].name.endswith(".npz"):
        if ctx.assigns:
            # Hash-named cache files have no extension. Only the original JAX checkpoint is a ZIP.
            path = ctx.weights()[0]
            if zipfile.is_zipfile(path):
                return from_jax(_map_bootstapnext(path))
        state = ctx.state_dict(strip="")
        if "lin_proj.weight" not in state:
            return from_jax(state)
        # The JAX file has no learned query table. Reuse the network's deterministic 192 MiB buffer.
        if "query_pos_embed" not in state:
            state["query_pos_embed"] = query_table if query_table is not None else posemb_sincos_2d(SIZE, SIZE, WIDTH)
        return state
    return ctx.state_dict(key="state_dict", strip="tapnext.")


def cast_gemm_weights(net: TAPNext, dtype: torch.dtype) -> None:
    """GEMM weights in `dtype` (autocast casts them to it on every call anyway).

    Norms, tokens, embeddings, the temporal conv, the RG-LRU decay and the biases added after an einsum / matmul stay
    float32 (as upstream's sums).
    """
    for m in net.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            m.to(dtype)
        elif isinstance(m, BlockDiagonalLinear):
            m.w.data = m.w.data.to(dtype)
        elif isinstance(m, MLPBlock):
            w = _t(m.ffw_up.w)
            w.data = w.data.to(dtype)
    for m in net.modules():
        for name in ("in_proj_weight", "in_proj_bias"):
            if hasattr(m, name):
                p = _t(getattr(m, name))
                p.data = p.data.to(dtype)


@eager_in_compile
def _read_frame(frames: Callable[[int], torch.Tensor], index: int) -> torch.Tensor:
    """Read and validate a public video frame outside Dynamo's tensor-only network graph."""
    return frames(index)


def track(  # noqa: PLR0913, PLR0917 - the runner call's arguments plus the autocast dtype
    net: TAPNext,
    frames: Callable[[int], torch.Tensor],
    n: int,
    size: tuple[int, int],
    queries: torch.Tensor,
    amp: torch.dtype | None,
    *,
    eager_frames: bool = False,
    step: Step | None = None,
) -> dict[str, torch.Tensor]:
    """`{"tracks": [T, Q, 2], "visibility": [T, Q]}` of frames `frames(t)` `[1, 3, H, W]` in `[0, 1]`.

    `step(video, qt, point, t, state) -> (yx, visible logit, state)` replaces the network call of one frame.
    """
    scale = _scale(size, queries.device)
    tracks, vis = [], []
    with _region(queries.device, amp):
        point = net.query_embedding(((queries[:, 1:] + 0.5) * scale).flip(-1))
        state = None
        for t in range(n):
            video = _read_frame(frames, t) if eager_frames else frames(t)
            xy, v, state = _track_frame(net, video, queries[:, 0], point, t, state, scale, step)
            tracks.append(xy)
            vis.append(v)
    return {"tracks": torch.cat(tracks), "visibility": torch.cat(vis)}


def track_frames(  # noqa: PLR0913, PLR0917 - as `track`
    net: TAPNext,
    frames: Callable[[int], torch.Tensor],
    n: int,
    size: tuple[int, int],
    queries: torch.Tensor,
    amp: torch.dtype | None,
    step: Step | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """`track`, each frame's `{"tracks": [Q, 2], "visibility": [Q]}` as soon as the frame is there."""
    scale = _scale(size, queries.device)
    with _region(queries.device, amp):
        point = net.query_embedding(((queries[:, 1:] + 0.5) * scale).flip(-1))
    state = None
    for t, video in enumerate(prefetch_tensors(frames, n, queries.device)):
        with _region(queries.device, amp):
            xy, v, state = _track_frame(net, video, queries[:, 0], point, t, state, scale, step)
        yield {"tracks": xy[0], "visibility": v[0]}


def _region(device: torch.device, amp: torch.dtype | None) -> contextlib.AbstractContextManager[object]:
    return torch.autocast(device.type, amp) if amp is not None else contextlib.nullcontext()


def _scale(size: tuple[int, int], device: torch.device) -> torch.Tensor:
    """Input pixels -> network pixels `(x, y)`."""
    return device_tensor((SIZE / size[1], SIZE / size[0]), device=device)


def _track_frame(  # noqa: PLR0913, PLR0917 - the frame, the queries and the recurrent state
    net: TAPNext,
    video: torch.Tensor,
    qt: torch.Tensor,
    point: torch.Tensor,
    t: int,
    state: list | None,
    scale: torch.Tensor,
    step: Step | None,
) -> tuple[torch.Tensor, torch.Tensor, list]:
    """Frame `t` `[1, 3, H, W]`: tracks `[1, Q, 2]` in input pixels, visibility `[1, Q]`, the next state."""
    if video.shape[-2:] != (SIZE, SIZE):
        video = F.interpolate(video, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
    if step is None:
        yx, logit, _, state = net(video * 2 - 1, qt, point, t, state)
    else:
        yx, logit, state = step(video * 2 - 1, qt, point, t, state)
    return yx.flip(-1) / scale - 0.5, logit.sigmoid(), state


class Portable(Runner):
    """Plain PyTorch; fp16 autocast on CUDA as upstream's evaluation (see the module docstring)."""

    streams_video = True

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.amp = torch.float16 if ctx.dtype == "float16" else None
        assign = ctx.device.type == "cuda" and self.amp is not None and ctx.user_weights is None
        if assign:
            # Keep the large matrix weights off CUDA until they have their inference dtype.
            with skipped_init():
                net = TAPNext()
            sd = {
                name: weight.contiguous() for name, weight in load_weights(ctx, query_table=net.query_pos_embed).items()
            }
            load_strict(net, sd, f"{ctx.variant.ref} checkpoint", assign=True)
            cast_gemm_weights(net, torch.float16)
        else:
            net = TAPNext()
            sd = load_weights(ctx, query_table=net.query_pos_embed)
            check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
            net.load_state_dict(sd)
        net.eval().requires_grad_(requires_grad=False)
        net.to_inference_device(ctx.device)
        if self.amp is not None and not assign:
            cast_gemm_weights(net, self.amp)
        self.net = net

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        # A public video can hold numpy or PIL frames: keep conversion outside Dynamo while compiling the network.
        return track(self.net, frames, n, size, queries, self.amp, eager_frames=torch.compiler.is_compiling())

    @host
    def track_frames(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Tracks and visibility of the queries, frame by frame."""
        return track_frames(self.net, frames, n, size, queries, self.amp)

    def module(self) -> torch.nn.Module:
        """The network with the resizing and the frame loop; `forward(video [T, 3, H, W], queries [Q, 3])`."""
        amp = self.amp

        def fn(net: TAPNext, video: torch.Tensor, queries: torch.Tensor) -> dict[str, torch.Tensor]:
            size = (video.shape[-2], video.shape[-1])
            return track(net, lambda t: video[t : t + 1], video.shape[0], size, queries, amp)

        return Forward(self.net, fn)


def _w4(w: torch.Tensor) -> torch.Tensor:
    """A Linear weight `[out, in]` as the fused GEMM's fp16 `[out, in, 1, 1]` channels-last filter."""
    return w.detach().half().reshape(*w.shape, 1, 1).contiguous(memory_format=torch.channels_last)


def _t(x: object) -> torch.Tensor:
    """A submodule attribute that holds a tensor (`nn.Module.__getattr__` is typed `Tensor | Module`)."""
    return cast("torch.Tensor", x)


class _RingState(NamedTuple):
    """A block's hidden state and convolution history in the graph's fixed buffers."""

    hidden: torch.Tensor
    history: torch.Tensor
    order: torch.Tensor
    first: torch.Tensor


class _Live:
    """The state of a `track_frames` clip between two frames."""

    state: list | None = None
    frames = 0


def _reset_state(inputs: tuple[torch.Tensor, ...]) -> None:
    """Reset cached recurrent state in place when starting a new clip."""
    torch._foreach_zero_(inputs[5:])  # batched GPU fill of the recurrent buffers


def _initial_graph_state(video: torch.Tensor, queries: int) -> tuple[torch.Tensor, ...]:
    """Two scalar zeros viewed as the recurrent inputs that GraphCache clones into its owned, dense buffers."""
    state_shape = ((SIZE // PATCH) ** 2 + queries, WIDTH)
    hidden = video.new_zeros((), dtype=torch.float32).expand(state_shape)
    history = video.new_zeros((), dtype=torch.float16).expand(CONV_WIDTH - 1, *state_shape)
    return (hidden, history) * DEPTH


def _recurrent(m: RecurrentBlock) -> Callable[..., Any]:
    """`RecurrentBlock.forward` with fused GEMMs (GELU-tanh epilogue on the gate branch)."""
    from fastforks._optimize.conv_ops import GELU_TANH, lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    wy, by, wx, bx = _w4(m.linear_y.weight), _t(m.linear_y.bias), _w4(m.linear_x.weight), _t(m.linear_x.bias)
    wo, bo = _w4(m.linear_out.weight), _t(m.linear_out.bias)
    cell = m.rg_lru
    weight, bias = _t(m.conv_1d.w), _t(m.conv_1d.b)
    a_param = F.softplus(cell.a_param.detach().float())
    pair = cell.input_gate, cell.a_gate
    gates = (
        torch.cat([_t(g.w) for g in pair], 2).detach().mT.half().contiguous(),
        torch.cat([_t(g.b) for g in pair], 1).detach().float(),
    )

    def forward(
        x: torch.Tensor, cache: tuple[torch.Tensor, torch.Tensor] | _RingState | None, first: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | _RingState]:
        x16 = x.half()
        y = lin(x16, wy, by, act=GELU_TANH)
        x = lin(x16, wx, bx)
        if isinstance(cache, _RingState):
            hidden, history, order, initial = cache
            conv = tapnext_state.history_update(x, weight, bias, order, history)
            value, _ = tapnext_state.recurrent_update(y, conv, gates, a_param, initial, hidden, inplace=True)
            return lin(value, wo, bo), cache
        if x.shape[0] != 1:
            previous = (cache[0], cache[1].float()) if cache is not None else None
            value, (hidden, history) = m.temporal(x.float(), previous, y, lambda v: lin(v.half(), wo, bo), first)
            return value, (hidden, history.half())
        previous, history = cache if cache is not None else (None, None)
        conv, history = tapnext_state.history_eager(x, weight, bias, history)
        value, state = tapnext_state.recurrent_update(y, conv, gates, a_param, first, previous, inplace=False)
        return lin(value, wo, bo), (state, history)

    return forward


def _mlp(m: MLPBlock) -> Callable[[torch.Tensor], torch.Tensor]:
    """`MLPBlock.forward` with fused GEMMs (GELU-tanh epilogue on the gate)."""
    from fastforks._optimize.conv_ops import GELU_TANH, lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    w = _t(m.ffw_up.w).detach()  # [2, C, 4C]
    (wg, wu), (bg, bu) = map(_w4, w.mT), _t(m.ffw_up.b).detach().half().flatten(1)
    wd, bd = _w4(m.ffw_down.weight), _t(m.ffw_down.bias)
    cast("torch.nn.Parameter", m.ffw_up.w).data = w.new_empty(0)  # the merged filter replaces it

    def forward(x: torch.Tensor) -> torch.Tensor:
        x = x.half()
        return lin(lin(x, wg, bg, act=GELU_TANH).mul_(lin(x, wu, bu)), wd, bd)

    return forward


def _block(m: TRecViTBlock, *, last: bool) -> Callable[..., Any]:
    """`TRecViTBlock.forward` with fused GEMMs, SDPA and each residual add in the pass of the norm that follows it.

    A block takes and returns the float32 stream, which it changes in place, with the update still to be added to it.
    The first block gets the stream alone (the network's own buffer), the `last` one adds its update.
    """
    from fastforks._optimize.conv_ops import GELU, lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    ssm = m.ssm_block
    recurrent, mlp = ssm.recurrent_block, ssm.mlp_block
    rms1, rms2 = (_t(n.scale).detach().float() + 1 for n in (ssm.temporal_pre_norm, ssm.channel_pre_norm))
    ln1, ln2, a = m.vit_block.ln_1, m.vit_block.ln_2, m.vit_block.self_attention
    fc1, fc2 = cast("nn.Linear", m.vit_block.mlp[0]), cast("nn.Linear", m.vit_block.mlp[3])
    wqkv, wo, w1, w2 = _w4(a.in_proj_weight), _w4(a.out_proj.weight), _w4(fc1.weight), _w4(fc2.weight)
    bqkv, bo, b1, b2 = _t(a.in_proj_bias), _t(a.out_proj.bias), _t(fc1.bias), _t(fc2.bias)

    def forward(
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor], cache: object, first: torch.Tensor | None = None
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], object]:
        x, y = x if isinstance(x, tuple) else (x, None)
        t, n, c = x.shape
        y, cache = recurrent(add_rms_norm(x, y, rms1, 1e-6), cache, first)
        y = mlp(add_rms_norm(x, y, rms2, 1e-6))
        q, k, v = lin(add_layer_norm(x, y, ln1), wqkv, bqkv).view(t, n, 3, a.heads, -1).permute(2, 0, 3, 1, 4)
        y = lin(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(t, n, c), wo, bo)
        y = lin(lin(add_layer_norm(x, y, ln2), w1, b1, act=GELU), w2, b2)
        return (x.add_(y) if last else (x, y)), cache

    return forward


class Kernels(Portable):
    """The fp16 portable pass with fused GEMMs (bias / GELU / GELU-tanh epilogues)."""

    def __init__(self, ctx: Context) -> None:
        """The portable fp16 network with the fused-GEMM forwards (fp16 filters captured in closures)."""
        super().__init__(ctx)
        tapnext_state.load(ctx.device)
        locotrack_sample.load(ctx.device)
        for m in self.net.modules():
            if isinstance(m, RecurrentBlock):
                m.forward = _recurrent(weakref.proxy(m))  # ty: ignore[invalid-assignment, invalid-argument-type]  # per-instance override
            elif isinstance(m, MLPBlock):
                m.forward = _mlp(m)  # ty: ignore[invalid-assignment]  # per-instance override
        for i, m in enumerate(self.net.blocks):
            m.forward = _block(cast("TRecViTBlock", m), last=i == DEPTH - 1)
        # One graph per query count updates the state in place. When it exists, the first frame resets those same
        # buffers, skipping the eager first frame's separate state allocation. `_lock` isolates each clip.
        self.steps = (
            GraphCache(self._graph_step, graphs=2, capture_warmup=False, measure=False)
            if ctx.params.cuda_graphs
            else None
        )
        self._lock = threading.Lock()
        self._ring_origin = 0  # the first replayed frame in the current clip
        self._in_graph = False  # whether the last frame's state is in the graph's buffers
        self._live: _Live | None = None  # the `track_frames` clip that computed the last frame

    def _graph_step(
        self,
        video: torch.Tensor,
        qt: torch.Tensor,
        point: torch.Tensor,
        t0: torch.Tensor,
        order: torch.Tensor,
        *state: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """One frame, with the same ring order and first-frame flag for every block."""
        first = t0 == 0
        cache = [_RingState(h, history, order, first) for h, history in zip(state[::2], state[1::2], strict=True)]
        yx, logit, _, _ = self.net(video, qt, point, t0, cache)
        return yx, logit

    def _step(  # noqa: PLR0913 - the frame step also handles single-frame clips
        self,
        video: torch.Tensor,
        qt: torch.Tensor,
        point: torch.Tensor,
        t: int,
        state: list | None,
        *,
        capture_first_frame: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list]:
        """`track`'s frame step: from the frame's graph once it is captured, else eager."""
        if self.steps is not None:
            key = (video.device, tuple(video.shape), tuple(qt.shape), torch.is_autocast_enabled(video.device.type))
            static = self.steps.static_inputs(key)
            if static is not None or (
                (state is not None or capture_first_frame) and not self.steps.defer_first_request(key)
            ):
                if state is None or static is None or state[0][0] is not static[5]:
                    # Start rotating when entering a graph from eager state, or on a fresh clip.
                    self._ring_origin = t
                history = CONV_WIDTH - 1
                phase = t - self._ring_origin
                order = device_tensor(tuple((phase + i) % history for i in range(history)), device=video.device)
                t0 = torch.full((), t, dtype=qt.dtype, device=qt.device)
                reset = None
                if state is not None:
                    inputs = tuple(v for pair in state for v in pair)
                elif static is not None:
                    inputs, reset = static[5:], _reset_state
                else:
                    # Capturing frame zero avoids creating an eager frame's dense state just to copy it.
                    # GraphCache recopies the zero views after any capture warm-up and before replay.
                    inputs = _initial_graph_state(video, qt.numel())
                out = self.steps.run(key, video, qt, point, t0, order, *inputs, before_replay=reset)
                static = self.steps.static_inputs(key)
                if out is not None and static is not None:
                    self._in_graph = True
                    return out[0], out[1], list(zip(static[5::2], static[6::2], strict=True))
        yx, logit, _, state = self.net(video, qt, point, t, state)
        self._in_graph = False
        return yx, logit, state

    def _suspend(self) -> None:
        """Move the live clip's state out of the graph's buffers (oldest history first): another clip needs them."""
        live, self._live = self._live, None
        if live is not None and live.state is not None and self._in_graph:
            phase = (live.frames - self._ring_origin) % (CONV_WIDTH - 1)
            live.state = [(hidden.clone(), torch.roll(history, -phase, 0)) for hidden, history in live.state]

    def release_graphs(self) -> None:
        """Free the CUDA graphs, their pool and the state buffers."""
        if self.steps is not None:
            with self._lock:
                self._suspend()
                self.steps.release()

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        with self._lock:
            self._suspend()
            step = partial(self._step, capture_first_frame=sys.platform == "linux" and n > 1)
            return track(self.net, frames, n, size, queries, self.amp, step=step)

    @host
    def track_frames(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Tracks and visibility of the queries, frame by frame; the graph's buffers hold one clip at a time."""
        live = _Live()

        def step(
            video: torch.Tensor, qt: torch.Tensor, point: torch.Tensor, t: int, _: list | None
        ) -> tuple[torch.Tensor, torch.Tensor, list]:
            with self._lock:
                if self._live is not live:
                    self._suspend()
                    self._live = live
                first = sys.platform == "linux"
                yx, logit, state = self._step(video, qt, point, t, live.state, capture_first_frame=first)
                live.state, live.frames = state, t + 1
                # The graph's outputs are its buffers: another clip can overwrite them before the caller reads them.
                return yx.clone(), logit.clone(), state

        return track_frames(self.net, frames, n, size, queries, self.amp, step)

    def module(self) -> torch.nn.Module:
        """No exportable module: the GEMMs are kernel launches."""
        return Runner.module(self)


class Steps(Portable):
    """The MLX pass: one exported step graph (a frame in, its tracks and the new state out) run once per frame.

    One graph serves every video length and is exported once (about 2 s; the whole 24-frame pass as one graph was
    32 s of export, again for every other length). Frame 0 runs the same graph from a zero state with `first` set,
    which is upstream's reset (`RGLRU.forward`). The state stays on MLX between frames (`MlxModule.raw`; copying it
    out and back, 189 MB per frame, was 0.7 s of a 5 s call). The query tokens are computed once, in PyTorch.
    """

    def _step(  # noqa: PLR0913, PLR0917 - the step graph's tensors
        self,
        frame: torch.Tensor,
        t: torch.Tensor,
        qt: torch.Tensor,
        point: torch.Tensor,
        first: torch.Tensor,
        state: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        if frame.shape[-2:] != (SIZE, SIZE):
            frame = F.interpolate(frame, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
        yx, logit, _, state = self.net(frame * 2 - 1, qt, point, t, state, first)
        return yx, logit.sigmoid(), state

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        h, w = size
        scale = torch.tensor((SIZE / w, SIZE / h))  # (x, y)
        qt = queries[:, 0]
        point = self.net.query_embedding(((queries[:, 1:] + 0.5) * scale).flip(-1))
        tokens = (SIZE // PATCH) ** 2 + queries.shape[0]
        state = [(torch.zeros(tokens, WIDTH), torch.zeros(CONV_WIDTH - 1, tokens, WIDTH))] * DEPTH
        from fastforks._core.mlx import to_torch  # noqa: PLC0415 - MLX only

        step = cast("Any", self._step).raw  # the `MlxModule` of `mlx_wrap.port(methods=("_step",))`
        tracks, vis = [], []
        for t in range(n):
            yx, v, state = step(frames(t), torch.tensor(float(t)), qt, point, torch.tensor(t == 0), state)
            tracks.append(to_torch(yx).flip(-1) / scale - 0.5)
            vis.append(to_torch(v))
        return {"tracks": torch.cat(tracks), "visibility": torch.cat(vis)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced.
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(
        Steps, attrs=(), methods=("_step",), release=True, pipeline=True, fp32_inputs=("point", "state")
    )
}
