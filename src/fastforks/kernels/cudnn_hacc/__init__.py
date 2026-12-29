"""fp16 convolutions: on our kernels (`conv_ops.conv_fused`, `Deconv`, `dw_conv`) where they fit, else on cuDNN.

The fused conv adds the rounding errors of its fp16 sums back (cards with full-rate fp32 math: fp32 sums) and takes the
bias, a residual and the activation along in the same pass. Channels off the multiple of 8 are zero-padded for it
(`pads_to_fused`). cuDNN runs what is left, with `conv_ops.epilogue` behind it: small stems, heads with up to 4 outputs,
dilated and thin 3-D convs. The rest is about its plans.

PyTorch asks cuDNN for fp32 sums, which GeForce cards compute at half rate. Here a conv is a cuDNN graph with HALF
compute (FLOAT on the other cards), channels-last in and out; its fp16 sums drift with the number of input channels.
Grouped convs raise ValueError. The graphs go through cuDNN's backend API by ctypes (`_backend`), on the `libcudnn.so.9`
PyTorch loaded: no extra package.

Nothing is compiled or tuned per size: the first precompiled plan in cuDNN's heuristic order runs, without engines 0
(reference, very slow), 8 (crashes on sm_120) and 28 (legacy, slow on 3x1 convs). Without such a plan PyTorch's conv
runs, counted in `fastforks._core.kernels.fallbacks()`. cuDNN itself starts, and is tested on one small conv, when the
first plan of the process is needed: many models never need one.

cuDNN older than 9.10 (JetPack 6's 9.3 on a Jetson Orin) runs every conv but the transposed ones, and its first plan is
poor: all precompiled plans and torch's conv are timed on a geometry's first call and the fastest stays (`_fastest`;
under a CUDA graph capture, which cannot time: the first plan). Deep 3-D convs are timed on `TUNE_DEPTH` slices, and of
a large 2-D conv's ~36 plans only those that are fast on a part of an image run in full (`_likely`; FILM at 1080p on an
Orin Nano: 24 s for 77 convs instead of 127, with plans as fast). Where our fused conv fits it is timed too, against the
fastest of those with its epilogue (`_fused_wins`): on an Orin Nano it takes 0.6-1.05x the time for 1x1 and 5x5 convs,
0.7-1.4x for 3x3 ones.

AMD GPUs have no cuDNN: there PyTorch's conv (MIOpen) runs what our kernels do not take.

A geometry (shapes + strides) gets its plan on its first call, so every call of a model returns the same output. The
`MAX_PLANS` last used ones are kept, each with the variant packs (data + workspace pointers) of its last `_PACKS` calls:
a call with the same buffers costs one `cudnnBackendExecute`.
"""

from __future__ import annotations

import functools
import itertools
import logging
import math
import threading
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.half import half_forward
from fastforks._core.kernels import (
    cuda_device,
    current_stream,
    half_rate_fp32_acc,
    note_fallback,
)
from fastforks._core.patch import base_type, is_base, override, reachable
from fastforks.kernels import dw_conv, fvm_conv
from fastforks.kernels.cudnn_hacc import _backend

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

_NAME = "cudnn_hacc"
log = logging.getLogger(__name__)

_SKIP_ENGINES = (0, 8, 28)
MAX_PLANS = 512
CAPTURE_AFTER = 3  # eager model calls of a shape before models that replay CUDA graphs capture it
_PACKS = 16  # variant packs kept per plan (a geometry used at several places of a model: one per place)
TUNE_REPS = 2  # timed runs per plan of a tuned geometry (after one warm-up run)
TUNE_SLACK = 1.05  # a tuned geometry keeps the first plan in heuristic order at most this much slower than the fastest
_FP32: dict[int, bool] = {}
_TUNE_ALL_BELOW = 91000  # cuDNN older than this (JetPack 6's 9.3): every conv is tuned, see the module docstring
TUNE_DEPTH = 16  # a deeper tuned 3D conv is timed on its first this many slices
TUNE_MACS = 1e10  # a tuned 2D conv this large (2 ms on an Orin Nano) runs only its likely plans in full (`_likely`)
TUNE_PART, TUNE_ROWS, TUNE_TOP = 8, 32, 4  # ... picked on 1/8 of an image's rows, at least 32: the 4 fastest there


def _fp32(device: torch.device) -> bool:
    """Whether `device`'s convs compute in FLOAT: every card but GeForce, where it is free (`half_rate_fp32_acc`)."""
    d = cuda_device(device).index
    on = _FP32.get(d)
    if on is None:
        on = _FP32[d] = not half_rate_fp32_acc(device)
    return on


class _Plan:
    """A built plan: the backend plan, its workspace bytes, output shape, name and its last variant packs."""

    __slots__ = ("cfg", "engine", "out_shape", "packs", "plan", "workspace")

    def __init__(
        self, plan: _backend.Desc, workspace: int, out_shape: list[int], cfg: _backend.Desc, engine: int
    ) -> None:
        """`plan` from `_backend.plan` of the engine config `cfg` (engine index `engine`)."""
        self.plan, self.workspace, self.out_shape, self.cfg, self.engine = plan, workspace, out_shape, cfg, engine
        self.packs: dict[tuple[int, ...], _backend.Desc] = {}

    @property
    def name(self) -> str:
        """The plan's name as the cuDNN frontend gives it (`eng<index>_k<knob>=<value>...`)."""
        return _backend.name(self.engine, _backend.knobs(self.cfg))

    def run(self, handle: _backend.Handle, pointers: tuple[int, ...]) -> None:
        """Execute on `(x, w, y, workspace)` device pointers (the caller holds the instance lock)."""
        vp = self.packs.get(pointers)
        if vp is None:
            vp = self.packs[pointers] = _backend.pack(pointers)
            if len(self.packs) > _PACKS:
                del self.packs[next(iter(self.packs))]
        _backend.execute(handle, self.plan, vp)


@functools.lru_cache(maxsize=4096)
def fits_fused(
    shape: tuple[int, ...], dilation: tuple[int, ...], padding: tuple[int, ...], stride: tuple[int, ...]
) -> bool:
    """Whether the fused conv takes a weight of this shape.

    Channels in multiples of 8, at most 21 taps per axis if it pads, no dilated 3-D convs.

    Over the 6242 such 2-D convs of 146 models it takes 0.91x the time of cuDNN's conv and the passes behind it, in
    replayed CUDA graphs on an RTX 5060 Ti. Small filters without such a pass can be slower: up to 0.1 ms for a whole
    model. 3-D convs with few channels (16 -> 16: 1.6x the time) stay on cuDNN, the others take 0.84x its time; the
    3x3x3 ones without a stride have a kernel of their own (`conv_ops.fits_brick`, 0.3-0.9x).
    """
    k, c, *size = shape
    if c % 8 or k % 8 or (max(size) > 21 and any(padding)):  # noqa: PLR2004
        return False
    if len(size) == 2:  # noqa: PLR2004 - 2-D
        return True
    if max(dilation) > 1:
        return False
    if torch.version.hip:  # what is left goes to PyTorch: 16 -> 16 at 24 x 128 x 188 7 ms, ours 0.1
        return True
    brick = conv_ops().fits_brick(shape, padding, stride)
    return k * c > 512 or (c == 8 and math.prod(shape) >= 1024) or brick  # noqa: PLR2004


@functools.lru_cache(maxsize=4096)
def pads_to_fused(shape: tuple[int, ...], padding: tuple[int, ...], *, more: bool, exact: bool = False) -> bool:
    """Whether an undilated or 2-D conv with channels off the multiple of 8 is faster on the fused conv, zero-padded.

    `more`: a bias, activation or residual follows, for which cuDNN needs a second pass. Fitted on the 440 such convs of
    244 models (replayed CUDA graphs, RTX 5060 Ti): 86 ms on cuDNN, 59 ms with this rule, 56 ms with the best choice for
    each. What stays: heads with few outputs, and stems (not patch embeddings) and 1x1 convs that cost no more than the
    copy of their input.
    3-D: the 3x3x3 convs, twice as fast (28 -> 14 channels at 120 x 160 x 104: 0.87 instead of 1.51 ms). `exact`: all
    1x1 convs, else they are a cuBLAS GEMM that allocates a 32 MB workspace.
    """
    k, c, *size = shape
    if (max(size) > 21 and any(padding)) or not (k % 8 or c % 8):  # noqa: PLR2004
        return False
    if len(size) == 3:  # noqa: PLR2004 - 3-D
        return min(size) > 1 and c > 2  # noqa: PLR2004
    taps = math.prod(size)
    if (exact and taps == 1) or (torch.version.hip and taps > 1):  # no cuDNN: 32 -> 1 at 540 x 960 365 us, ours 107
        return True
    if c % 8 == 0:
        return k > 4 or c >= 128  # noqa: PLR2004
    if k < 8:  # noqa: PLR2004 - cuDNN takes 2-10x as long
        return taps > 1
    return (k * taps >= 400 or k >= 256) and (c > 8 or (c > 2 and (more or taps > 49)))  # noqa: PLR2004


def _padded(w: torch.Tensor, b: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
    """`w` and `b` with zero channels up to a multiple of 8, kept on `w` (now a view of them) until one changes."""

    def key() -> list[tuple[int, int]]:
        return [(t.data_ptr(), 0 if t.is_inference() else t._version) for t in (w, b) if t is not None]  # noqa: SLF001

    kept = vars(w).get("_padded")
    if kept is None or kept[0] != key():
        k, c = w.shape[:2]
        with torch.inference_mode(False):  # a parameter takes no inference tensor as its data
            wide = F.pad(w.detach(), (0, 0) * (w.dim() - 2) + (0, -c % 8, 0, -k % 8))
            wide = wide.contiguous(memory_format=_memory_format(w.dim()))
            if not w.is_inference():
                w.data = wide[:k, :c]
        kept = vars(w)["_padded"] = (key(), wide, None if b is None else F.pad(b, (0, -k % 8)))
    return kept[1:]


class _Geometry(NamedTuple):
    """How a conv slides."""

    padding: tuple[int, ...]
    stride: tuple[int, ...]
    dilation: tuple[int, ...]


class CudnnHalfConv:
    """Plan cache and handle of one process.

    Attributes:
        tag: `cudnn_hacc@cudnn<backend version>`, on AMD GPUs `cudnn_hacc@miopen`.
    """

    def __init__(self) -> None:
        """Check cuDNN's version.

        Raises:
            KernelUnavailableError: cuDNN's library (`libcudnn.so.9`) cannot be loaded or is older than
                `_backend.MIN_VERSION`.
        """
        self._plans: dict[tuple[Any, ...], _Plan | None] = {}  # insertion order = LRU order
        self._wins: dict[tuple[Any, ...], bool] = {}  # `_fused_wins` of each geometry and what follows it
        self._stream = -1  # the stream the handle is bound to
        # the handle's stream binding + execute, and the plan cache, are shared by all threads (tuning runs convs in it)
        self._lock = threading.RLock()
        if torch.version.hip:
            self.tag, self._tune_all = "cudnn_hacc@miopen", False
            return
        try:
            v = _backend.version()
            if v < _backend.MIN_VERSION:
                raise KernelUnavailableError(
                    _NAME,
                    f"needs cuDNN >= {_backend.version_str(_backend.MIN_VERSION)}, torch loaded cuDNN "
                    f"{_backend.version_str(v)}: install a newer torch (or its nvidia-cudnn-cu12/13 wheel)",
                )
            self.tag = f"cudnn_hacc@cudnn{v}"
            self._tune_all = v < _TUNE_ALL_BELOW
        except (OSError, AttributeError, _backend.CudnnError) as e:
            raise KernelUnavailableError(_NAME, f"cuDNN 9's backend API is not usable: {e}") from e

    @functools.cached_property
    def handle(self) -> _backend.Handle:
        """The cuDNN handle, made for the first plan (its start-up takes about 0.1 s)."""
        return _backend.create_handle()

    def _build(self, x: torch.Tensor, w: torch.Tensor, g: _Geometry, *, tune: bool = False) -> _Plan | None:
        """The first precompiled plan in cuDNN's heuristic order for a channels-last output, None without any.

        `tune`: the fastest of all (`_fastest`), None if torch's own conv is.
        """
        _check_geometry(x, w, g)
        mf = _memory_format(x.dim())
        # to time plans in it, else for its strides
        out = torch.empty(_out_shape(x, w, g), device=x.device if tune else "meta", dtype=x.dtype, memory_format=mf)
        try:
            graph = self._graph(x, w, out, g)
        except _backend.CudnnError as e:  # no half-compute graph for this geometry
            log.debug("cudnn_hacc: no half-compute graph for %s * %s: %s", tuple(x.shape), tuple(w.shape), e)
            return None
        shape = list(out.shape)
        if not tune:  # finalizing one config takes ~0.1 ms, all ~40 of them ~1.3 ms
            a = _backend.HEUR_A
            queries = ((a, 1), (a, 4), (a, None), (_backend.HEUR_FALLBACK, None))
            return next((e for mode, limit in queries for e in self._usable(graph, shape, mode, limit)), None)
        plans: list[_Plan] = []
        for e in self._usable(graph, shape, _backend.HEUR_A, None):
            if not plans or e.workspace <= plans[0].workspace:  # tuning does not raise the first call's peak memory
                plans.append(e)
        depth = max(TUNE_DEPTH, g.dilation[0] * w.shape[2])
        if x.dim() == 5 and x.shape[2] > depth:  # noqa: PLR2004 - NCDHW: time a slab of it
            best = self._plan(_dense(x[:, :, :depth], mf), w, g)
            if best is None:
                return None
            if named := [e for e in plans if e.name == best.name]:
                return named[0]
        if x.dim() == 4 and math.prod(w.shape[1:]) * out.numel() >= TUNE_MACS:  # noqa: PLR2004 - NCHW
            plans = self._likely(plans, x, w, g)
        return self._fastest(plans, x, w, out, g)

    def _graph(self, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, g: _Geometry) -> _backend.Desc:
        """The conv as a cuDNN graph (`y`: for its shape and strides)."""
        return _backend.op_graph(
            self.handle,
            *((list(t.shape), list(t.stride())) for t in (x, w, y)),
            padding=g.padding,
            stride=g.stride,
            dilation=g.dilation,
            fp32=_fp32(x.device),
        )

    def _likely(self, plans: list[_Plan], x: torch.Tensor, w: torch.Tensor, g: _Geometry) -> list[_Plan]:
        """The `plans` worth a run in full, in their order: the `TUNE_TOP` fastest on the first rows of the first image.

        Each runs there once. A plan that cuDNN does not list for so few rows stays.
        """
        rows = max(x.shape[2] // TUNE_PART, TUNE_ROWS, 2 * g.dilation[0] * w.shape[2])
        part = _dense(x[:1, :, : rows + -rows % 8], torch.channels_last)
        y = torch.empty(_out_shape(part, w, g), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
        wanted, runs = {e.name for e in plans}, []  # `runs` keeps the plans until the GPU is done
        for e in self._usable(self._graph(part, w, y, g), list(y.shape), _backend.HEUR_A, None):
            if e.name in wanted:
                start, end = _events()
                start.record()
                self._execute(e, part, w, y)
                end.record()
                runs.append((e, start, end))
        torch.cuda.current_stream().synchronize()
        ms = {e.name: start.elapsed_time(end) for e, start, end in runs}
        slow = set(sorted(ms, key=ms.__getitem__)[TUNE_TOP:])
        return [e for e in plans if e.name not in slow]

    def _usable(self, graph: _backend.Desc, y_shape: list[int], mode: int, limit: int | None) -> Iterator[_Plan]:
        """The precompiled plans of the first `limit` (None: all) configs of cuDNN's heuristic `mode`, in its order."""
        try:
            cfgs = _backend.heuristics(graph, mode, limit)
        except _backend.CudnnError as e:
            log.debug("cudnn_hacc: heuristics %s found no plan: %s", mode, e)
            return
        for cfg in cfgs:
            try:
                engine, notes = _backend.engine_info(cfg)
                if engine in _SKIP_ENGINES or _backend.RUNTIME_COMPILATION in notes:
                    continue
                p, ws = _backend.plan(self.handle, cfg)
            except _backend.CudnnError:
                continue
            yield _Plan(p, ws, y_shape, cfg, engine)

    def _fastest(
        self, plans: list[_Plan], x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, g: _Geometry
    ) -> _Plan | None:
        """The first of `plans` within `TUNE_SLACK` of the fastest (timed in `y`), None if torch's conv is faster."""
        times = []
        torch_conv = functools.partial(_torch_conv, x, w, None, g)
        for run in (*(functools.partial(self._execute, e, x, w, y) for e in plans), torch_conv):
            start, end = _events()
            run()  # warm-up
            start.record()
            for _ in range(TUNE_REPS):
                run()
            end.record()
            times.append((start, end))
        torch.cuda.current_stream().synchronize()
        *ms, torch_ms = (start.elapsed_time(end) for start, end in times)
        limit = min(TUNE_SLACK * min(ms, default=0.0), torch_ms)
        return next((e for e, t in zip(plans, ms, strict=True) if t <= limit), None)

    def _plan(self, x: torch.Tensor, w: torch.Tensor, g: _Geometry) -> _Plan | None:
        """The geometry's plan, built on its first call; None: torch's conv runs it."""
        key = (x.shape, w.shape, w.stride(), g, x.device.index)
        with self._lock:
            if key in self._plans:
                e = self._plans.pop(key)
            else:
                eager = not torch.cuda.is_current_stream_capturing()
                e = None if eager and not _works(x.device) else self._build(x, w, g, tune=self._tune_all and eager)
            self._plans[key] = e  # most recently used last
            if len(self._plans) > MAX_PLANS:
                del self._plans[next(iter(self._plans))]
        if e is None and not self._tune_all:
            note_fallback(_NAME, f"conv {tuple(x.shape)} {tuple(w.shape)}")
        return e

    def _run(self, x: torch.Tensor, w: torch.Tensor, g: _Geometry) -> torch.Tensor | None:
        """The conv by cuDNN, channels-last; None: torch's conv has to run."""
        if not x.shape[0]:
            shape, mf = _out_shape(x, w, g), _memory_format(x.dim())
            return torch.empty(shape, device=x.device, dtype=x.dtype, memory_format=mf)
        e = None if torch.version.hip else self._plan(x, w, g)
        if e is None:
            return None
        y = torch.empty(e.out_shape, device=x.device, dtype=x.dtype, memory_format=_memory_format(x.dim()))
        self._execute(e, x, w, y)
        return y

    def _execute(self, e: _Plan, x: torch.Tensor, w: torch.Tensor, y: torch.Tensor) -> None:
        stream = current_stream()
        # The workspace comes from the caching allocator per call (under capture: the graph's pool, alive as long as the
        # graph). Steady state reuses the same block, so the variant pack still hits; a workspace cached per stream
        # stayed resident at the largest plan's size and raised the peak. A plan without workspace gets a null pointer.
        # Held until the launch, or another thread on this stream could be given it before.
        ws = torch.empty(e.workspace, device=x.device, dtype=torch.uint8) if e.workspace else None
        with self._lock:
            if stream != self._stream:
                _backend.set_stream(self.handle, stream)
                self._stream = stream
            e.run(self.handle, (x.data_ptr(), w.data_ptr(), y.data_ptr(), 0 if ws is None else ws.data_ptr()))

    def _fused_wins(  # noqa: PLR0913 - a conv and what follows it
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        g: _Geometry,
        *,
        res: torch.Tensor | None,
        act: int,
        after: bool,
        exact: bool,
        affine: tuple[float, float],
    ) -> bool:
        """Whether the fused conv beats cuDNN's tuned one and its epilogue, timed on the first call of a geometry.

        Under a CUDA graph capture, which cannot time, a geometry that has not been timed takes the fused conv.
        """
        key = (x.shape, w.shape, g, b is None, res is None, act, after, exact, affine, x.device.index)
        with self._lock:
            won = self._wins.get(key)
            if won is not None:
                return won
            if torch.cuda.is_current_stream_capturing() or not x.shape[0]:
                return True
            args, kwargs = (x, w, b, *g), {"res": res, "act": act, "after": after, "exact": exact, "affine": affine}
            events: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = [[], []]
            for rep in range(1 + TUNE_REPS):  # one warm-up (it builds cuDNN's plan), then in turns: the clock may move
                for fused in (True, False):
                    self._wins[key] = fused  # what `conv` reads
                    start, end = _events()
                    start.record()
                    self.conv(*args, **kwargs)
                    end.record()
                    if rep:
                        events[fused].append((start, end))
            torch.cuda.current_stream().synchronize()
            cudnn, ours = (min(start.elapsed_time(end) for start, end in e) for e in events)
            self._wins[key] = ours <= cudnn
            if len(self._wins) > MAX_PLANS:
                del self._wins[next(iter(self._wins))]
            return self._wins[key]

    def conv(  # noqa: PLR0913, PLR0917 - the conv geometry
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor | None,
        padding: Sequence[int],
        stride: Sequence[int],
        dilation: Sequence[int] | None = None,
        *,
        res: torch.Tensor | None = None,
        act: int = 0,
        out: torch.Tensor | None = None,
        after: bool = False,
        exact: bool = False,
        affine: tuple[float, float] = (1.0, 0.0),
    ) -> torch.Tensor:
        """`act(conv(x, w) + b (+ res)) * affine[0] + affine[1]`, fp16 (groups 1), channels-last; `x` any layout.

        `res`: a tensor of the output's shape; `act`: a code of `conv_ops`; `after`: `relu(act(...) + res)` instead. The
        fused conv does all of it in one pass (`fits_fused`); behind a cuDNN conv `conv_ops.epilogue` is a second one.
        `out`: a channels-last tensor or a channel slice of one, written and returned. `exact`: 2-D convs with rounding
        errors close to PyTorch's fp32 sums (1.7 times as large instead of 3 times, in 0.75 of the time), for features
        that are matched.
        """
        mf = _memory_format(x.dim())
        _check_inputs(x, w)
        g = _Geometry(tuple(padding), tuple(stride), tuple(dilation or (1,) * (w.dim() - 2)))
        if x.data_ptr() % 16:
            x = x.clone(memory_format=mf)
        shape = w.shape
        fused = x.shape[1] == shape[1]  # `_check_geometry` reports channels that do not fit
        if fused and self._tune_all:
            fused = self._fused_wins(x, w, b, g, res=res, act=act, after=after, exact=exact, affine=affine)
        if fused and fits_fused(shape, g.dilation, g.padding, g.stride):
            if not w.is_contiguous(memory_format=mf):
                with torch.inference_mode(False):  # a parameter takes no inference tensor as its data
                    w.data = w.detach().contiguous(memory_format=mf)  # once: the caller's weight
            if b is not None and (b.data_ptr() % 16 or not b.is_contiguous()):
                b = b.clone(memory_format=torch.contiguous_format)
            return conv_ops().conv_fused(
                x, w, b, res, padding, stride, act, g.dilation, out=out, after=after, exact=exact, affine=affine
            )
        more, flat = b is not None or res is not None or act != 0, w.dim() == 4 or max(g.dilation) == 1  # noqa: PLR2004
        if fused and flat and pads_to_fused(shape, g.padding, more=more, exact=exact):  # `flat`: no dilated 3-D ones
            k, (w, b) = shape[0], _padded(w, b)
            y = first_channels(conv_ops().conv_fused(
                pad8(x), w, b, None if res is None else pad8(res), padding, stride, act, dilation=g.dilation,
                out=out if k % 8 == 0 else None, after=after, exact=exact, affine=affine,
            ), k)  # fmt: skip
            return y if out is None or k % 8 == 0 else out.copy_(y)
        x = _dense(x, mf)
        y = None if exact else self._run(x, w, g)
        if y is None:  # torch's cuDNN conv adds a bias in a pass of its own, its GEMM takes it along
            late = None if _pointwise(x, w, g) else b
            y, b = _torch_conv(x, w, b if late is None else None, g).contiguous(memory_format=mf), late
        if b is res is out is None and not act and affine == (1.0, 0.0):
            return y
        return conv_ops().epilogue(y, b, res, act, after=after, out=y if out is None else out, affine=affine)


def _torch_conv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, g: _Geometry) -> torch.Tensor:
    """The conv as torch runs it (fp32 accumulation); a pointwise conv as a cuBLAS GEMM over the channels.

    PyTorch's cuDNN path costs ~1-3 ms of host time on the first call of a new 1x1 shape, a GEMM ~10 us.
    """
    nd = x.dim()
    if _pointwise(x, w, g):
        xm = x.permute(0, *range(2, nd), 1).reshape(-1, x.shape[1])  # a view for channels-last x
        wm = w.reshape(w.shape[0], w.shape[1]).t()
        y = torch.mm(xm, wm) if b is None else torch.addmm(b, xm, wm)
        return y.view(x.shape[0], *x.shape[2:], w.shape[0]).permute(0, nd - 1, *range(1, nd - 1))
    conv = F.conv2d if nd == 4 else F.conv3d  # noqa: PLR2004 - NCHW
    return conv(x, w, b, g.stride, g.padding, g.dilation)


def _pointwise(x: torch.Tensor, w: torch.Tensor, g: _Geometry) -> bool:
    return math.prod(w.shape[2:]) == 1 and w.shape[1] == x.shape[1] and not any(g.padding) and set(g.stride) == {1}


def _check_inputs(x: torch.Tensor, w: torch.Tensor) -> None:
    """Plans are built for fp16 data: other dtypes must not reuse (or build) them."""
    if x.dtype != torch.float16 or w.dtype != torch.float16:
        msg = f"cudnn_hacc runs fp16 only, got {x.dtype} * {w.dtype}"
        raise TypeError(msg)


def _out_shape(x: torch.Tensor, w: torch.Tensor, g: _Geometry) -> list[int]:
    """`[N, K, *spatial]` of a conv (`w` = `[K, C, ...]`)."""
    sizes = zip(x.shape[2:], w.shape[2:], g.padding, g.stride, g.dilation, strict=True)
    return [x.shape[0], w.shape[0], *((n + 2 * p - d * (k - 1) - 1) // s + 1 for n, k, p, s, d in sizes)]


def _check_geometry(x: torch.Tensor, w: torch.Tensor, g: _Geometry) -> None:
    """Raise for a geometry the graphs do not describe (groups != 1, wrong ranks, an empty output).

    Instead of a wrong result; runs when a geometry's plan is built.
    """
    if (
        x.dim() != w.dim()
        or x.shape[1] != w.shape[1]
        or any(len(v) != w.dim() - 2 for v in g)
        or min(*g.padding, *(v - 1 for v in (*g.stride, *g.dilation))) < 0
        or min(_out_shape(x, w, g)) < 1
    ):
        msg = (
            f"cudnn_hacc: unsupported geometry x {list(x.shape)} * w {list(w.shape)}, {g} (groups 1 only: x needs"
            f" {w.shape[1]} channels)"
        )
        raise ValueError(msg)


def _memory_format(dim: int) -> torch.memory_format:
    return torch.channels_last if dim == 4 else torch.channels_last_3d  # noqa: PLR2004 - NCHW


def _events() -> tuple[torch.cuda.Event, torch.cuda.Event]:
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def _dense(x: torch.Tensor, mf: torch.memory_format) -> torch.Tensor:
    """`x` packed channels-last at a 16-byte aligned address (cuDNN raises on others), copied only if it is not."""
    x = x.contiguous(memory_format=mf)
    return x.clone() if x.data_ptr() % 16 else x


def pad8(x: torch.Tensor) -> torch.Tensor:
    """`x` channels-last, its channels zero-padded to a multiple of 8 (`x` itself if they are one)."""
    n, c, *size = x.shape
    if c % 8 == 0:
        return x
    if (wide := vars(x).get("_wide")) is not None:
        return wide
    if c < 8 and x.dim() == 4 and x.is_contiguous():  # noqa: PLR2004 - an image: one pass
        return conv_ops().input_nhwc8(x)
    y = torch.empty((n, c + -c % 8, *size), device=x.device, dtype=x.dtype, memory_format=_memory_format(x.dim()))
    y[:, c:] = 0
    y[:, :c] = x
    return y


def first_channels(y: torch.Tensor, k: int) -> torch.Tensor:
    """The first `k` channels of a padded conv's output `y`; `pad8` gives `y` back."""
    if y.shape[1] == k:
        return y
    x: Any = y[:, :k]
    x._wide = y  # noqa: SLF001 - our attribute (`_base` is None under inference mode)
    return x


def cat(maps: Sequence[torch.Tensor], dim: int = 1) -> torch.Tensor:
    """`torch.cat` of maps for a routed conv: fp16, channels-last and zero-padded as `pad8` does it, in one pass."""
    if dim != 1:
        msg = f"cat joins channels, got dim {dim}"
        raise ValueError(msg)
    n, _, h, w = maps[0].shape
    sizes = [m.shape[1] for m in maps]
    c = sum(sizes)
    cl = torch.channels_last
    y = torch.empty((n, c + -c % 8, h, w), device=maps[0].device, dtype=torch.float16, memory_format=cl)
    for part, m in zip(y.split([*sizes, -c % 8], 1), maps, strict=False):
        conv_ops().copy_into(part, m)
    y[:, c:] = 0
    return first_channels(y, c)


def reorder_inputs(conv: torch.nn.Conv2d, sizes: Sequence[int], order: Sequence[int]) -> None:
    """Make `conv` take the maps of `sizes` channels in another `order`, before `route_convs`.

    `cat` copies a map 4 channels at a time if a multiple of 4 comes before it: small odd maps belong at the end.
    """
    parts = conv.weight.data.split(list(sizes), 1)
    conv.weight.data = torch.cat([parts[i] for i in order], 1)


def pad_weight(conv: torch.nn.Conv2d) -> None:
    """Zero channels up to multiples of 8 in the weight and bias of `conv`, before `route_convs`.

    It then takes `pad8(x)` and returns its channels and zeros. For convs that `pads_to_fused` leaves to cuDNN.
    """
    k, c = conv.weight.shape[:2]
    conv.weight.data = F.pad(conv.weight.data, (0, 0, 0, 0, 0, -c % 8, 0, -k % 8))
    if conv.bias is not None:
        conv.bias.data = F.pad(conv.bias.data, (0, -k % 8))


def capture_after() -> int:
    """Eager calls of a shape before a model that replays CUDA graphs captures it (`shared.cuda_graphs`).

    A capture does not change the math; deferring it to the 4th call keeps calls
    2-3 of a size (a stream of new sizes: each 1-3 times) from paying a capture they never replay.
    """
    return CAPTURE_AFTER


@functools.cache
def conv_ops() -> Any:  # noqa: ANN401 - a module
    """`fastforks._optimize.conv_ops`, imported late: `_optimize` imports this module's callers."""
    from fastforks._optimize import conv_ops  # noqa: PLC0415

    return conv_ops


@functools.cache
def _instance() -> CudnnHalfConv:
    return CudnnHalfConv()


@functools.cache
def _works(device: torch.device) -> bool:
    """Whether a 3x3 conv through a half-compute plan gives PyTorch's result; else its convs run, after a warning."""
    with torch.cuda.device(device):
        rng = torch.Generator(device).manual_seed(0)
        x = torch.randn(1, 16, 8, 8, device=device, generator=rng).half().contiguous(memory_format=torch.channels_last)
        w = torch.randn(16, 16, 3, 3, device=device, generator=rng).half().contiguous(memory_format=torch.channels_last)
        conv, reason = _instance(), "no half-compute plan for a 3x3 fp16 conv"
        try:
            e = conv._build(x, w, _Geometry((1, 1), (1, 1), (1, 1)))  # noqa: SLF001 - same module
            if e is not None:
                y = torch.empty_like(x)
                conv._execute(e, x, w, y)  # noqa: SLF001 - same module
                # the reference on the CPU: a first fp32 cuDNN conv would load kernels the model may never use (~30 ms)
                want = F.conv2d(x.cpu().float(), w.cpu().float(), padding=1)
                close = torch.allclose(y.cpu().float(), want, atol=0.25)
                reason = "" if close else "a 3x3 fp16 conv gave a wrong result"
        except Exception as err:  # noqa: BLE001 - any cuDNN failure here means kernels cannot run
            reason = f"{type(err).__name__}: {err}"
        if reason:
            arch = "sm_{}{}".format(*torch.cuda.get_device_capability(device))
            log.warning("%s does not work on %s (%s), some convolutions run slower: %s", conv.tag, arch, device, reason)
        return not reason


def load(device: torch.device) -> CudnnHalfConv:
    """Return the process-wide instance.

    Raises:
        KernelUnavailableError: Not a CUDA device, our conv kernels do not run on it, or cuDNN is missing or too old.
    """
    if device.type != "cuda":
        raise KernelUnavailableError(_NAME, f"needs a CUDA device, got {device}")
    fvm_conv.load(device)
    return _instance()


def conv_relu(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, stride: Sequence[int], padding: Sequence[int]
) -> torch.Tensor:
    """`relu(conv(x, w) + b)` by PyTorch, on NVIDIA GPUs in one cuDNN call."""
    if torch.version.hip:
        return F.relu_(F.conv2d(x, w, b, stride, padding))
    return torch.cudnn_convolution_relu(x, w, b, stride, padding, (1, 1), 1)


def conv_half_acc(  # noqa: PLR0913, PLR0917 - the conv geometry
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    padding: Sequence[int],
    stride: Sequence[int],
    dilation: Sequence[int] | None = None,
    *,
    res: torch.Tensor | None = None,
    act: int = 0,
    out: torch.Tensor | None = None,
    after: bool = False,
    exact: bool = False,
    affine: tuple[float, float] = (1.0, 0.0),
) -> torch.Tensor:
    """`CudnnHalfConv.conv` of the process-wide instance."""
    return _instance().conv(
        x, w, b, padding, stride, dilation, res=res, act=act, out=out, after=after, exact=exact, affine=affine
    )


def _bordered(x: torch.Tensor, padding: Sequence[int], mode: str) -> torch.Tensor:
    """`x` padded by "reflect" or "replicate", channels-last (PyTorch's kernels for it are slow on that layout)."""
    (n, c, h, w), (ph, pw) = x.shape, padding
    if mode == "reflect" and (h <= ph or w <= pw):
        msg = f"reflect padding {ph, pw} needs a larger map than {h, w}"
        raise ValueError(msg)
    o = torch.empty((n, c, h + 2 * ph, w + 2 * pw), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    conv_ops().copy_into(o[:, :, ph : ph + h, pw : pw + w], x)
    for dim, p in ((2, ph), (3, pw)):  # rows, then columns with the corners
        if p == 0:
            continue
        size = o.shape[dim]
        for side, edge, inner in ((0, p, p + 1), (size - p, size - p - 1, size - 2 * p - 1)):
            border = o.narrow(dim, inner, p).flip(dim) if mode == "reflect" else o.narrow(dim, edge, 1)
            o.narrow(dim, side, p).copy_(border)
    return o


def module_conv(  # noqa: PLR0913 - the epilogue's options
    conv: torch.nn.Conv2d,
    x: torch.Tensor,
    *,
    res: torch.Tensor | None = None,
    act: int = 0,
    after: bool = False,
    out: torch.Tensor | None = None,
    affine: tuple[float, float] = (1.0, 0.0),
) -> torch.Tensor:
    """`act(conv(x) (+ res))` as `conv_half_acc` on `x.half()` (into `out`), for `override(conv, module_conv)`.

    `after`: `relu(act(conv(x)) + res)` instead. The exact sums if `route_convs(..., exact=True)` marked the module.
    """
    x, padding = x.half(), cast("tuple[int, ...]", conv.padding)
    if conv.padding_mode != "zeros":
        x, padding = _bordered(x, padding, conv.padding_mode), (0, 0)
    return conv_half_acc(
        x,
        conv.weight,
        conv.bias,
        padding,
        conv.stride,
        conv.dilation,
        res=None if res is None else res.half(),
        act=act,
        out=out,
        after=after,
        exact=vars(conv).get("_exact", False),
        affine=affine,
    )


def fuse_deconv(m: Any, *, exact: bool = False) -> bool:  # noqa: ANN401 - a `ConvTranspose2d` / `3d`
    """Pack the fp16 weight of a transposed conv for the fused kernel (`m._deconv`); False: it does not fit."""
    if hasattr(m, "_deconv"):
        return True
    ops = conv_ops()
    if m.groups > 1 or max(m.dilation) > 1 or not ops.Deconv.fits(m.weight, m.padding, m.stride):
        return False
    m._deconv = ops.Deconv(m.weight, m.padding, m.stride, m.output_padding, exact=exact)  # noqa: SLF001
    m.weight.data = m._deconv.parts[0][0]  # noqa: SLF001 - frees the module's copy
    return True


def module_deconv(
    deconv: Any,  # noqa: ANN401 - a `ConvTranspose2d` / `3d`
    x: torch.Tensor,
    *,
    res: torch.Tensor | None = None,
    act: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`module_conv` of a transposed conv that `fuse_deconv` has prepared."""
    return deconv._deconv(x.half(), deconv.bias, None if res is None else res.half(), act, out=out)  # noqa: SLF001


def fuse_depthwise(m: Any) -> bool:  # noqa: ANN401 - a `Conv2d`
    """Order the fp16 weight of a depthwise conv as `dw_conv` reads it (`m._taps`); False: the conv does not fit."""
    if hasattr(m, "_taps"):
        return True
    if not 1 < m.groups == m.in_channels == m.out_channels or m.groups % 4:
        return False
    with torch.inference_mode(False):  # a parameter takes no inference tensor as its data
        m._taps = conv_ops().rsc(m.weight)  # noqa: SLF001
        m.weight.data = m._taps.permute(2, 0, 1)[:, None]  # noqa: SLF001 - a view: frees the module's copy
    return True


def module_depthwise(conv: Any, x: torch.Tensor, *, act: int = 0) -> torch.Tensor:  # noqa: ANN401 - a `Conv2d`
    """`module_conv` of a depthwise conv that `fuse_depthwise` has prepared."""
    x, padding = x.half(), conv.padding
    if conv.padding_mode != "zeros":
        x, padding = _bordered(x, padding, conv.padding_mode), (0, 0)
    return dw_conv.dwconv(x, conv._taps, conv.bias, conv.stride, padding, act, conv.dilation)  # noqa: SLF001


def act_code(m: object) -> int:
    """The epilogue code (`conv_ops`) of an activation module, 0 for any other object."""
    ops, nn = conv_ops(), torch.nn
    if is_base(m, nn.GELU):
        return ops.GELU if m.approximate == "none" else ops.GELU_TANH
    if is_base(m, nn.LeakyReLU):
        return {0.2: ops.LEAKY, 0.01: ops.LEAKY_001}.get(m.negative_slope, 0)
    codes = {
        nn.ReLU: ops.RELU,
        nn.ReLU6: ops.RELU6,
        nn.SiLU: ops.SILU,
        nn.Hardswish: ops.HARDSWISH,
        nn.Sigmoid: ops.SIGMOID,
        nn.Tanh: ops.TANH,
    }
    return codes.get(base_type(m), 0)


_ROUTED = (module_conv, module_deconv, module_depthwise)


def _sequential(seq: torch.nn.Sequential, x: torch.Tensor) -> torch.Tensor:
    """`seq(x)`, each activation behind a routed conv in that conv's epilogue."""
    mods = [m for m in seq if base_type(m) is not torch.nn.Identity]
    act = 0
    for m, after in zip(mods, [*mods[1:], None], strict=True):
        if act:  # ran with the conv before it
            act = 0
        elif (run := type(m).forward) in _ROUTED:
            act = act_code(after)
            x = run(m, x, act=act)
        else:
            x = m(x)
    return x


def _residual_unit(unit: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a DPT `ResidualConvUnit`
    """`x + conv2(act(conv1(act(x))))`, the second activation and the sum in the convs' epilogues."""
    y = module_conv(unit.conv1, unit.activation(x), act=act_code(unit.activation))
    return module_conv(unit.conv2, y, res=x)


def _plain_residual_unit(m: Any) -> bool:  # noqa: ANN401 - any module
    """A DPT decoder's `ResidualConvUnit` without norms or LayerScale (MiDaS and the heads derived from it)."""
    return (
        base_type(m).__name__.startswith("ResidualConvUnit")
        and all(hasattr(m, a) for a in ("conv1", "conv2", "activation"))
        and act_code(m.activation) != 0
        and not getattr(m, "bn", False)
        and all(getattr(m, n, None) is None for n in ("norm1", "norm2", "gamma"))
        and all(type(c).forward is module_conv for c in (m.conv1, m.conv2))
    )


def resnet_block(m: Any, x: torch.Tensor, *, after: bool = False) -> torch.Tensor:  # noqa: ANN401 - a ResNet `BasicBlock` or `Bottleneck`
    """`relu(conv_n(... relu(conv1(x))) + shortcut(x))`, for `override` once the BatchNorms are folded."""
    y = module_conv(m.conv1, x, act=(relu := conv_ops().RELU))
    last = m.conv2
    if hasattr(m, "conv3"):
        y, last = module_conv(last, y, act=relu), m.conv3
    return module_conv(last, y, res=x if m.downsample is None else m.downsample(x), act=relu, after=after)


def raft_block(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - RAFT's `ResidualBlock` or `BottleneckBlock`
    """`resnet_block` with a ReLU before the sum too."""
    return resnet_block(m, x, after=True)


def join_act(m: Any, conv: str = "conv1", act: str = "relu") -> None:  # noqa: ANN401 - any module
    """Move the activation that `m`'s forward runs right behind `conv` into its pass (`route_convs` comes later)."""
    setattr(m, conv, torch.nn.Sequential(getattr(m, conv), getattr(m, act)))
    setattr(m, act, torch.nn.Identity())


def _route(m: torch.nn.Module, *, exact: bool) -> bool:
    """Give an fp16 conv one of our kernels as its forward; False: `m` stays as it is."""
    if getattr(getattr(m, "weight", None), "dtype", None) is not torch.float16:
        return False
    if is_base(m, torch.nn.ConvTranspose2d) and fuse_deconv(m, exact=exact):
        override(m, module_deconv)
        return True
    if not is_base(m, torch.nn.Conv2d) or m.padding_mode == "circular" or m.padding == "same":
        return False
    if m.groups > 1:
        fits = fuse_depthwise(m)
        if fits:
            override(m, module_depthwise)
        return fits
    if m.padding == "valid":
        m.padding = (0, 0)
    m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
    override(m, module_conv)
    vars(m)["_exact"] = exact
    return True


def route_convs(modules: Iterable[torch.nn.Module], *, exact: bool = False) -> int:
    """Route the fp16 convs among `modules` (`net.modules()` or some) through our kernels; returns how many.

    `Conv2d`s with numeric padding, dense (`module_conv`; their weights go channels-last) or depthwise
    (`module_depthwise`), and `ConvTranspose2d`s (`module_deconv`). An activation behind a conv in an `nn.Sequential`
    (a `pure_half` one too), and the activation and sum of a DPT residual unit, move into the convs' epilogues.
    `exact`: see `CudnnHalfConv.conv`.
    """
    mods = list(modules)
    n = sum(_route(m, exact=exact) for m in mods)
    for m in mods:
        if is_base(m, torch.nn.Sequential) and type(m).forward in {torch.nn.Sequential.forward, half_forward}:
            steps = [c for c in m if base_type(c) is not torch.nn.Identity]
            if type(m).forward is half_forward and (not steps or type(steps[0]).forward not in _ROUTED):
                continue  # its input needs the cast
            if any(type(a).forward in _ROUTED and act_code(b) for a, b in itertools.pairwise(steps)):
                override(m, _sequential)
        elif _plain_residual_unit(m):
            override(m, _residual_unit)
    return n


def route_patches(root: object) -> None:
    """Route the fp16 patch embeddings reachable from `root` that nothing else has replaced, with fp32 sums.

    `Conv2d`s of an image into patches that do not overlap. The fused conv takes 0.2-0.4 of cuDNN's time (3 -> 768
    channels, 16 x 16 patches of a 224 x 224 image: 23 instead of 85 us), and its channels-last map is packed tokens.
    """
    route_convs(
        (
            m
            for m in reachable(root)
            if isinstance(m, torch.nn.Conv2d)
            and type(m).forward is torch.nn.Conv2d.forward
            and m.in_channels <= 4 <= m.stride[0]  # noqa: PLR2004
            and m.stride == m.kernel_size
        ),
        exact=True,
    )
