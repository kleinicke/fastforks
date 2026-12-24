"""The cuDNN backend API through ctypes: half-compute conv graphs, heuristics, engine configs and plans.

Compared with the cuDNN frontend's python API: no extra package, and a heuristic query can finalize just its first
configs (the frontend's `create_execution_plans` finalizes all of them, ~10x the host time). Calls through ctypes
release the GIL, so other python threads keep running while cuDNN builds.

The library is the `libcudnn.so.9` PyTorch loaded (one cuDNN per process); the constants are the cuDNN 9 ABI values.
"""

from __future__ import annotations

import ctypes
import platform
import sys
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

# descriptor types
_CONVOLUTION, _ENGINE, _ENGINECFG, _ENGINEHEUR, _EXECUTION_PLAN, _KNOB_CHOICE = 1, 2, 3, 4, 5, 7
_OP_CONV_FWD, _OPERATIONGRAPH, _VARIANT_PACK, _TENSOR = 10, 15, 16, 17
# attribute value types
_T_HANDLE, _T_DATA_TYPE, _T_INT64, _T_FLOAT, _T_VOID_PTR = 0, 1, 3, 4, 6
_T_CONVOLUTION_MODE, _T_HEUR_MODE, _T_KNOB_TYPE, _T_BACKEND_DESCRIPTOR = 7, 8, 9, 15
_T_BEHAVIOR_NOTE = 19
# attributes
_CONV_COMP_TYPE, _CONV_MODE, _CONV_DILATIONS, _CONV_STRIDES, _CONV_POST_PAD, _CONV_PRE_PAD, _CONV_DIMS = range(100, 107)
_HEUR_MODE, _HEUR_GRAPH, _HEUR_RESULTS = 200, 201, 202
_CFG_ENGINE, _CFG_KNOB_CHOICES = 300, 302
_PLAN_HANDLE, _PLAN_CONFIG, _PLAN_WORKSPACE = 400, 401, 402
_KNOB_TYPE, _KNOB_VALUE = 600, 601
_FWD_ALPHA, _FWD_BETA, _FWD_DESC, _FWD_W, _FWD_X, _FWD_Y = range(700, 706)
_GRAPH_HANDLE, _GRAPH_OPS = 800, 801
_TENSOR_ALIGNMENT, _TENSOR_DATA_TYPE, _TENSOR_DIMS, _TENSOR_STRIDES = 900, 901, 902, 903
_TENSOR_UID = 906
_PACK_UIDS, _PACK_POINTERS, _PACK_WORKSPACE = 1000, 1001, 1003
_ENGINE_INDEX, _ENGINE_BEHAVIOR = 1301, 1305
# values
_FLOAT, _HALF = 0, 2
_CROSS_CORRELATION = 1
HEUR_A, HEUR_FALLBACK = 3, 2
RUNTIME_COMPILATION = 0
_NOTES = 32
_KNOB_TYPES = 64  # > CUDNN_KNOB_TYPE_COUNTS (46 in cuDNN 9.24)
# The oldest cuDNN run: 9.10.2 on x86-64 (also 9.19.0, 9.24.0; torch >= 2.8 wheels ship >= 9.10), 9.3.0 on aarch64
# (JetPack 6's system cuDNN, the one Jetson torch builds load).
MIN_VERSION = 90300 if platform.machine() == "aarch64" else 91000

_VP = ctypes.c_void_p
_I64 = ctypes.c_int64
_UIDS = (_I64 * 3)(1, 2, 3)  # the tensors x, w, y of a graph


class CudnnError(RuntimeError):
    """A cuDNN backend call failed."""

    def __init__(self, status: int, what: str) -> None:
        """`status` from cuDNN, `what` the failing call."""
        super().__init__(f"{what}: cuDNN status {status} ({_lib().name(status)})")
        self.status = status


def _mapped_path(soname: str) -> str:
    """Absolute path of the already loaded `soname` (from `/proc/self/maps`), else `soname` itself."""
    try:
        with open("/proc/self/maps", encoding="utf-8") as f:  # noqa: PTH123
            for line in f:
                path = line.split(None, 5)[-1].rstrip("\n")  # the sixth field, may hold spaces
                if path.startswith("/") and path.rsplit("/", 1)[-1].startswith(soname):
                    return path
    except OSError:
        pass
    return soname


def _module_path(name: str) -> str:
    """Windows: absolute path of the already loaded DLL `name` (`GetModuleHandleW`), else `name` itself."""
    if sys.platform != "win32":
        return name
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetModuleHandleW.argtypes, k32.GetModuleHandleW.restype = [ctypes.c_wchar_p], _VP
    k32.GetModuleFileNameW.argtypes = [_VP, ctypes.c_wchar_p, ctypes.c_uint32]
    k32.GetModuleFileNameW.restype = ctypes.c_uint32
    handle = k32.GetModuleHandleW(name)
    if not handle:
        return name
    buf = ctypes.create_unicode_buffer(32768)
    return buf.value if k32.GetModuleFileNameW(handle, buf, len(buf)) else name


def _cudnn_path() -> str:
    """The cuDNN 9 library torch loaded: `cudnn64_9.dll` (in torch/lib) on Windows, `libcudnn.so.9` elsewhere."""
    return _module_path("cudnn64_9.dll") if sys.platform == "win32" else _mapped_path("libcudnn.so.9")


class _Lib:
    """`libcudnn.so.9` (Windows: `cudnn64_9.dll`) with the backend API's signatures."""

    def __init__(self) -> None:
        import torch  # noqa: PLC0415 - loads cuDNN first

        torch.backends.cudnn.version()  # loads the library torch links: dlopen by soname then finds that copy
        lib = ctypes.CDLL(_cudnn_path())
        i32 = ctypes.c_int32
        sig = {
            "cudnnCreate": [ctypes.POINTER(_VP)],
            "cudnnDestroy": [_VP],
            "cudnnSetStream": [_VP, _VP],
            "cudnnBackendCreateDescriptor": [i32, ctypes.POINTER(_VP)],
            "cudnnBackendDestroyDescriptor": [_VP],
            "cudnnBackendFinalize": [_VP],
            "cudnnBackendSetAttribute": [_VP, i32, i32, _I64, _VP],
            "cudnnBackendGetAttribute": [_VP, i32, i32, _I64, ctypes.POINTER(_I64), _VP],
            "cudnnBackendExecute": [_VP, _VP, _VP],
        }
        for f, args in sig.items():
            fn = getattr(lib, f)
            fn.argtypes, fn.restype = args, i32
        lib.cudnnGetErrorString.argtypes, lib.cudnnGetErrorString.restype = [i32], ctypes.c_char_p
        lib.cudnnGetVersion.argtypes, lib.cudnnGetVersion.restype = [], ctypes.c_size_t
        self.lib = lib
        self.create = lib.cudnnBackendCreateDescriptor
        self.destroy = lib.cudnnBackendDestroyDescriptor
        self.finalize = lib.cudnnBackendFinalize
        self.set = lib.cudnnBackendSetAttribute
        self.get = lib.cudnnBackendGetAttribute
        self.execute = lib.cudnnBackendExecute
        self.set_stream = lib.cudnnSetStream

    def name(self, status: int) -> str:
        return (self.lib.cudnnGetErrorString(status) or b"?").decode()


_LIB: _Lib | None = None
_LIB_LOCK = threading.Lock()


def _lib() -> _Lib:
    global _LIB  # noqa: PLW0603 - one library per process
    if _LIB is not None:  # the hot path: no lock once loaded
        return _LIB
    with _LIB_LOCK:
        if _LIB is None:
            _LIB = _Lib()
        return _LIB


def _check(status: int, what: str) -> None:
    if status:
        raise CudnnError(status, what)


class Desc:
    """An owned backend descriptor (destroyed with the object)."""

    __slots__ = ("__weakref__", "keep", "ptr")

    def __init__(self, kind: int) -> None:
        """Create a descriptor of backend type `kind`."""
        self.ptr = _VP()
        _check(_lib().create(kind, ctypes.byref(self.ptr)), f"create descriptor {kind}")
        self.keep: list[Desc | Handle] = []  # what this one references (cuDNN does not own it)

    def set(self, attr: int, typ: int, values: ctypes.Array | ctypes._SimpleCData, n: int = 1) -> Desc:  # type: ignore[type-arg]
        _check(_lib().set(self.ptr, attr, typ, n, ctypes.byref(values)), f"set attribute {attr}")
        return self

    def ints(self, attr: int, values: Sequence[int]) -> Desc:
        return self.set(attr, _T_INT64, (_I64 * len(values))(*values), len(values))

    def enum(self, attr: int, typ: int, value: int) -> Desc:
        return self.set(attr, typ, ctypes.c_int32(value))

    def desc(self, attr: int, *ds: Desc) -> Desc:
        self.keep.extend(ds)
        return self.set(attr, _T_BACKEND_DESCRIPTOR, (_VP * len(ds))(*(d.ptr for d in ds)), len(ds))

    def finalize(self) -> Desc:
        _check(_lib().finalize(self.ptr), "finalize")
        return self

    def get_int(self, attr: int) -> int:
        v, n = _I64(), _I64()
        _check(_lib().get(self.ptr, attr, _T_INT64, 1, ctypes.byref(n), ctypes.byref(v)), f"get attribute {attr}")
        return v.value

    def __del__(self) -> None:
        if self.ptr and _LIB is not None:
            _LIB.destroy(self.ptr)
            self.ptr = _VP()


def version() -> int:
    """The version number of cuDNN (92400 = 9.24.0)."""
    return int(_lib().lib.cudnnGetVersion())


def version_str(v: int) -> str:
    """`92400` -> `9.24.0`."""
    return f"{v // 10000}.{v // 100 % 100}.{v % 100}"


class Handle:
    """An owned cuDNN handle, destroyed when it and every graph / plan built on it are gone."""

    __slots__ = ("__weakref__", "ptr")

    def __init__(self) -> None:
        """`cudnnCreate` on the current device."""
        self.ptr = _VP()
        _check(_lib().lib.cudnnCreate(ctypes.byref(self.ptr)), "cudnnCreate")

    def __del__(self) -> None:
        if self.ptr and _LIB is not None:
            _LIB.lib.cudnnDestroy(self.ptr)
            self.ptr = _VP()


def create_handle() -> Handle:
    """A new cuDNN handle (`CudnnError` if cuDNN gives none)."""
    return Handle()


def set_stream(handle: Handle, stream: int) -> None:
    _check(_lib().set_stream(handle.ptr, stream), "cudnnSetStream")


def _tensor(uid: int, dims: Sequence[int], strides: Sequence[int]) -> Desc:
    t = Desc(_TENSOR).ints(_TENSOR_UID, [uid]).enum(_TENSOR_DATA_TYPE, _T_DATA_TYPE, _HALF)
    t.ints(_TENSOR_ALIGNMENT, [16]).ints(_TENSOR_DIMS, dims).ints(_TENSOR_STRIDES, strides)
    return t.finalize()


def op_graph(  # noqa: PLR0913 - one conv: three tensors, padding, stride, dilation, kind
    handle: Handle,
    x: tuple[Sequence[int], Sequence[int]],
    w: tuple[Sequence[int], Sequence[int]],
    y: tuple[Sequence[int], Sequence[int]],
    *,
    padding: Sequence[int],
    stride: Sequence[int],
    dilation: Sequence[int],
    fp32: bool,
) -> Desc:
    """The finalized graph of one conv, groups 1; tensors: `(shape, strides)`.

    HALF compute (fp16 accumulation); `fp32`: FLOAT, for GPUs where that runs at the same rate.
    """
    xt, wt, yt = (_tensor(uid, *t) for uid, t in zip(_UIDS, (x, w, y), strict=True))
    cd = Desc(_CONVOLUTION).ints(_CONV_DIMS, [len(padding)])
    cd.enum(_CONV_COMP_TYPE, _T_DATA_TYPE, _FLOAT if fp32 else _HALF)
    cd.enum(_CONV_MODE, _T_CONVOLUTION_MODE, _CROSS_CORRELATION).ints(_CONV_DILATIONS, dilation)
    cd.ints(_CONV_STRIDES, stride).ints(_CONV_PRE_PAD, padding).ints(_CONV_POST_PAD, padding).finalize()
    one, zero = ctypes.c_float(1.0), ctypes.c_float(0.0)
    op = Desc(_OP_CONV_FWD).desc(_FWD_DESC, cd).desc(_FWD_X, xt).desc(_FWD_W, wt).desc(_FWD_Y, yt)
    op.set(_FWD_ALPHA, _T_FLOAT, one).set(_FWD_BETA, _T_FLOAT, zero)
    op.finalize()
    g = Desc(_OPERATIONGRAPH).set(_GRAPH_HANDLE, _T_HANDLE, handle.ptr).desc(_GRAPH_OPS, op)
    g.keep.append(handle)
    return g.finalize()


def heuristics(graph: Desc, mode: int, limit: int | None = None) -> list[Desc]:
    """The first `limit` (default all) engine configs of `graph` in cuDNN's heuristic order.

    Most of a query's cost is finalizing the configs it returns (~1.3 ms for all ~40, ~0.13 ms for 4).
    """
    h = Desc(_ENGINEHEUR).desc(_HEUR_GRAPH, graph).enum(_HEUR_MODE, _T_HEUR_MODE, mode).finalize()
    lib, n = _lib(), _I64()
    _check(lib.get(h.ptr, _HEUR_RESULTS, _T_BACKEND_DESCRIPTOR, 0, ctypes.byref(n), None), "heuristic count")
    cfgs = [Desc(_ENGINECFG) for _ in range(n.value if limit is None else min(n.value, limit))]
    arr = (_VP * len(cfgs))(*(c.ptr for c in cfgs))
    _check(lib.get(h.ptr, _HEUR_RESULTS, _T_BACKEND_DESCRIPTOR, len(cfgs), ctypes.byref(n), arr), "heuristic results")
    for c in cfgs:
        c.keep.append(graph)
    return cfgs[: n.value]


def engine_info(cfg: Desc) -> tuple[int, tuple[int, ...]]:
    """`(engine index, behavior notes)` of an engine config."""
    lib, n = _lib(), _I64()
    eng = Desc(_ENGINE)
    _check(lib.get(cfg.ptr, _CFG_ENGINE, _T_BACKEND_DESCRIPTOR, 1, ctypes.byref(n), ctypes.byref(eng.ptr)), "engine")
    notes = (ctypes.c_int32 * _NOTES)()
    _check(lib.get(eng.ptr, _ENGINE_BEHAVIOR, _T_BEHAVIOR_NOTE, _NOTES, ctypes.byref(n), notes), "behavior notes")
    return eng.get_int(_ENGINE_INDEX), tuple(notes[: n.value])


def knobs(cfg: Desc) -> tuple[tuple[int, int], ...]:
    """`((knob type, value), ...)` of an engine config, sorted (~0.2 ms: one descriptor per knob type)."""
    lib, n = _lib(), _I64()
    descs = [Desc(_KNOB_CHOICE) for _ in range(_KNOB_TYPES)]  # cuDNN gives no count for this attribute
    arr = (_VP * _KNOB_TYPES)(*(k.ptr for k in descs))
    _check(lib.get(cfg.ptr, _CFG_KNOB_CHOICES, _T_BACKEND_DESCRIPTOR, _KNOB_TYPES, ctypes.byref(n), arr), "knobs")
    choices = []
    for k in descs[: n.value]:
        t, m = ctypes.c_int32(), _I64()
        _check(lib.get(k.ptr, _KNOB_TYPE, _T_KNOB_TYPE, 1, ctypes.byref(m), ctypes.byref(t)), "knob type")
        choices.append((t.value, k.get_int(_KNOB_VALUE)))
    return tuple(sorted(choices))


def plan(handle: Handle, cfg: Desc) -> tuple[Desc, int]:
    """The finalized execution plan of an engine config and its workspace bytes."""
    p = Desc(_EXECUTION_PLAN).set(_PLAN_HANDLE, _T_HANDLE, handle.ptr).desc(_PLAN_CONFIG, cfg)
    p.keep.append(handle)
    p.finalize()
    return p, p.get_int(_PLAN_WORKSPACE)


def name(engine: int, knobs: Sequence[tuple[int, int]]) -> str:
    """The frontend's plan name: `eng<index>_k<type>=<value>...`."""
    return f"eng{engine}" + "".join(f"_k{t}={v}" for t, v in knobs)


def pack(pointers: tuple[int, ...]) -> Desc:
    """The variant pack of the data pointers `(x, w, y)` (`_UIDS`), then the workspace pointer."""
    vp = Desc(_VARIANT_PACK)
    lib, n = _lib(), len(pointers) - 1
    _check(lib.set(vp.ptr, _PACK_UIDS, _T_INT64, n, _UIDS), "uids")
    _check(lib.set(vp.ptr, _PACK_POINTERS, _T_VOID_PTR, n, (_VP * n)(*pointers[:n])), "pointers")
    _check(lib.set(vp.ptr, _PACK_WORKSPACE, _T_VOID_PTR, 1, ctypes.byref(_VP(pointers[n]))), "workspace")
    return vp.finalize()


def execute(handle: Handle, p: Desc, vp: Desc) -> None:
    """Run plan `p` with variant pack `vp` on the handle's stream."""
    _check(_lib().execute(handle.ptr, p.ptr, vp.ptr), "execute")
