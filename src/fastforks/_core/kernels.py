"""Custom-kernel libraries: per-arch binaries found or downloaded by hash, loaded through the CUDA driver API.

A kernel library lives in `fastforks/kernels/<name>/`: the CUDA sources, `build.toml` (how to build) and
`manifest.toml` (written by `tools/build_kernels.py`: build id, toolkit, one binary per target with SHA-256).
Binaries are not in the wheel; they are looked up in `FASTFORKS_KERNEL_PATH`, then the user cache, then downloaded.

Target selection for a GPU of compute capability `X.Y` (all CPU-testable, see `select_target`):
`sm_XY` -> the highest `sm_XZ` with `Z < Y` (same major: binary compatible) -> the highest `compute_N` PTX with
`N <= XY` (JIT-compiled by the driver) -> `KernelUnavailableError`. Nothing ever falls back to another backend.

Drivers: SASS built with any toolkit of a CUDA major version runs on every driver of that major version (NVIDIA's minor
version compatibility); PTX needs a driver at least as new as the toolkit (`driver_floor`). A library may also ship
`manifest.compat.toml`: the same sources built with an older toolkit (its `manifest.toml` renamed), loaded when the
driver is too old for `manifest.toml` (`for_driver`).

AMD GPUs (ROCm PyTorch on x86-64 Linux) load `manifest.hip.toml`: the library's kernels compiled for HIP, one code
object per architecture (`gfx1100`, or `gfx11-generic` for every card of a generation), through PyTorch's HIP runtime.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import itertools
import logging
import math
import os
import platform
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar

from fastforks._core.compat import tomllib
from fastforks._core.errors import CardError, KernelUnavailableError, WeightsDownloadError, WeightsError
from fastforks._core.files import FileSpec, cache_root, locate, read_caches, search_path
from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from contextlib import AbstractContextManager

    import torch
else:
    torch = lazy("torch")


log = logging.getLogger(__name__)

KERNEL_PATH_ENV = "FASTFORKS_KERNEL_PATH"
_TARGET = re.compile(r"(sm|compute)_(\d+)")
_GFX = re.compile(r"gfx[0-9a-f]+(-[0-9]+)*(-generic)?")  # AMD: gfx1100, gfx11-generic, gfx9-4-generic


@dataclass(frozen=True)
class KernelManifest:
    """Binaries of one kernel library build.

    Attributes:
        name: Library name, e.g. `"s2m2"`.
        build_id: Hash of sources + build settings + toolkit; part of every file name.
        toolkit: CUDA toolkit `(major, minor)` the binaries were built with (which drivers run them: `driver_floor`).
        kind: `"cubin"` (driver-API module) or `"shared"` (a `.so` / `.dll` called through ctypes).
        files: Binary per target (`"sm_86"`, `"compute_80"`, ...).
        licence: SPDX expression of the sources (incl. headers compiled in, e.g. CUTLASS until v0.5.1).
        symbols: Hash per exported function (code, what it calls, build settings); equal hashes across builds mean
            the function compiles to the same code, so a validation of it carries over.
        compat: Build of the same sources with an older toolkit (`manifest.compat.toml`), for older drivers.
        system: Host the build was made on: `"linux"` (x86-64, `manifest.toml`), `"windows"`
            (`manifest.windows.toml`), `"linux-aarch64"` (Jetson, `manifest.aarch64.toml`), or for AMD GPUs `"hip"`
            (x86-64 Linux, `manifest.hip.toml`) and `"hip-windows"` (DLLs, `manifest.hip.windows.toml`); there
            `toolkit` is the HIP version. A shared build runs on its own host only. A Linux x86-64 cubin build also
            runs on Windows, a Windows cubin build on Windows only (`platform_manifest`).
    """

    name: str
    build_id: str
    toolkit: tuple[int, int]
    kind: Literal["cubin", "shared"]
    files: Mapping[str, FileSpec]
    licence: str = "unknown"
    symbols: Mapping[str, str] = field(default_factory=dict)
    compat: KernelManifest | None = None
    system: Literal["linux", "windows", "linux-aarch64", "hip", "hip-windows"] = "linux"

    @property
    def amd(self) -> bool:
        """Whether the build is for AMD GPUs."""
        return self.system in {"hip", "hip-windows"}

    @property
    def tag(self) -> str:
        """`name@build_id`, recorded in every result's backend."""
        return f"{self.name}@{self.build_id}"


def read_manifest(path: Path) -> KernelManifest:
    """Read `manifest.toml`, with its `manifest.compat.toml` next to it as `compat` if there is one.

    A Windows build `manifest.windows.toml` has its compat build in `manifest.windows.compat.toml`.

    Raises:
        CardError: Malformed manifest.
    """
    with path.open("rb") as f:
        d = tomllib.load(f)
    try:
        major, minor = (int(v) for v in d["toolkit"].split("."))
        files = {
            target: FileSpec(f["name"], f["sha256"], f["size"], d["url"].format(lib=d["name"], file=f["name"]))
            for target, f in d["files"].items()
        }
        kind, system = d["kind"], d.get("os", "linux")
        is_compat = path.name.endswith(".compat.toml")
        compat = path.with_name(path.name.removesuffix(".toml") + ".compat.toml")
        if (
            kind not in ("cubin", "shared")
            or system not in ("linux", "windows", "linux-aarch64", "hip", "hip-windows")
            or not all((_GFX if system.startswith("hip") else _TARGET).fullmatch(t) for t in files)
        ):
            raise ValueError(kind, system)  # noqa: TRY301 - reported as a CardError below
        return KernelManifest(
            d["name"],
            d["build_id"],
            (major, minor),
            kind,
            files,
            d.get("licence", "unknown"),
            dict(d.get("symbols", {})),
            read_manifest(compat) if not is_compat and compat.is_file() else None,
            system,
        )
    except (KeyError, ValueError, TypeError) as e:
        msg = f"{path}: malformed kernel manifest ({e!r})"
        raise CardError(msg) from e


def select_target(targets: Iterable[str], arch: tuple[int, int]) -> str | None:
    """Pick the binary for compute capability `arch` (rules in the module docstring); `None` if none fits."""
    sm = arch[0] * 10 + arch[1]
    sass: dict[int, str] = {}
    ptx: dict[int, str] = {}
    for t in targets:
        m = _TARGET.fullmatch(t)
        if m:
            (sass if m[1] == "sm" else ptx)[int(m[2])] = t
    if sm in sass:
        return sass[sm]
    same_major = [n for n in sass if n // 10 == arch[0] and n < sm]
    if same_major:
        return sass[max(same_major)]
    older_ptx = [n for n in ptx if n <= sm]
    return ptx[max(older_ptx)] if older_ptx else None


_GENERIC_GFX = {
    "gfx11-generic": {*(f"gfx110{i}" for i in range(4)), *(f"gfx115{i}" for i in range(5))},
    "gfx12-generic": {"gfx1200", "gfx1201"},
}
"""The architectures each generic code object runs on (LLVM's AMDGPUUsage, "Generic Processors").

Not every `gfx11xx` and `gfx12xx`: `gfx1170` to `gfx1172` and `gfx1250` to `gfx1260` have generic targets of their own.
"""


def select_gfx(targets: Iterable[str], arch: str) -> str | None:
    """Pick the code object for the AMD architecture `arch`: its own, else a generic one that covers it, else `None`.

    `arch` is PyTorch's `gcnArchName`, which can carry features (`gfx90a:sramecc+:xnack-`).
    """
    arch = arch.partition(":")[0]
    return next((t for t in targets if t == arch), None) or next(
        (t for t in targets if arch in _GENERIC_GFX.get(t, ())), None
    )


_WINDOWS = sys.platform == "win32"
DRIVER_LIB = "nvcuda.dll" if _WINDOWS else "libcuda.so.1"  # the CUDA driver API library of this platform
_DRIVER_DIRS = (
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib/aarch64-linux-gnu/nvidia",  # Jetson (L4T)
    "/usr/lib/aarch64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/lib/x86_64-linux-gnu",
    "/usr/lib/wsl/lib",
)


def _open_driver() -> ctypes.CDLL:
    """The driver library.

    Windows: `nvcuda.dll` from the system directory, where the NVIDIA driver installs it (an absolute path: the DLL
    search order would also try the current directory and `PATH`). Linux: by its name, as PyTorch opens it. On clusters
    and in containers with NVIDIA's CUDA compatibility package that is another file than the one in the system
    directories, which are only the fallback; the two next to each other fail with `CUDA_ERROR_NOT_INITIALIZED`.
    """
    if _WINDOWS:
        return ctypes.CDLL(os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "System32", DRIVER_LIB))  # noqa: PTH118
    try:
        return ctypes.CDLL(DRIVER_LIB)
    except OSError:
        for d in _DRIVER_DIRS:
            if os.path.isfile(path := os.path.join(d, DRIVER_LIB)):  # noqa: PTH113, PTH118 - cheap, no Path objects
                return ctypes.CDLL(path)
        raise


class _HipDriver:
    """PyTorch's HIP runtime under the names of the CUDA driver functions that load and launch modules.

    They take the same arguments. Everything else of the driver API (graphs, driver versions) is missing on purpose.
    """

    def __init__(self, lib: ctypes.CDLL) -> None:
        self.cuModuleLoadData = lib.hipModuleLoadData
        self.cuModuleGetFunction = lib.hipModuleGetFunction
        self.cuFuncGetAttribute = lib.hipFuncGetAttribute
        self.cuLaunchKernel = lib.hipModuleLaunchKernel
        self.error_name = lib.hipGetErrorName
        self.error_name.restype = ctypes.c_char_p


def loaded_dll(name: str) -> ctypes.CDLL | None:
    """Windows: the DLL `name` that this process has loaded. Its handle: no search, and never another copy."""
    get_handle = getattr(ctypes, "windll").kernel32.GetModuleHandleW  # noqa: B009 - Windows only
    get_handle.argtypes, get_handle.restype = [ctypes.c_wchar_p], ctypes.c_void_p
    handle = get_handle(name)
    return ctypes.CDLL(name, handle=handle) if handle else None


def hip_dll() -> str:
    """Windows: the name of the HIP runtime that PyTorch's DLLs are linked to."""
    return f"amdhip64_{(torch.version.hip or '').partition('.')[0]}.dll"


def _open_hip() -> _HipDriver:
    """The HIP runtime that PyTorch has loaded: another copy (a system ROCm) would not know PyTorch's streams.

    AMD's Windows driver can have a copy of its own in System32. Windows gives everything that imports the name the
    copy that is loaded already, so our DLLs get PyTorch's too.
    """
    torch.cuda.init()
    if _WINDOWS:
        if (lib := loaded_dll(name := hip_dll())) is None:
            msg = f"PyTorch has not loaded {name}"
            raise OSError(msg)
        return _HipDriver(lib)
    with open("/proc/self/maps", encoding="utf-8") as f:  # noqa: PTH123 - not a real file
        path = next((line.split(maxsplit=5)[5].rstrip("\n") for line in f if "libamdhip64.so" in line), None)
    if path is None:
        msg = "PyTorch has not loaded libamdhip64.so"
        raise OSError(msg)
    return _HipDriver(ctypes.CDLL(path))


_LAUNCH_ARGUMENTS = [ctypes.c_void_p, *[ctypes.c_uint] * 7, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]


@functools.cache
def _libcuda() -> ctypes.CDLL:
    lib = _open_driver()
    lib.cuLaunchKernel.argtypes = _LAUNCH_ARGUMENTS
    return lib


@functools.cache
def _libhip() -> _HipDriver:
    lib = _open_hip()
    lib.cuLaunchKernel.argtypes = _LAUNCH_ARGUMENTS
    return lib


def _driver() -> ctypes.CDLL | _HipDriver:
    """What loads and launches modules for this PyTorch."""
    return _libhip() if torch.version.hip else _libcuda()


def _error_name(res: int) -> str:
    if torch.version.hip:
        return f"{_libhip().error_name(res).decode()} ({res})"
    name = ctypes.c_char_p()
    if _libcuda().cuGetErrorName(res, ctypes.byref(name)) != 0 or name.value is None:
        return f"CUDA driver error {res}"
    return f"{name.value.decode()} ({res})"


def _check(res: int, what: str) -> None:
    """Raise on a failed driver call at run time (a launch failure is a bug or a sticky CUDA error, not a fallback)."""
    if res != 0:
        msg = f"{_error_name(res)} in {what}"
        raise RuntimeError(msg)


def _check_load(res: int, what: str, manifest: KernelManifest, device: torch.device) -> None:
    """Raise `KernelUnavailableError` with arch / driver / torch CUDA context on a failed load-time driver call."""
    if res != 0 and torch.version.hip:
        reason = f"{_error_name(res)} in {what} on {gfx_arch(device)}, torch HIP {torch.version.hip}"
        raise KernelUnavailableError(manifest.name, reason)
    if res != 0:
        arch = "sm_{}{}".format(*torch.cuda.get_device_capability(device))
        drv = driver_version()
        reason = (
            f"{_error_name(res)} in {what} on {arch}, driver CUDA {drv[0]}.{drv[1]}, torch CUDA {torch.version.cuda}"
        )
        if drv < manifest.toolkit:  # accepted by minor version compatibility (`driver_floor`)
            reason += f"; {_driver_remedy(manifest.toolkit)}"
        raise KernelUnavailableError(manifest.name, reason)


def cuda_device(device: torch.device) -> torch.device:
    """`device` with an explicit index (`cuda` -> `cuda:<current>`), so caches and results name one GPU."""
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def default_gpu() -> torch.device:
    """PyTorch's current GPU. With an AMD card in the PC never the processor's graphics, which can come first."""
    current = cuda_device(torch.device("cuda"))
    several = torch.version.hip and torch.cuda.device_count() > 1
    if not several or not torch.cuda.get_device_properties(current).is_integrated:
        return current
    cards = (i for i in range(torch.cuda.device_count()) if not torch.cuda.get_device_properties(i).is_integrated)
    return torch.device("cuda", next(cards, current.index))


def gfx_arch(device: torch.device | int) -> str:
    """The architecture of an AMD GPU, e.g. `gfx1100`."""
    return torch.cuda.get_device_properties(device).gcnArchName.partition(":")[0]


def compute_capability(device: torch.device | int | None = None) -> tuple[int, int]:
    """PyTorch's compute capability, for choices measured on one NVIDIA generation; (11, 0) on every AMD GPU.

    PyTorch gives AMD's GPUs numbers of the same kind: an RX 9070 XT is (12, 0) like NVIDIA's Blackwell, RDNA 2 is
    (10, 3). (11, 0) is the RX 7900 XTX, on which our choices for AMD were measured.
    """
    return (11, 0) if torch.version.hip else torch.cuda.get_device_capability(device)


def half_rate_fp32_acc(device: torch.device) -> bool:
    """Whether `device` runs fp16 tensor-core math with fp32 accumulation at half rate (GeForce cards).

    There the kernels sum in fp16. On every other card (datacenter, pro, Jetson) fp32 sums are as fast and more exact,
    so GEMMs and convolutions use them.

    The compute capability does not tell: sm_86, sm_89 and sm_120 each hold GeForce cards (half rate) and datacenter or
    pro cards (full rate), so the device name decides. `FASTFORKS_ACC=fp16` (half rate) or `fp32` (full rate)
    overrides it, for experiments.
    """
    env = os.environ.get("FASTFORKS_ACC", "").strip().lower()
    if env in {"fp16", "fp32"}:
        return env == "fp16"
    return "geforce" in torch.cuda.get_device_name(cuda_device(device)).lower()


def shared_memory(device: torch.device | int) -> int:
    """Bytes of shared memory a block can have on `device`: 64 KB on Turing (sm_75) and AMD GPUs, 99 KB or more else."""
    if torch.version.hip:  # its device properties do not have the number
        return 64 << 10
    return torch.cuda.get_device_properties(device).shared_memory_per_block_optin


def driver_version() -> tuple[int, int]:
    """CUDA version supported by the installed driver, e.g. `(13, 0)`."""
    v = ctypes.c_int()
    _check(_libcuda().cuDriverGetVersion(ctypes.byref(v)), "cuDriverGetVersion")
    return v.value // 1000, v.value % 1000 // 10


def driver_with_gpu() -> tuple[int, int] | None:
    """`driver_version()` if the driver finds a GPU, without asking PyTorch; `None` without one or without a driver."""
    n = ctypes.c_int()
    try:
        lib = _libcuda()
    except OSError:
        return None
    if lib.cuInit(0) != 0 or lib.cuDeviceGetCount(ctypes.byref(n)) != 0 or n.value == 0:
        return None
    return driver_version()


def torch_remedy(driver: tuple[int, int]) -> str:
    """How to get a PyTorch that uses the GPU of a machine whose driver supports CUDA `driver`."""
    if driver < (12, 0):
        return _driver_remedy((12, 0))
    index = "cu130" if driver >= (13, 0) else "cu126"  # a CUDA 12 build runs on every CUDA 12 driver
    url = f"https://download.pytorch.org/whl/{index}"
    return f"`pip install --force-reinstall torch torchvision --index-url {url}`"


def trim_cuda_graph_pool(device_index: int) -> None:
    """Return unused CUDA graph allocator memory on this device to the driver."""
    lib = _libcuda()
    device = ctypes.c_int()
    _check(lib.cuDeviceGet(ctypes.byref(device), device_index), "cuDeviceGet")
    _check(lib.cuDeviceGraphMemTrim(device), "cuDeviceGraphMemTrim")


# Linux driver branch that first supports a CUDA version (for the remedy in errors).
_MIN_DRIVER = {(12, 0): 525, (12, 8): 570, (12, 9): 575, (13, 0): 580, (13, 1): 590}


def _driver_remedy(need: tuple[int, int]) -> str:
    """How to get a driver that supports CUDA `need`."""
    driver = _MIN_DRIVER.get(need) if sys.platform == "linux" else None
    version = f">= {driver}" if driver else f"a version that supports CUDA {need[0]}.{need[1]}"
    return f"update the NVIDIA driver to {version}"


def driver_floor(manifest: KernelManifest, target: str) -> tuple[int, int]:
    """The lowest driver CUDA version that `manifest`'s binary for `target` is loaded on.

    SASS built with a 12.x (13.x) toolkit runs on every 12.x (13.x) driver: NVIDIA's minor version compatibility,
    docs.nvidia.com/deploy/cuda-compatibility. It excludes PTX, and its driver table covers desktop and server drivers,
    so PTX, Jetson and Windows DLL builds need the toolkit's own version.
    """
    minor_compatible = target.startswith("sm_") and manifest.system == "linux"
    return (manifest.toolkit[0], 0) if minor_compatible else manifest.toolkit


def for_driver(manifest: KernelManifest, driver: tuple[int, int] | None = None) -> KernelManifest:
    """`manifest`, or its `compat` build if `driver` (default: the installed one) is older than `manifest`'s toolkit.

    The compat build needs a driver of its CUDA major version (`driver_floor`).
    """
    c = manifest.compat
    if c is None:
        return manifest
    if driver is None:
        try:
            driver = driver_version()
        except OSError:
            return manifest  # `binary` reports it
    if driver >= manifest.toolkit:
        return manifest
    need = _MIN_DRIVER.get(manifest.toolkit) if sys.platform == "linux" else None
    faster = f" (driver >= {need} runs the faster CUDA {'.'.join(map(str, manifest.toolkit))} build)" if need else ""
    log.info("%s: driver supports CUDA %d.%d, using the CUDA %d.%d build%s", c.name, *driver, *c.toolkit, faster)
    return c


def _host() -> Literal["linux", "windows", "linux-aarch64"] | None:
    """The host of this machine if kernel builds exist for it (x86-64 Linux or Windows, aarch64 Linux), else None."""
    machine = platform.machine()
    if sys.platform == "linux" and machine == "x86_64":
        return "linux"
    if sys.platform == "linux" and machine == "aarch64":
        return "linux-aarch64"
    if sys.platform == "win32" and machine.lower() == "amd64":
        return "windows"
    return None


def platform_manifest(path: Path) -> Path:
    """The manifest of `path`'s library for this host (a Windows or Jetson one if the library has it).

    That is `manifest.windows.toml` on Windows and `manifest.aarch64.toml` on aarch64 Linux. With a ROCm PyTorch it is
    always `manifest.hip.toml`, also when the library has none: no NVIDIA build runs there. On Windows a shared library
    has its DLLs in `manifest.hip.windows.toml`.

    A cubin is a GPU binary, loaded by the driver API (`nvcuda.dll` / `libcuda.so.1`) the same way on every OS, so a
    cubin library usually has one manifest. The exception is a kernel parameter over 4 KB: its parameter metadata
    differs by host OS, and the Windows driver rejects a Linux-built one, so such a library also has a Windows cubin
    build. A shared library's host code is a Linux `.so` (`manifest.toml`) or a Windows DLL (`manifest.windows.toml`),
    built separately.
    """
    if torch.version.hip:
        dlls = path.with_name("manifest.hip.windows.toml")
        return dlls if _host() == "windows" and dlls.is_file() else path.with_name("manifest.hip.toml")
    name = {"windows": "manifest.windows.toml", "linux-aarch64": "manifest.aarch64.toml"}.get(_host() or "")
    if name:
        own = path.with_name(name)
        if own.is_file():
            return own
    return path


def _load_manifest(path: Path) -> KernelManifest:
    """An OS-specific build can ship before the default x86-64 build."""
    selected = platform_manifest(path)
    try:
        return read_manifest(selected)
    except FileNotFoundError as e:
        if torch.version.hip:
            msg = f"this library has no build for AMD GPUs yet ({selected.name} missing)"
            raise KernelUnavailableError(path.parent.name, msg) from e
        msg = f"no kernel build for {sys.platform} {platform.machine()} ({selected.name} missing)"
        raise KernelUnavailableError(path.parent.name, msg) from e


_OLDEST_HIP = (7, 15)  # ROCm 10.0. With 7.2.1 (HIP 7.2) some kernels return wrong results: docs/plans/amd-kernels.md


def old_hip() -> str | None:
    """The HIP version of a PyTorch whose ROCm is too old for the kernels (`7.2`), else None."""
    hip = tuple(int(v) for v in re.findall(r"\d+", torch.version.hip or "")[:2])
    return ".".join(map(str, hip)) if hip and hip < _OLDEST_HIP else None


def _amd_platform_reason(manifest: KernelManifest) -> str | None:
    """`platform_reason` of a build for AMD GPUs: also a PyTorch whose ROCm is too old.

    Windows runs the code objects of Linux, and DLLs of its own for the libraries with host code.
    """
    if hip := old_hip():
        return (
            f"the AMD kernels need PyTorch for ROCm 10.0 or newer, this one (torch {torch.__version__}) has HIP {hip};"
            " mode='portable' runs"
        )
    host = _host()
    if host == "windows":
        if manifest.kind == "shared" and manifest.system == "hip":
            return "this library has no Windows DLL build for AMD GPUs yet (manifest.hip.windows.toml)"
        return None
    if host == "linux":
        return None if manifest.system == "hip" else "this manifest is a Windows build; Linux loads manifest.hip.toml"
    return f"the AMD kernels are built for x86-64, not {sys.platform} {platform.machine()}"


def platform_reason(manifest: KernelManifest) -> str | None:
    """Why `manifest`'s binaries cannot run on this OS / CPU, or None.

    Linux x86-64 and Windows x64 run Linux cubin builds and the builds of their own OS; aarch64 Linux runs its own
    builds only (`platform_manifest`).
    """
    if manifest.amd:
        return _amd_platform_reason(manifest)
    host = _host()
    portable_cubin = host == "windows" and manifest.kind == "cubin" and manifest.system == "linux"
    if host is not None and (manifest.system == host or portable_cubin):
        return None
    if host == "linux-aarch64":
        return "this library has no aarch64 (Jetson) build yet (manifest.aarch64.toml)"
    if host == "windows":
        return (
            "this library is a Linux .so and has no Windows DLL build yet (manifest.windows.toml); on Windows only"
            " cubin kernel libraries and DLL builds run"
        )
    if host == "linux":
        return f"this manifest is a {manifest.system} build; x86-64 Linux loads manifest.toml"
    machine = platform.machine()
    return f"the kernels are built for Linux and Windows x86-64, not {sys.platform} {machine}"


_TURING = (7, 5)
_TURING_TENSOR_CORES = re.compile(r"RTX|\bT4G?\b", re.IGNORECASE)  # RTX 20, TITAN RTX, Quadro RTX, Tesla T4
_OLDEST_GPU = "the kernels need an RTX 20 series / T4 GPU or newer"


def gpu_reason(device: torch.device | int) -> str | None:
    """Why no kernel runs on CUDA `device`: too old, or a Turing card without tensor cores. None: they run.

    GTX 16, T400 to T2000 and MX450 cards are sm_75 like RTX 20 and would load the same binaries, but their chips
    (TU116, TU117) have no tensor cores. The kernels were never tested there, and only the name tells the two apart.
    """
    arch = torch.cuda.get_device_capability(device)
    if arch == _TURING and not _TURING_TENSOR_CORES.search(name := torch.cuda.get_device_name(device)):
        return f"{name} has no tensor cores; {_OLDEST_GPU}"
    return f"no binary for sm_{arch[0]}{arch[1]}; {_OLDEST_GPU}" if arch < _TURING else None


def gfx_target(manifest: KernelManifest, device: torch.device) -> str:
    """The target of the AMD build `manifest` that `device` loads.

    Raises:
        KernelUnavailableError: No binary for this architecture.
    """
    gfx = gfx_arch(device)
    if (target := select_gfx(manifest.files, gfx)) is None:
        raise KernelUnavailableError(manifest.name, f"no binary for {gfx} (built: {', '.join(sorted(manifest.files))})")
    return target


def device_target(manifest: KernelManifest, device: torch.device) -> str:
    """The target of `manifest` that `device` loads (reads and downloads no binary).

    Raises:
        KernelUnavailableError: CPU device, CPU-only torch, a build for the other vendor's GPUs, an OS / CPU without
            builds (`platform_reason`), no or too old NVIDIA driver, or unsupported arch;
            the message names the reason and the remedy.
    """
    name = manifest.name
    if device.type != "cuda":
        raise KernelUnavailableError(name, f"needs a CUDA device, got {device}")
    if manifest.amd != bool(torch.version.hip):
        built, has = ("AMD", "is no ROCm build") if manifest.amd else ("NVIDIA", "is ROCm/HIP")
        raise KernelUnavailableError(name, f"this build is for {built} GPUs; torch {torch.__version__} {has}")
    if reason := platform_reason(manifest):
        raise KernelUnavailableError(name, reason)
    if manifest.amd:
        return gfx_target(manifest, device)
    if not torch.cuda.is_available():
        driver = driver_with_gpu()
        remedy = "check the NVIDIA driver and CUDA_VISIBLE_DEVICES" if driver is None else torch_remedy(driver)
        raise KernelUnavailableError(name, f"torch {torch.__version__} has no usable CUDA; {remedy}")
    try:
        drv = driver_version()
    except OSError as e:
        raise KernelUnavailableError(name, f"cannot load the NVIDIA driver library {DRIVER_LIB} ({e})") from e
    if reason := gpu_reason(device):
        raise KernelUnavailableError(name, reason)
    arch = torch.cuda.get_device_capability(device)
    target = select_target(manifest.files, arch)
    if target is None:
        have = ", ".join(sorted(manifest.files))
        raise KernelUnavailableError(name, f"no binary for sm_{arch[0]}{arch[1]} (built: {have})")
    need = driver_floor(manifest, target)
    if drv < need:
        msg = f"driver supports CUDA {drv[0]}.{drv[1]}, kernels need >= {need[0]}.{need[1]}; {_driver_remedy(need)}"
        raise KernelUnavailableError(name, msg)
    return target


def binary(manifest: KernelManifest, device: torch.device) -> tuple[Path, str]:
    """Return the verified binary of `manifest` for `device` and its target.

    Raises:
        KernelUnavailableError: See `device_target`; or the binary is missing and cannot be downloaded.
    """
    name = manifest.name
    target = device_target(manifest, device)
    arch = torch.cuda.get_device_capability(device)
    try:
        # AMD: no --arch, the command picks the build on the machine with the GPU
        hint = "fastforks download MODEL --kernels" + ("" if torch.version.hip else f" --arch sm_{arch[0]}{arch[1]}")
        path = locate(manifest.files[target], group=name, env_var=KERNEL_PATH_ENV, hint=hint, burst=_call)
    except WeightsError as e:
        advice = "" if "offline mode" in str(e) else f" (run `fastforks download --kernels` or set {KERNEL_PATH_ENV})"
        raise KernelUnavailableError(name, f"{e}{advice}") from e
    if target.startswith("compute_"):
        log.warning("%s: no SASS for sm_%d%d, JIT-compiling %s PTX (slow first load)", name, *arch, target)
    return path, target


@functools.cache
def _own_group(gid: int) -> bool:
    """Whether `gid` is this user's primary group and has no other members (Ubuntu's user-private group)."""
    if sys.platform == "win32":  # no POSIX groups (also what the imports below would find)
        return False
    try:
        import grp  # noqa: PLC0415 - POSIX only (no such module on Windows)
        import pwd  # noqa: PLC0415

        if gid != os.getgid():
            return False
        members = grp.getgrgid(gid).gr_mem
    except (ImportError, AttributeError, KeyError):
        return False
    return set(members) <= {pwd.getpwuid(os.getuid()).pw_name}


def _group_ok(st: os.stat_result) -> bool:
    """No group write bit, or a group that only this user is in."""
    return not st.st_mode & 0o020 or _own_group(st.st_gid)


def _private(path: Path) -> bool:
    """Whether `path` and every directory from its cache / `FASTFORKS_KERNEL_PATH` root down are private.

    Private: owned by this user and not world-writable or writable by a group with other members (cheap `stat`s).
    Anyone who can write there already is this user; for a shared, foreign or writable location the binary is
    hashed on every load and loaded from the hashed bytes.

    Windows (no POSIX owner / mode bits; ACLs are not checked): never private, so every load hashes the bytes it
    loads (a cubin library is read once per device and process; ~1 ms per MB).
    """
    if not hasattr(os, "getuid"):
        return False
    roots = {r.resolve() for r in (cache_root(), *read_caches(), *search_path(KERNEL_PATH_ENV))}
    uid = os.getuid()
    try:
        p = path.resolve()
        chain = [p]
        for d in p.parents:
            chain.append(d)
            if d in roots:
                break
        else:
            return False  # not below a known root
        return all(st.st_uid == uid and not st.st_mode & 0o002 and _group_ok(st) for st in map(os.stat, chain))
    except OSError:
        return False


def verified_binary(manifest: KernelManifest, device: torch.device) -> tuple[bytes | None, Path, str]:
    """`binary(manifest, device)` with its bytes: `(image, path, target)`.

    In a private location (`_private`) the stamp-verified file is trusted and `image` is `None` (the caller loads
    the path). Elsewhere the bytes are read once and hashed against the manifest on every load (stamps are not
    consulted), and those bytes are what gets loaded, so a swap after the check or a forged stamp cannot run other
    code.

    Raises:
        KernelUnavailableError: See `binary`; or the file does not match the manifest.
    """
    path, target = binary(manifest, device)
    if _private(path):
        return None, path, target
    spec = manifest.files[target]
    data = path.read_bytes()
    if len(data) != spec.size or hashlib.sha256(data).hexdigest() != spec.sha256:
        raise KernelUnavailableError(manifest.name, f"{path} does not match its manifest (size or SHA-256)")
    return data, path, target


# signature code -> `struct` code. p: pointer (tensor, int address or None), i: int32, l: int64, f: float32
_CODES = {"p": "P", "i": "i", "l": "q", "f": "f"}


class CubinModule:
    """A cubin / PTX module loaded into the current context of one device; launches on torch's current stream.

    Attributes:
        tag: `name@build_id:target`, recorded in results.
    """

    def __init__(self, manifest: KernelManifest, device: torch.device, signatures: Mapping[str, str]) -> None:
        """Load the module.

        Args:
            manifest: The library's manifest (kind `"cubin"`).
            device: CUDA device; the module is bound to its primary context.
            signatures: Kernel name -> argument types (`p`, `i`, `l`, `f`).

        Raises:
            KernelUnavailableError: See `binary`.
        """
        manifest = for_driver(manifest)
        device = cuda_device(device)
        image, path, target = verified_binary(manifest, device)
        self.tag = f"{manifest.tag}:{target}"
        self.device = device
        self.signatures = dict(signatures)
        self._smem: dict[str, int] = {}
        self._local = threading.local()  # per thread: kernel -> its `PreparedLaunch` (their slots are not shared)
        # bound once for the launch path: every attribute of the lazy `torch` module costs a lookup
        self._get_device, self._get_stream = torch._C._cuda_getDevice, torch._C._cuda_getCurrentRawStream  # noqa: SLF001
        lib = _driver()
        with torch.cuda.device(device):
            torch.zeros(1, device=device)  # make torch's primary context current
            self._image = (
                image if image is not None else path.read_bytes()
            )  # the driver may keep pointers into the image
            module = ctypes.c_void_p()
            res = lib.cuModuleLoadData(ctypes.byref(module), self._image)
            _check_load(res, f"cuModuleLoadData {manifest.files[target].name}", manifest, device)
            self._funcs = {}
            for k in signatures:
                if manifest.symbols and k not in manifest.symbols:  # a kernel newer than this build: not loaded
                    continue
                f = ctypes.c_void_p()
                res = lib.cuModuleGetFunction(ctypes.byref(f), module, k.encode())
                _check_load(res, f"cuModuleGetFunction {k}", manifest, device)
                self._funcs[k] = f

    @functools.cached_property
    def symbols(self) -> frozenset[str]:
        """The kernels this build has (`signatures` minus those its manifest does not list)."""
        return frozenset(self._funcs)

    def records(self, kernel: str) -> bool:
        """Whether a CUDA graph can hold a launch of `kernel` on this device (`_MAX_RECORDED`)."""
        size = struct.calcsize("@" + "".join(_CODES[c] for c in self.signatures[kernel]))
        return size <= _MAX_RECORDED or not torch.cuda.get_device_properties(self.device).is_integrated

    def max_threads(self, kernel: str) -> int:
        """Largest block size `kernel` launches with on this device (its register use can keep it below 1024)."""
        v = ctypes.c_int()
        # CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
        with torch.cuda.device(self.device):
            status = _driver().cuFuncGetAttribute(ctypes.byref(v), 0, self._funcs[kernel])
        _check(status, f"cuFuncGetAttribute {kernel}")
        return v.value

    def launch(
        self,
        kernel: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        *args: torch.Tensor | float | None,
        smem: int = 0,
    ) -> None:
        """Launch `kernel` with `args` packed by its signature (tensors become their data pointers).

        Through the calling thread's `PreparedLaunch` of `kernel`. Under `torch.compile` / `torch.export` the whole
        kernels model is one opaque op (`fastforks.stereo._module`), so launches always run eagerly.
        """
        launches = self._local.__dict__
        prepared = launches.get(kernel) or launches.setdefault(kernel, PreparedLaunch(self, kernel))
        if smem > 48 * 1024 and not torch.version.hip and self._smem.get(kernel, 0) < smem:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
            status = _libcuda().cuFuncSetAttribute(self._funcs[kernel], 8, ctypes.c_int(smem))
            _check(status, f"cuFuncSetAttribute {kernel}")
            self._smem[kernel] = smem
        prepared(grid, block, *args, smem=smem)


_SCRATCH: dict[int, int] = {}
"""AMD GPUs: the bytes of scratch memory per thread that the queue of a device has, as far as known.

A kernel that needs more makes the runtime give the queue a larger one. If the GPU still has work then, it can end in
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` and a dead queue (C-FoundationStereo's first call, ROCm 10.2 under WSL2),
so the first launch of such a kernel waits for the GPU before and after.
"""


_MAX_RECORDED = 4096
"""Bytes of arguments up to which the driver of a Jetson records a launch in a CUDA graph.

Above that `cuLaunchKernel` ends in a segmentation fault there while the stream is capturing (driver 540.4 of JetPack 6:
4352 bytes work, 4608 do not); the same launch without a graph works, and so do graphs on other GPUs.
"""


class PreparedLaunch:
    """`CubinModule.launch` of one kernel with its parameter buffer allocated once.

    Not thread-safe (the buffer is shared): `CubinModule.launch` keeps one per thread, and raises the kernel's attribute
    for dynamic shared memory above 48 KB.

    The buffer is passed whole (`CU_LAUNCH_PARAM_BUFFER_POINTER`), laid out with C's natural alignment, so a by-value
    struct spelled as its field codes (e.g. mvsanywhere's `MlpWeights`, 1890 floats) arrives contiguous.
    """

    def __init__(self, module: CubinModule, kernel: str) -> None:
        """Allocate the buffer of `kernel`'s signature."""
        signature = module.signatures[kernel]
        if kernel not in module.symbols:
            msg = f"{module.tag} does not export {kernel!r}. Check the selected build and its manifest."
            raise KernelUnavailableError(module.tag.partition("@")[0], msg)
        self._module, self._kernel, self._index = module, kernel, module.device.index
        self._func = module._funcs[kernel]  # noqa: SLF001 - the same class family
        self._cu = _driver().cuLaunchKernel
        self._get_device, self._get_stream = module._get_device, module._get_stream  # noqa: SLF001
        # HIP leaves out a last struct whose padding is not in the buffer: "0q" pads to a multiple of 8 bytes
        layout = struct.Struct("@" + "".join(_CODES[c] for c in signature) + ("0q" if torch.version.hip else ""))
        self._buf, self._size = (ctypes.c_char * max(layout.size, 1))(), ctypes.c_size_t(layout.size)
        self._pack, self._count = layout.pack_into, len(signature)
        self._pointers = [i for i, c in enumerate(signature) if c == "p"]
        # CU_LAUNCH_PARAM_BUFFER_POINTER, buffer, CU_LAUNCH_PARAM_BUFFER_SIZE, &size, CU_LAUNCH_PARAM_END (HIP's is 3)
        end = 3 if torch.version.hip else 0
        self._extra = (ctypes.c_void_p * 5)(1, ctypes.addressof(self._buf), 2, ctypes.addressof(self._size), end)
        if torch.version.hip:
            scratch = ctypes.c_int()
            status = _driver().cuFuncGetAttribute(ctypes.byref(scratch), 3, self._func)  # ..._LOCAL_SIZE_BYTES
            _check(status, f"hipFuncGetAttribute {kernel}")
            if scratch.value > _SCRATCH.get(self._index, 0):
                self._cu = functools.partial(self._launch_idle, scratch.value)
        elif not module.records(kernel):
            self._cu = self._launch_uncaptured

    def _launch_uncaptured(self, *args: Any) -> int:  # noqa: ANN401 - `cuLaunchKernel`'s
        """A launch that must not reach the driver under capture: see `_MAX_RECORDED`."""
        if torch.cuda.is_current_stream_capturing():
            msg = f"{self._kernel}: a Jetson's driver cannot record {self._size.value} bytes of arguments in a graph"
            raise RuntimeError(msg)
        return _driver().cuLaunchKernel(*args)

    def _launch_idle(self, scratch: int, *args: Any) -> int:  # noqa: ANN401 - `cuLaunchKernel`'s
        """The first launch of a kernel with more scratch memory than the queue has: see `_SCRATCH`."""
        launch = _driver().cuLaunchKernel
        if scratch > _SCRATCH.get(self._index, 0):
            if torch.cuda.is_current_stream_capturing():  # cannot wait here; its eager call was the first launch
                return launch(*args)
            torch.cuda.synchronize(self._index)
            if status := launch(*args):
                return status
            torch.cuda.synchronize(self._index)
            _SCRATCH[self._index] = scratch
            self._cu = launch
            return 0
        self._cu = launch
        return launch(*args)

    def __call__(
        self, grid: tuple[int, int, int], block: tuple[int, int, int], *args: torch.Tensor | float | None, smem: int = 0
    ) -> None:
        """Launch on torch's current stream, as `CubinModule.launch`."""
        current = self._get_device()
        if current != self._index:
            msg = f"{self._module.tag}: cannot launch {self._kernel} on cuda:{current}; the module is bound to "
            raise RuntimeError(msg + str(self._module.device))
        if len(args) != self._count:
            msg = f"{self._kernel}: {len(args)} arguments for {self._count} parameters"
            raise TypeError(msg)
        values: list[Any] = list(args)
        for i in self._pointers:
            a = values[i]
            # `isinstance(a, torch.Tensor)` costs more than the call of `data_ptr`
            if type(a) is not int:  # exact type: not a module
                values[i] = 0 if a is None else a.data_ptr()
        self._pack(self._buf, 0, *values)
        if status := self._cu(self._func, *grid, *block, smem, self._get_stream(current), None, self._extra):
            _check(status, self._kernel)


def current_stream() -> int:
    """Raw handle of torch's current CUDA stream (`torch.cuda.current_stream()` costs ~3 us more)."""
    return torch._C._cuda_getCurrentRawStream(torch._C._cuda_getDevice())  # noqa: SLF001


def linear(n: int, threads: int = 256) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """1-D launch for `n` grid-stride work items: `threads` per block, at most 65535 * 8 blocks."""
    return (min(max((n + threads - 1) // threads, 1), 65535 * 8), 1, 1), (threads, 1, 1)


def cubin_library(manifest: Path, signatures: Mapping[str, str]) -> Callable[[torch.device], CubinModule]:
    """The `load(device)` function of a cubin kernel library: one `CubinModule` per device, loaded on first use.

    Args:
        manifest: The library's `manifest.toml`.
        signatures: Kernel name -> argument types (`p`, `i`, `l`, `f`), matching the `extern "C"` kernels.
    """

    @functools.cache
    def _load(device: torch.device) -> CubinModule:
        return CubinModule(_load_manifest(manifest), device, signatures)

    def load(device: torch.device) -> CubinModule:
        """Load the library on `device` (once per device).

        Raises:
            KernelUnavailableError: No usable binary for this GPU / driver (the message says why).
        """
        return _load(cuda_device(device))

    return load


# In-memory files of loaded images stay open: dlopen finds loaded objects by path, so a closed and reused
# `/proc/self/fd/N` would hand the next library the previous one's handle.
_IMAGE_FDS: list[int] = []


def _load_image(image: bytes, name: str) -> ctypes.CDLL:
    """`dlopen` the bytes `image` through an anonymous in-memory file (kept open for the process lifetime)."""
    if sys.platform != "linux":  # memfd_create is Linux-only (Windows loads its DLLs from a file)
        msg = f"in-memory kernel images need Linux, not {sys.platform}"
        raise OSError(msg)
    fd = os.memfd_create(name)
    try:
        with os.fdopen(os.dup(fd), "wb", closefd=True) as f:
            f.write(image)
        lib = ctypes.CDLL(f"/proc/self/fd/{fd}")
    except BaseException:
        os.close(fd)
        raise
    _IMAGE_FDS.append(fd)
    return lib


_FATBIN = b"\x50\xed\x55\xba\x01\x00\x10\x00"  # a fat binary's magic, version 1 and header size 16; then its size


def _check_gpu_code(image: bytes, manifest: KernelManifest, device: torch.device) -> None:
    """Load and unload the GPU code embedded in the shared library `image` once.

    The CUDA runtime loads it at the first launch: a driver that rejects it would fail inside a model call, where
    `auto` can no longer choose portable.
    """
    lib = _libcuda()
    with torch.cuda.device(device):
        torch.zeros(1, device=device)  # make torch's primary context current
        at = image.find(_FATBIN)
        while at >= 0:
            end = at + 16 + int.from_bytes(image[at + 8 : at + 16], "little")
            module = ctypes.c_void_p()
            res = lib.cuModuleLoadData(ctypes.byref(module), image[at:end])
            _check_load(res, f"cuModuleLoadData of {manifest.name}'s GPU code", manifest, device)
            _check_load(lib.cuModuleUnload(module), "cuModuleUnload", manifest, device)
            at = image.find(_FATBIN, end)


_DLL_DIR: list[Path] = []  # this process's directory of verified DLL copies (created on first use)
_DLL_LOCK = threading.Lock()
_STALE_DLL_DIR_S = 3600.0  # fixed: an hour; a test run starts hundreds of processes (a day kept 1.9 GB of copies)
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x800  # LoadLibraryExW flag: dependencies only from System32 (nvcuda.dll, the OS)


def _dll_dir() -> Path:
    r"""A new directory in the user's temp directory for this process's DLL copies; sweeps hour-old ones first.

    The temp directory (`%LOCALAPPDATA%\Temp`) is writable by this user (and administrators / SYSTEM) only, by the
    profile's default ACL. A copy stays locked by Windows while loaded, so a sweep only removes copies no process holds;
    a live process whose directory lost every file that way makes it again on its next load (`_load_dll_image`).
    """
    with _DLL_LOCK:
        if not _DLL_DIR:
            base = Path(tempfile.gettempdir())
            for d in base.glob("fastforks-dll-*"):
                try:
                    if time.time() - d.stat().st_mtime > _STALE_DLL_DIR_S:
                        shutil.rmtree(d, ignore_errors=True)
                except OSError:
                    continue
            _DLL_DIR.append(Path(tempfile.mkdtemp(prefix="fastforks-dll-")))
        return _DLL_DIR[0]


def _load_dll_image(image: bytes, name: str) -> ctypes.CDLL:
    """Windows: load the verified bytes `image` through a new file in a per-user private directory.

    Windows cannot load a DLL from memory; the copy is written exclusively (never an existing file) by this process
    right before loading, and its only dependencies come from System32 (the CUDA runtime is linked statically). Each
    load gets its own file (`<stem>.<n><suffix>` once the name is taken), as each Linux load gets its own memfd.
    """
    # `name` is the cache blob's name (the SHA-256, no suffix) for a downloaded library: LoadLibrary appends ".dll" to
    # a path without a suffix and then does not find the copy, so the copy always ends in ".dll"
    stem, suffix = os.path.splitext(name)  # noqa: PTH122 - a bare file name, not a path
    if suffix.lower() != ".dll":
        stem, suffix = name, ".dll"
    directory = _dll_dir()
    n = 0
    retried = False
    while True:
        path = directory / (f"{stem}{suffix}" if n == 0 else f"{stem}.{n}{suffix}")
        try:
            with path.open("xb") as f:
                f.write(image)
        except FileExistsError:
            n += 1
            continue
        except FileNotFoundError:
            if retried:
                raise
        else:
            try:
                return ctypes.CDLL(str(path), winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32)
            except OSError:
                if retried or path.exists():
                    raise
        # Another fastforks process can sweep the directory before the write or the copy before Windows locks it.
        directory.mkdir(exist_ok=True)
        retried = True


@functools.cache
def _idle_for_scratch() -> type:
    from torch.overrides import TorchFunctionMode  # noqa: PLC0415 - a dispatch mode imports torch._dynamo: 0.7 s

    class IdleForScratch(TorchFunctionMode):
        seen: ClassVar[set[tuple[object, ...]]] = set()

        def __torch_function__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:  # noqa: ANN401
            name = getattr(func, "__name__", "")
            if not (name == "topk" or "attention" in name or "transformer" in name):
                return func(*args, **kwargs or {})
            call = name, *((a.shape, a.dtype) if isinstance(a, torch.Tensor) else str(a) for a in args)
            if call in self.seen or torch.cuda.is_current_stream_capturing():
                return func(*args, **kwargs or {})
            self.seen.add(call)
            torch.cuda.synchronize()
            out = func(*args, **kwargs or {})
            torch.cuda.synchronize()
            return out

    return IdleForScratch


def idle_for_scratch() -> AbstractContextManager[object]:
    """AMD GPUs, for calls with new input shapes: PyTorch's kernels with much scratch memory first run on an idle GPU.

    `_SCRATCH` tells why; it knows our kernels only. Of PyTorch's 43000 for gfx1100 `topk` needs up to 4236 bytes, its
    attention (AOTriton) 2372 in fp16 and 5152 in fp32, others at most 912 (SAM ViT-H's first call ended the queue).
    """
    return _idle_for_scratch()()


def _reserve_scratch(lib: ctypes.CDLL, name: str, device: torch.device) -> None:
    """Give the queue the scratch memory of the kernels in `lib`: see `_SCRATCH`."""
    with torch.cuda.device(device):
        torch.cuda.synchronize()
        if (size := lib.reserve_scratch()) < 0:
            _check(-size, f"{name} reserve_scratch")
        index = torch.cuda.current_device()
        _SCRATCH[index] = max(size, _SCRATCH.get(index, 0))


def shared_library(manifest: Path, device: torch.device) -> tuple[ctypes.CDLL, str]:
    """Load the `.so` (Windows: `.dll`) of a shared kernel library for `device`; returns it and its tag.

    The tag is `name@build_id:target`. On Windows `manifest.windows.toml` replaces `manifest` (`platform_manifest`).

    Raises:
        KernelUnavailableError: No usable binary for this GPU / driver / OS, or the library does not load.
    """
    m = for_driver(_load_manifest(manifest))
    image, path, target = verified_binary(m, device)
    if m.amd:
        _libhip()  # PyTorch's HIP runtime is loaded: the library binds to that one
    elif driver_version() < m.toolkit:
        _check_gpu_code(path.read_bytes() if image is None else image, m, cuda_device(device))
    try:
        # a shared or writable location loads the verified bytes, not the file name (no check-to-load race)
        if image is None:
            lib = ctypes.CDLL(str(path))
        elif sys.platform == "win32":
            lib = _load_dll_image(image, path.name)
        else:
            lib = _load_image(image, path.name)
    except OSError as e:
        raise KernelUnavailableError(m.name, f"cannot load {path.name}: {e}") from e
    if m.amd:
        _reserve_scratch(lib, m.name, device)
    return lib, f"{m.tag}:{target}"


_FALLBACKS: Counter[tuple[str, str]] = Counter()
_FALLBACK_LOCK = threading.Lock()


def note_fallback(library: str, what: str) -> None:
    """Count one call that a kernel library routed to its validated non-kernel path (e.g. an unsupported geometry).

    Such routing is part of a kernels backend's golden-checked numerics, not a silent fallback of the backend; the
    counts make it visible (`fallbacks()`), and the first occurrence of each case is logged.
    """
    with _FALLBACK_LOCK:
        _FALLBACKS[library, what] += 1
        first = _FALLBACKS[library, what] == 1
    if first:
        log.info("%s: %s runs without the custom kernel", library, what)


T = TypeVar("T")
_AUTO_FAILED: dict[tuple[object, str], float] = {}  # when to try again
_AUTO_RETRY_S = 300.0


def auto_kernels(load: Callable[[torch.device], T], device: torch.device, logger: logging.Logger) -> T | None:
    """`mode="auto"` of a per-call function: the kernel library `load(device)`, or None for the portable path.

    A library that cannot load is remembered for the process, so calls do not retry it, and one WARNING says so: the
    portable path can be orders of magnitude slower (fundamental-matrix RANSAC ~400x), which an INFO hid. A failed
    download is tried again after five minutes (the server may be back; a missing file costs ~120 ms per try).
    """
    key = load, str(device)
    if time.monotonic() < _AUTO_FAILED.get(key, 0.0):
        return None
    try:
        return load(device)
    except KernelUnavailableError as e:
        with _FALLBACK_LOCK:
            first = key not in _AUTO_FAILED
            retry = isinstance(e.__cause__, WeightsDownloadError)
            _AUTO_FAILED[key] = time.monotonic() + _AUTO_RETRY_S if retry else math.inf
        if first:
            logger.warning(
                "%s kernels unavailable on %s (%s); mode='auto' runs the much slower portable path",
                e.library,
                device,
                e.reason,
            )
        return None


def fallbacks() -> dict[tuple[str, str], int]:
    """Counts of `note_fallback` cases since the last `reset_fallbacks()`, keyed by `(library, case)`."""
    with _FALLBACK_LOCK:
        return dict(_FALLBACKS)


def reset_fallbacks() -> None:
    """Clear the `fallbacks()` counts."""
    with _FALLBACK_LOCK:
        _FALLBACKS.clear()


_CALLS = itertools.count(1)
_call = 0


def begin_call() -> None:
    """Start one model call (`Model._session`): the kernel files it downloads log one line."""
    global _call  # noqa: PLW0603 - one process-wide counter
    _call = next(_CALLS)


_SLOTS = 1024  # fixed: launch checks per fp32 buffer of a `checked` run (4 KB; more launches: one more buffer + sync)

# the output checks of the running `checked` call on this thread (a `_Checks`), or None
_CHECKS = threading.local()


class _Checks:
    """One run's launch checks: each launch's output sum in an fp32 slot, all read with one copy per buffer.

    Only the sum reduction runs on the device; `isfinite` / `stack` would load their kernels on the first call
    (+35 / +7 ms on an RTX 5060 Ti).
    """

    def __init__(self) -> None:
        self.buffers: list[torch.Tensor] = []
        self.used = 0  # slots used, over all buffers
        self.launches: list[tuple[int, Callable[[], Callable[[], None] | None], Callable[[], None]]] = []

    def add(
        self, output: torch.Tensor, widen: Callable[[], Callable[[], None] | None], refund: Callable[[], None]
    ) -> None:
        """Queue the sum of `output` (inf / NaN anywhere: a non-finite sum)."""
        if self.used == len(self.buffers) * _SLOTS or self.buffers[-1].device != output.device:
            self.used = len(self.buffers) * _SLOTS
            self.buffers.append(torch.empty(_SLOTS, device=output.device))
        slot = self.buffers[-1][self.used % _SLOTS]
        torch.sum(output, tuple(range(output.dim())), dtype=torch.float32, out=slot)
        self.launches.append((self.used, widen, refund))
        self.used += 1

    def finite(self) -> list[bool]:
        """Per launch: its output was finite (one host sync per buffer)."""
        ends = {n // _SLOTS: n % _SLOTS + 1 for n, _, _ in self.launches}
        values = {i: self.buffers[i][:k].tolist() for i, k in ends.items()}
        return [math.isfinite(values[n // _SLOTS][n % _SLOTS]) for n, _, _ in self.launches]


def checking() -> bool:
    """Whether a `checked` call runs on this thread (its launches record their checks with `defer_check`)."""
    return getattr(_CHECKS, "run", None) is not None


def defer_check(
    output: torch.Tensor, widen: Callable[[], Callable[[], None] | None], refund: Callable[[], None]
) -> None:
    """Record a launch's output check in the running `checked` call: it fails when `output` has an inf or NaN.

    `widen()` switches the launcher to a wider variant and returns how to undo that, or `None` if it has none left;
    `refund()` gives the launch back to the launcher's checked-launch budget when the call runs again.
    """
    _CHECKS.run.add(output, widen, refund)


def checked(fn: Callable[..., T], *args: object, **kwargs: object) -> T:
    """`fn(*args, **kwargs)`, run again while a launch it recorded with `defer_check` failed and has a fallback.

    The model call's (`Model`'s kernels entry points) or a CUDA graph warm-up's: one host sync per run, only if a
    launch recorded a check. The first failed launch (later ones may only see its NaN) switches its launcher and the
    call runs again; a launcher with no wider variant left (non-finite inputs, not an overflow) gets its variant of
    the call's start back, and the output is returned as is. A nested call checks its own launches. An error that `fn`
    raised (a check that met the inf first) counts only if the call does not run again.
    """
    outer = getattr(_CHECKS, "run", None)
    undo: dict[Callable[[], Callable[[], None] | None], Callable[[], None]] = {}
    try:
        while True:
            _CHECKS.run = run = _Checks()
            error: Exception | None = None
            out: Any = None
            try:
                out = fn(*args, **kwargs)
            except Exception as e:
                if not run.launches:
                    raise
                error = e
            if not run.launches:
                return out
            finite = run.finite()
            bad = next((w for (_, w, _), ok in zip(run.launches, finite, strict=True) if not ok), None)
            if bad is None or (step := bad()) is None:
                if bad is not None and bad in undo:
                    undo[bad]()
                if error is not None:
                    try:
                        raise error
                    finally:
                        del error  # its traceback holds this frame
                return out
            undo.setdefault(bad, step)
            for _, w, refund in run.launches:  # the rerun launches them again: only the returned run counts
                if w != bad:
                    refund()
    finally:
        _CHECKS.run = outer
