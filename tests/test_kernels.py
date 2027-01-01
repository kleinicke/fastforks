from __future__ import annotations

import contextlib
import copy
import ctypes
import dataclasses
import hashlib
import importlib
import itertools
import os
import re
import struct
import sys
import threading
import time
import tomllib
import types
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch

import build_hip_kernels
import build_kernels
import platform_check
from fastforks import KernelUnavailableError
from fastforks._core import kernels, registry
from fastforks._core.kernel_symbols import expand_export_macros
from fastforks._core.kernels import read_manifest, select_target
from fastforks._core.licences import licence_class

LIBS = Path(kernels.__file__).parents[1] / "kernels"
BUILT = sorted(p.parent for p in LIBS.glob("*/build.toml"))
ALL = ["sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "compute_80"]


@pytest.mark.parametrize(
    ("arch", "want"),
    [
        ((8, 0), "sm_80"),
        ((8, 6), "sm_86"),
        ((8, 7), "sm_86"),  # Orin: same major, lower minor SASS
        ((8, 9), "sm_89"),
        ((9, 0), "sm_90"),
        ((10, 0), "compute_80"),  # B200: no SASS of major 10 -> PTX
        ((12, 0), "sm_120"),
        ((12, 1), "sm_120"),
        ((7, 5), "sm_75"),
        ((7, 0), None),  # Volta: older than every target
    ],
)
def test_select_target(arch, want):
    assert select_target(ALL, arch) == want


@pytest.mark.parametrize(
    ("name", "env", "want"),
    [
        ("NVIDIA GeForce RTX 5060 Ti", "", True),
        ("NVIDIA L4", "", False),
        ("NVIDIA RTX A6000", "", False),
        ("NVIDIA L4", "fp16", True),
        ("NVIDIA GeForce RTX 4090", "FP32", False),
    ],
)
def test_half_rate_fp32_acc(monkeypatch, name, env, want):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d=None: name)
    monkeypatch.setenv("FASTFORKS_ACC", env)
    assert kernels.half_rate_fp32_acc(torch.device("cuda", 0)) is want


@pytest.mark.parametrize(
    ("name", "arch", "why"),
    [
        ("NVIDIA GeForce RTX 2080 Ti", (7, 5), None),
        ("NVIDIA GeForce RTX 2060 SUPER", (7, 5), None),
        ("NVIDIA TITAN RTX", (7, 5), None),
        ("Quadro RTX 4000", (7, 5), None),
        ("GRID RTX6000-8Q", (7, 5), None),
        ("Tesla T4", (7, 5), None),
        ("NVIDIA GeForce RTX 5060 Ti", (12, 0), None),
        ("NVIDIA GeForce GTX 1660 Ti", (7, 5), "no tensor cores"),
        ("NVIDIA T400 4GB", (7, 5), "no tensor cores"),
        ("NVIDIA T1000", (7, 5), "no tensor cores"),
        ("NVIDIA GeForce MX450", (7, 5), "no tensor cores"),
        ("Tesla V100-SXM2-16GB", (7, 0), "no binary for sm_70"),
        ("NVIDIA GeForce GTX 1080", (6, 1), "no binary for sm_61"),
    ],
)
def test_kernels_need_the_tensor_cores_of_turing_or_newer(monkeypatch, name, arch, why):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: arch)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d=None: name)
    reason = kernels.gpu_reason(torch.device("cuda", 0))
    assert reason is None if why is None else why in reason


@pytest.mark.parametrize("lib", BUILT, ids=lambda p: p.name)
def test_every_desktop_library_is_built_for_turing(lib):
    assert "sm_75" in tomllib.loads((lib / "build.toml").read_text())["targets"]


def test_select_target_prefers_newest_ptx():
    assert select_target(["compute_80", "compute_90"], (12, 0)) == "compute_90"
    assert select_target(["compute_80", "compute_90"], (8, 9)) == "compute_80"


@pytest.mark.parametrize(
    ("targets", "arch", "want"),
    [
        (["gfx1100", "gfx11-generic"], "gfx1100", "gfx1100"),
        (["gfx1100", "gfx11-generic"], "gfx1101", "gfx11-generic"),
        (["gfx1100"], "gfx1101", None),
        (["gfx1100", "gfx11-generic"], "gfx1201", None),
        (["gfx90a"], "gfx90a:sramecc+:xnack-", "gfx90a"),
        (["gfx11-generic", "gfx1100"], "gfx1100", "gfx1100"),
        (["gfx11-generic", "gfx12-generic"], "gfx1151", "gfx11-generic"),
        (["gfx11-generic", "gfx12-generic"], "gfx1201", "gfx12-generic"),
        (["gfx11-generic", "gfx12-generic"], "gfx1170", None),  # generic targets of their own
        (["gfx11-generic", "gfx12-generic"], "gfx1250", None),
        (["gfx11-generic", "gfx12-generic"], "gfx1030", None),
    ],
)
def test_select_gfx(targets, arch, want):
    assert kernels.select_gfx(targets, arch) == want


def _hip_manifest(tmp_path):
    text = (LIBS / "dpt_resize" / "manifest.toml").read_text(encoding="utf-8")
    text = text.replace('kind = "cubin"', 'kind = "cubin"\nos = "hip"').replace("sm_89 =", "gfx1100 =")
    lines = [line for line in text.splitlines() if not re.match(r"(sm|compute)_\d+ =", line)]
    path = tmp_path / "manifest.hip.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _patch_amd(monkeypatch, arch="gfx1100"):
    """One AMD GPU behind a ROCm PyTorch; touches no real GPU."""
    _patch_gpu(monkeypatch, (0, 0), (11, 0))
    monkeypatch.setattr(torch.version, "hip", "7.17.0")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _d: types.SimpleNamespace(gcnArchName=arch))


def test_amd_loads_only_hip_builds(monkeypatch, tmp_path):
    """ROCm PyTorch takes `manifest.hip.toml`, names a library without one, and no vendor runs the other's build."""
    device = torch.device("cuda", 0)
    _patch_amd(monkeypatch)
    cuda = tmp_path / "manifest.toml"
    with pytest.raises(KernelUnavailableError, match="no build for AMD GPUs yet"):
        kernels.cubin_library(cuda, {})(device)
    path = _hip_manifest(tmp_path)
    assert kernels.platform_manifest(cuda) == path
    hip, nvidia = read_manifest(path), read_manifest(LIBS / "dpt_resize" / "manifest.toml")
    assert kernels.device_target(hip, device) == "gfx1100"
    with pytest.raises(KernelUnavailableError, match="this build is for NVIDIA GPUs"):
        kernels.device_target(nvidia, device)
    _patch_amd(monkeypatch, "gfx1030")
    with pytest.raises(KernelUnavailableError, match=r"no binary for gfx1030 \(built: gfx1100\)"):
        kernels.device_target(hip, device)
    _patch_gpu(monkeypatch, (13, 0))
    with pytest.raises(KernelUnavailableError, match="this build is for AMD GPUs"):
        kernels.device_target(hip, device)


def _on_windows(monkeypatch):
    monkeypatch.setattr(kernels, "_WINDOWS", True)
    monkeypatch.setattr(kernels, "_host", lambda: "windows")


@pytest.mark.parametrize(("hip", "runs"), [("7.2.53211-158bd99533", False), ("7.15.26333", True), ("8.0.1", True)])
def test_amd_kernels_need_rocm_10(monkeypatch, tmp_path, hip, runs):
    """ROCm 7.2, in ComfyUI's package for AMD, returned wrong results: there `auto` is portable."""
    _patch_amd(monkeypatch)
    monkeypatch.setattr(kernels, "_host", lambda: "linux")
    monkeypatch.setattr(torch.version, "hip", hip)
    manifest = read_manifest(_hip_manifest(tmp_path))
    if runs:
        assert kernels.device_target(manifest, torch.device("cuda", 0)) == "gfx1100"
    else:
        with pytest.raises(KernelUnavailableError, match=r"need PyTorch for ROCm 10\.0 or newer.* HIP 7\.2;"):
            kernels.device_target(manifest, torch.device("cuda", 0))


def test_amd_on_windows_takes_code_objects_and_dlls(monkeypatch, tmp_path):
    """The code objects of Linux and the DLLs of `manifest.hip.windows.toml` run there, on RDNA 3 and 4."""
    device = torch.device("cuda", 0)
    _patch_amd(monkeypatch)
    _on_windows(monkeypatch)
    path = _hip_manifest(tmp_path)
    cubin = read_manifest(path)
    shared = dataclasses.replace(cubin, kind="shared")
    assert kernels.platform_manifest(tmp_path / "manifest.toml") == path
    assert kernels.device_target(cubin, device) == "gfx1100"
    assert "no Windows DLL build for AMD GPUs" in kernels.platform_reason(shared)
    own = tmp_path / "manifest.hip.windows.toml"
    text = path.read_text(encoding="utf-8")
    own.write_text(text.replace('"cubin"', '"shared"').replace('os = "hip"', 'os = "hip-windows"'), encoding="utf-8")
    assert kernels.platform_manifest(tmp_path / "manifest.toml") == own
    dlls = read_manifest(own)
    assert dlls.amd
    assert kernels.device_target(dlls, device) == "gfx1100"
    _patch_amd(monkeypatch, "gfx1201")
    newer = dataclasses.replace(cubin, files={"gfx12-generic": cubin.files["gfx1100"]})
    assert kernels.device_target(newer, device) == "gfx12-generic"
    monkeypatch.setattr(kernels, "_host", lambda: "linux")
    assert kernels.device_target(newer, device) == "gfx12-generic"
    assert kernels.platform_manifest(tmp_path / "manifest.toml") == path
    assert kernels.platform_reason(shared) is None
    assert "Windows build" in kernels.platform_reason(dlls)


def test_amd_on_windows_uses_the_runtime_of_pytorch(monkeypatch):
    """By the handle of the loaded DLL, for modules and page-locked memory; AMD's driver can have another copy."""
    from fastforks.shared import host_blocks  # noqa: PLC0415

    _patch_amd(monkeypatch)
    _on_windows(monkeypatch)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    handle, dll = Mock(return_value=5), Mock()
    windll = types.SimpleNamespace(kernel32=types.SimpleNamespace(GetModuleHandleW=handle))
    monkeypatch.setattr(kernels.ctypes, "windll", windll, raising=False)
    monkeypatch.setattr(kernels.ctypes, "CDLL", dll)
    assert kernels._open_hip().cuLaunchKernel is dll.return_value.hipModuleLaunchKernel
    assert host_blocks._windows_runtime() is dll.return_value
    assert {c.args for c in handle.call_args_list} == {("amdhip64_7.dll",)}
    assert {(c.args, c.kwargs["handle"]) for c in dll.call_args_list} == {(("amdhip64_7.dll",), 5)}
    handle.return_value = None
    with pytest.raises(OSError, match=r"PyTorch has not loaded amdhip64_7\.dll"):
        kernels._open_hip()


AMD_DLLS = sorted(LIBS.glob("*/manifest.hip.windows.toml"))


def test_amd_dlls_are_as_new_as_the_linux_builds():
    """Every shared library for AMD GPUs has DLLs for the same GPUs, built from the same sources."""

    def builds(system):
        found = map(read_manifest, sorted(LIBS.glob("*/manifest.hip*.toml")))
        return {m.name: set(m.files) for m in found if m.kind == "shared" and m.system == system}

    assert builds("hip-windows") == builds("hip")
    for path in AMD_DLLS:
        dll, so = (tomllib.loads(p.read_text(encoding="utf-8")) for p in (path, path.with_name("manifest.hip.toml")))
        assert dll["sources_sha256"] == so["sources_sha256"], f"{path.parent.name}: push to build/hip-windows"


def amd_functions(lib):
    """The C API that the AMD build of a shared library exports: a DLL has only what this names."""
    sources = tomllib.loads((lib / "build.toml").read_text(encoding="utf-8"))["sources"]
    return build_hip_kernels.functions(lib, build_hip_kernels.compiled_sources(lib, sources)), sources


@pytest.mark.parametrize("path", AMD_DLLS, ids=lambda p: p.parent.name)
def test_amd_dlls_export_the_whole_api(path):
    """A `.hip.cu` that includes its `.cu` exports that file's functions too (three DLLs lacked them)."""
    exported, sources = amd_functions(path.parent)
    assert set(exported) >= set(build_kernels.c_exports(path.parent, {"sources": sources}))


@pytest.mark.skipif(sys.platform != "win32" or not torch.version.hip, reason="needs Windows and a ROCm PyTorch")
def test_amd_dlls_load_next_to_pytorch():
    """No GPU needed: PyTorch's runtime has the name we look for, and our DLLs take it, not a second copy."""
    k32 = getattr(ctypes, "windll").kernel32  # noqa: B009 - Windows only
    k32.K32GetModuleFileNameExW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]

    def runtimes():
        k32.K32EnumProcessModules.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
        handles, size = (ctypes.c_void_p * 2048)(), ctypes.c_uint()
        assert k32.K32EnumProcessModules(ctypes.c_void_p(-1), handles, ctypes.sizeof(handles), ctypes.byref(size))
        name, found = ctypes.create_unicode_buffer(1024), []
        for h in handles[: size.value // ctypes.sizeof(ctypes.c_void_p)]:
            k32.K32GetModuleFileNameExW(ctypes.c_void_p(-1), h, name, len(name))
            found += [name.value] if Path(name.value).name.lower() == kernels.hip_dll() else []
        return found

    torch.cuda.is_available()
    before = runtimes()
    assert len(before) == 1, before
    assert "system32" not in before[0].lower(), before
    assert kernels.loaded_dll(kernels.hip_dll()) is not None
    tried = 0
    for path in AMD_DLLS:
        m = read_manifest(path)
        for spec in m.files.values():
            files = [f for d in kernels.search_path(kernels.KERNEL_PATH_ENV) if (f := d / m.name / spec.name).is_file()]
            if files:
                image = files[0].read_bytes()
                assert hashlib.sha256(image).hexdigest() == spec.sha256
                lib = kernels._load_dll_image(image, spec.name)
                for function in (*amd_functions(LIBS / m.name)[0], "reserve_scratch"):
                    assert hasattr(lib, function), f"{spec.name} lacks {function}"
                tried += 1
    assert runtimes() == before
    assert tried or not kernels.search_path(kernels.KERNEL_PATH_ENV), "FASTFORKS_KERNEL_PATH has none of the DLLs"


def test_amd_headers_repeat_the_shared_declarations():
    """`kernels/hip/` has its own convolutions: what callers and Python see of a header is the same text in both."""

    def part(folder, name, start, stop):
        text = (folder / name).read_text(encoding="utf-8")
        return text[text.index(start) : text.index(stop)]

    for name, start, stop in (
        ("act.h", "// act: 0 none", "\x00"),
        ("brick_conv.h", "struct Volume {", "};\n// y[N, O, H, W, K]"),
        ("brick_conv.h", "struct BrickConv {", "    int stages, run, runs;"),
        ("fused_conv.h", "struct Conv {", "// Finishes the sums"),
        ("fused_conv.h", "struct Columns {", "__host__ __device__ inline int out_size"),
        ("fused_conv.h", "static Conv conv2d(", "    return {(const Hf*)x"),
    ):
        if stop == "\x00":  # to the end of the file
            texts = [(d / name).read_text(encoding="utf-8").partition(start)[2] for d in (LIBS, LIBS / "hip")]
        else:
            texts = [part(d, name, start, stop) for d in (LIBS, LIBS / "hip")]
        assert texts[0] == texts[1] != "", f"{name}: {start}"


@pytest.mark.parametrize(("hip", "want"), [(None, (12, 0)), ("7.17.0", (11, 0))])
def test_an_amd_gpu_is_no_nvidia_generation(monkeypatch, hip, want):
    """PyTorch calls an RX 9070 XT (12, 0), as NVIDIA's Blackwell."""
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    assert kernels.compute_capability(0) == want


@pytest.mark.parametrize(
    ("hip", "built_in", "want"),
    [("7.17.0", [1, 0], 1), ("7.17.0", [0, 1], 0), ("7.17.0", [1], 0), ("7.17.0", [1, 1], 0), (None, [1, 0], 0)],
)
def test_the_default_gpu_is_a_card(monkeypatch, hip, built_in, want):
    """A PC with a Ryzen 9 7950X3D and an RX 9070 XT: PyTorch's device 0 is the processor's graphics."""
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(built_in))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: types.SimpleNamespace(is_integrated=built_in[d if isinstance(d, int) else d.index]),
    )
    assert kernels.default_gpu() == torch.device("cuda", want)


@pytest.mark.parametrize(("hip", "end"), [(None, 0), ("7.17.0", 3)])
def test_launch_ends_its_parameters_as_the_driver_expects(monkeypatch, hip, end):
    """CU_LAUNCH_PARAM_END is 0, HIP_LAUNCH_PARAM_END 3; the dynamic shared memory limit is a CUDA attribute only."""
    got = []
    module = _cubin_module(monkeypatch, "p", lambda *args: got.append(args[-1][4] or 0))
    monkeypatch.setattr(torch.version, "hip", hip)
    raised = []
    lib = types.SimpleNamespace(
        cuLaunchKernel=kernels._libcuda.cuLaunchKernel,
        cuFuncSetAttribute=lambda *_a: raised.append(1) or 0,
        cuFuncGetAttribute=lambda *_a: 0,
    )
    monkeypatch.setattr(kernels, "_driver", lambda: lib)
    monkeypatch.setattr(kernels, "_libcuda", lambda: lib)
    module.launch("example", (1, 1, 1), (1, 1, 1), None, smem=64 * 1024)
    assert got == [end]
    assert bool(raised) == (hip is None)


@pytest.mark.parametrize(("hip", "size"), [(None, 12), ("7.17.0", 16)])
def test_parameters_reach_the_end_of_a_last_struct_on_amd(monkeypatch, hip, size):
    """HIP drops a by-value struct whose trailing padding is not in the buffer: the kernel then reads garbage."""
    got = []
    module = _cubin_module(
        monkeypatch, "pi", lambda *args: got.append(ctypes.cast(args[-1][3], ctypes.POINTER(ctypes.c_size_t))[0])
    )
    monkeypatch.setattr(torch.version, "hip", hip)
    lib = types.SimpleNamespace(cuLaunchKernel=kernels._libcuda.cuLaunchKernel, cuFuncGetAttribute=lambda *_a: 0)
    monkeypatch.setattr(kernels, "_driver", lambda: lib)
    module.launch("example", (1, 1, 1), (1, 1, 1), None, 1)
    assert got == [size]


@pytest.mark.parametrize(
    ("has", "capturing", "want"),
    [
        (0, False, ["wait", "launch", "wait", "launch"]),
        (4096, False, ["launch", "launch"]),
        (0, True, ["launch", "launch"]),
    ],
)
def test_first_launch_that_needs_more_scratch_memory_waits_on_amd(monkeypatch, has, capturing, want):
    """AMD's runtime enlarges a queue's scratch memory: not while the GPU works, and never inside a capture."""
    got = []
    module = _cubin_module(monkeypatch, "p", lambda *_a: got.append("launch") or 0)
    monkeypatch.setattr(torch.version, "hip", "7.17.0")
    monkeypatch.setattr(kernels, "_SCRATCH", {0: has})

    def attribute(value, code, _func) -> int:
        assert code == 3  # HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        value._obj.value = 1024
        return 0

    lib = types.SimpleNamespace(cuLaunchKernel=kernels._libcuda.cuLaunchKernel, cuFuncGetAttribute=attribute)
    monkeypatch.setattr(kernels, "_driver", lambda: lib)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: got.append("wait"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    for _ in range(2):
        module.launch("example", (1, 1, 1), (1, 1, 1), None)
    assert got == want
    assert {0: has if capturing else max(has, 1024)} == kernels._SCRATCH


ALL_LIBS = sorted(p.parent for p in LIBS.glob("*/__init__.py") if p.parent != LIBS)
_LB = r"(?:__launch_bounds__\s*\([^)]*\)\s+)?"
_KERNEL = re.compile(rf'extern\s+"C"\s+__global__\s+{_LB}void\s+{_LB}(\w+)\s*\(([^)]*)\)')
_MACRO = re.compile(r"^#define\s+(\w+)\((\w+(?:\s*,\s*\w+)*)\)\s+((?:.*\\\n)*.*)$", re.MULTILINE)
_OBJ_MACRO = re.compile(r"^#define\s+(\w+)[ \t]+((?:.*\\\n)*.*)$", re.MULTILINE)  # no parameters
_CODES = {"long long": "l", "int64_t": "l", "int": "i", "int32_t": "i", "float": "f"}


def _code(param: str, structs: dict[str, str]) -> str:
    """Launch-argument code of one C parameter (`const __half* __restrict__ x` -> `p`, `long long n` -> `l`).

    By-value structs map through the library's `STRUCTS` (type name -> codes of its fields)."""
    p = " ".join(param.split())
    if "*" in p:
        return "p"
    t = p.removeprefix("const ").rsplit(" ", 1)[0].removesuffix(" const")
    return {**_CODES, **structs}.get(t, f"?{p}")


def _instantiate(body: str, names: list[str], args: str) -> str | None:
    vals = [a.strip() for a in args.split(",")]
    if len(vals) != len(names):
        return None
    text = body.replace("\\\n", " ")
    for par, v in zip(names, vals, strict=True):
        text = re.sub(rf'\s*##\s*{par}\b|\b{par}\s*##\s*|(?<!")\b{par}\b', v, text)  # not `extern "C"`
    return text


def _expand(src: str) -> str:
    """`src` plus its kernel macros instantiated (`#define K(V) ... name_v##V(...)` / `#define K(name, B) ... name(...)`
    and `K(1)` / `K(k_32, 32)` lines); a (parameter-list) macro as a kernel's whole parameter list (`k(ARGS(T))`) is
    replaced in place."""
    for name, body in _OBJ_MACRO.findall(src):  # `#define ARGS ...` used as `k(ARGS)`, `k(int n, ARGS)`
        flat = body.replace("\\\n", " ")
        src = re.sub(rf"([(,])\s*{name}\s*(?=[,)])", lambda m, flat=flat: m[1] + flat, src)
    macros = [(name, [p.strip() for p in pars.split(",")], body) for name, pars, body in _MACRO.findall(src)]
    for name, names, body in macros:

        def inline(m: re.Match[str], body: str = body, names: list[str] = names) -> str:
            return f"({_instantiate(body, names, m[1]) or m[0]})"

        src = re.sub(rf"\(\s*{name}\(([^()]*)\)\s*\)", inline, src)
        # a parameter-list macro next to other parameters (`k(int n, ARGS(0), ARGS(1))`)
        src = re.sub(
            rf"(?<=[(,])(\s*){name}\(([^()]*)\)(?=\s*[,)])",
            lambda m, body=body, names=names: m[1] + (_instantiate(body, names, m[2]) or m[0]),
            src,
        )
    out = [src, expand_export_macros(src)]  # nested macros and several invocations a line (`K(1) K(2)`)
    for name, names, body in macros:
        uses = re.findall(rf"^{name}\(([^)]*)\)\s*$", src, re.MULTILINE)
        out += filter(None, (_instantiate(body, names, a) for a in uses))
    return "\n".join(out)


def _only_amd(mod: types.ModuleType) -> set[str]:
    """The functions of a library on AMD GPUs only: `fvm_conv.AMD` by name, `sparse_conv.AMD` by number of filters."""
    own = getattr(mod, "AMD", {})
    return {k if isinstance(k, str) else v for k, v in own.items()}


@pytest.mark.parametrize(
    "lib",
    [  # a library only built on Windows so far has no `manifest.toml`
        p
        for p in BUILT
        if (p / "manifest.toml").is_file() and 'kind = "cubin"' in (p / "manifest.toml").read_text("utf-8")
    ],
)
def test_signatures_match_sources(lib):
    """`SIGNATURES` (what the launcher packs) matches every `extern "C" __global__` kernel it names."""
    mod = importlib.import_module(f"fastforks.kernels.{lib.name}")
    structs = getattr(mod, "STRUCTS", {})
    found = {
        m[1]: "".join(_code(a, structs) for a in m[2].split(",") if a.strip())
        for name in tomllib.loads((lib / "build.toml").read_text(encoding="utf-8"))["sources"]  # with shared headers
        for m in _KERNEL.finditer(
            _expand(re.sub(r"//[^\n]*", "", (lib / name).read_text(encoding="utf-8")))
        )  # comments may hold "(" / ","
    }
    nvidia = {k: v for k, v in mod.SIGNATURES.items() if k not in _only_amd(mod)}
    bad = {k: (v, found.get(k)) for k, v in nvidia.items() if found.get(k) != v}
    assert not bad, f"{lib.name}: SIGNATURES vs .cu (declared, source): {bad}"


@pytest.mark.parametrize("lib", ALL_LIBS, ids=lambda p: p.name)
def test_kernel_licences(lib):
    """Kernel libraries ship with the core: permissive, with provenance; manifests carry the same licence."""
    meta = tomllib.loads((lib / "meta.toml").read_text(encoding="utf-8"))
    assert set(meta) == {"licence", "derived_from"}
    assert licence_class(meta["licence"], f"kernels/{lib.name}") == "permissive"
    if (lib / "manifest.toml").is_file():
        assert read_manifest(lib / "manifest.toml").licence == meta["licence"], "stale manifest: run build_kernels"


# manifest.toml, manifest.windows.toml for a library with a Windows build (a DLL, or a cubin with large parameters) and
# manifest.aarch64.toml for the Jetson build (sm_87 and its compute_87 PTX)
_MANIFEST_NAMES = ("manifest.toml", "manifest.windows.toml", "manifest.aarch64.toml")
MANIFESTS = sorted(p for lib in BUILT for name in _MANIFEST_NAMES if (p := lib / name).is_file())


def _manifest_id(path: Path) -> str:
    return path.parent.name + path.name.removeprefix("manifest").removesuffix(".toml").replace(".", "-")


@pytest.mark.builds
@pytest.mark.parametrize("path", MANIFESTS, ids=_manifest_id)
def test_manifest_is_current(path):
    """The committed manifest belongs to the committed sources (rebuild with tools/build_kernels.py otherwise)."""
    lib = path.parent
    m = read_manifest(path)
    cfg = tomllib.loads((lib / "build.toml").read_text(encoding="utf-8"))
    # LF line ends, as tools/build_kernels.py hashes them: a Windows checkout (core.autocrlf) matches the Linux build
    h = hashlib.sha256((lib / "build.toml").read_bytes().replace(b"\r\n", b"\n"))
    for s in cfg["sources"]:
        h.update((lib / s).read_bytes().replace(b"\r\n", b"\n"))
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    jetson = path.name == "manifest.aarch64.toml"  # may be older: tools/platform_check.py says what that needs
    assert jetson or raw["sources_sha256"] == h.hexdigest(), "sources changed: run tools/build_kernels.py " + lib.name
    assert m.name == lib.name
    assert m.licence == tomllib.loads((lib / "meta.toml").read_text(encoding="utf-8"))["licence"]
    assert (m.system == "windows") == (path.name == "manifest.windows.toml")
    assert sorted(m.files) == (["compute_87", "sm_87"] if jetson else sorted(cfg["targets"]))
    assert all(f.name.startswith(f"{lib.name}-{m.build_id}-") for f in m.files.values())


@pytest.mark.parametrize("lib", [p for p in BUILT if (p / "manifest.compat.toml").is_file()], ids=lambda p: p.name)
def test_compat_build_matches(lib):
    """`manifest.compat.toml` is the same sources and targets built with an older toolkit (rebuild or delete it)."""
    m = read_manifest(lib / "manifest.toml")
    c = m.compat
    assert c is not None
    assert c.compat is None
    raw = tomllib.loads((lib / "manifest.toml").read_text(encoding="utf-8"))
    raw_c = tomllib.loads((lib / "manifest.compat.toml").read_text(encoding="utf-8"))
    assert raw_c["sources_sha256"] == raw["sources_sha256"], "sources changed: rebuild the compat build too"
    assert (c.name, c.kind, c.licence, sorted(c.files)) == (m.name, m.kind, m.licence, sorted(m.files))
    assert c.toolkit < m.toolkit
    assert c.build_id != m.build_id
    assert sorted(c.symbols) == sorted(m.symbols)
    assert all(f.name.startswith(f"{lib.name}-{c.build_id}-") for f in c.files.values())


def test_families_on_cuda_12_drivers():
    """A card that adds a library without a 12.x build takes its family off every driver before 580: build it too."""
    manifests = [read_manifest(p) for p in LIBS.glob("*/manifest.toml")]
    newer = {m.name for m in manifests if (m.compat or m).toolkit >= (13, 0)}
    libs: dict[tuple[str, str], set[str]] = {}
    for task in registry.TASKS:
        for card, variant in registry.cards(task).values():
            used = registry.variant_card(card, variant).cuda_kernel_libs((8, 9))
            libs.setdefault((task, card.family), set()).update(used)
    assert sum(bool(used) and not used & newer for used in libs.values()) >= 139


def test_for_driver_picks_the_compat_build():
    """The compat build loads only on a driver older than the main build's toolkit, from its own major version on."""
    m = read_manifest(LIBS / "fvm_conv" / "manifest.toml")
    assert (m.toolkit, m.compat.toolkit) == ((13, 0), (12, 8))
    assert kernels.for_driver(m, (13, 0)) is m
    assert kernels.for_driver(m, (13, 1)) is m
    assert kernels.for_driver(m, (12, 8)) is m.compat
    assert kernels.for_driver(m, (12, 2)) is m.compat
    assert kernels.for_driver(m, (11, 8)) is m.compat  # too old for both: the error names the lower need
    newer = dataclasses.replace(m, toolkit=(13, 1))
    assert kernels.for_driver(newer, (13, 0)) is m.compat  # built for this driver or older, before a newer toolkit
    plain = read_manifest(LIBS / "raft" / "manifest.toml")
    assert plain.compat is None
    assert kernels.for_driver(plain, (11, 0)) is plain


def _patch_gpu(monkeypatch, driver, arch=(8, 9), system="linux", machine="x86_64"):
    """One GPU of compute capability `arch` behind a driver that supports CUDA `driver`; touches no real GPU."""
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(kernels.sys, "platform", system)
    monkeypatch.setattr(kernels.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: arch)
    monkeypatch.setattr(kernels, "driver_version", lambda: driver)


@pytest.mark.parametrize(
    ("toolkit", "driver", "arch", "refused"),
    [
        ((12, 8), (12, 2), (8, 9), None),
        ((12, 8), (12, 8), (8, 9), None),
        ((12, 8), (13, 0), (12, 0), None),
        ((12, 8), (11, 8), (8, 9), "kernels need >= 12.0; update the NVIDIA driver to >= 525"),
        ((13, 0), (12, 2), (8, 9), "kernels need >= 13.0; update the NVIDIA driver to >= 580"),
        ((13, 0), (12, 8), (12, 0), "kernels need >= 13.0; update the NVIDIA driver to >= 580"),
        ((13, 0), (13, 0), (12, 0), None),
        ((13, 1), (12, 8), (8, 9), "kernels need >= 13.0; update the NVIDIA driver to >= 580"),
        ((13, 1), (13, 0), (12, 0), None),
        ((13, 1), (13, 1), (12, 0), None),
        # a GPU without SASS runs the PTX, which needs a driver of the toolkit's own version
        ((12, 8), (12, 2), (11, 0), "kernels need >= 12.8; update the NVIDIA driver to >= 570"),
        ((13, 1), (13, 0), (13, 0), "kernels need >= 13.1; update the NVIDIA driver to >= 590"),
        ((13, 1), (13, 1), (13, 0), None),
    ],
)
def test_sass_runs_on_every_driver_of_its_cuda_major_version(monkeypatch, toolkit, driver, arch, refused):
    """NVIDIA's minor version compatibility: 12.x builds from driver 12.0, 13.x builds from 13.0, PTX excluded."""
    _patch_gpu(monkeypatch, driver, arch)
    m = dataclasses.replace(read_manifest(LIBS / "raft" / "manifest.toml"), toolkit=toolkit)
    device = torch.device("cuda", 0)
    if refused is None:
        assert kernels.device_target(m, device) == select_target(m.files, arch)
    else:
        with pytest.raises(KernelUnavailableError, match=re.escape(refused)):
            kernels.device_target(m, device)


def test_jetson_builds_need_their_toolkits_driver(monkeypatch):
    _patch_gpu(monkeypatch, (12, 2), (8, 7), machine="aarch64")
    m = read_manifest(LIBS / "raft" / "manifest.toml")
    m = dataclasses.replace(m, toolkit=(12, 6), system="linux-aarch64", files={"sm_87": m.files["sm_89"]}, compat=None)
    with pytest.raises(KernelUnavailableError, match=r"driver supports CUDA 12\.2, kernels need >= 12\.6"):
        kernels.device_target(m, torch.device("cuda", 0))


@pytest.mark.parametrize("failing", [1, 2])
def test_gpu_code_a_driver_rejects_makes_a_shared_library_unavailable(monkeypatch, failing):
    """An older driver sees a shared library's GPU code before the library is used, not in the first launch."""
    _patch_gpu(monkeypatch, (12, 2))
    monkeypatch.setattr(torch.cuda, "device", contextlib.nullcontext)
    monkeypatch.setattr(torch, "zeros", lambda *_a, **_k: None)
    codes = [kernels._FATBIN + len(b).to_bytes(8, "little") + b for b in (b"first", b"second one")]
    seen = []

    def load(_module, image):
        seen.append(image)
        return 200 if len(seen) == failing else 0

    lib = types.SimpleNamespace(cuModuleLoadData=load, cuModuleUnload=lambda _m: 0)
    monkeypatch.setattr(kernels, "_libcuda", lambda: lib)
    monkeypatch.setattr(kernels, "_error_name", lambda _res: "CUDA_ERROR_INVALID_IMAGE")
    m = read_manifest(LIBS / "fvm_conv" / "manifest.toml").compat
    image = b"\x7fELF" + b"host".join(codes) + b"tail"
    reason = r"CUDA_ERROR_INVALID_IMAGE .* driver CUDA 12\.2, .*; update the NVIDIA driver to >= 570"
    with pytest.raises(KernelUnavailableError, match=reason):
        kernels._check_gpu_code(image, m, torch.device("cuda", 0))
    assert seen == codes[:failing]


@pytest.mark.skipif(sys.platform == "win32", reason="its DLLs need driver 580 or newer")
@pytest.mark.gpu
@pytest.mark.parametrize(
    "lib", [p for p in BUILT if read_manifest(p / "manifest.toml").kind == "shared"], ids=lambda p: p.name
)
def test_shared_library_loads_on_an_older_minor_driver(monkeypatch, lib):
    """The GPU code check finds the code nvcc embedded in a real library, and the driver takes it."""
    loaded = []
    check = kernels._check_load
    monkeypatch.setattr(kernels, "_check_load", lambda res, what, *a: (loaded.append(what), check(res, what, *a)))
    if kernels.platform_manifest(lib / "manifest.toml") != lib / "manifest.toml":
        pytest.skip("only the x86-64 Linux builds run on an older minor version")
    m = read_manifest(lib / "manifest.toml")
    newer = dataclasses.replace(m, toolkit=(m.toolkit[0], 99), compat=None)
    monkeypatch.setattr(kernels, "_load_manifest", lambda _path: newer)
    monkeypatch.setattr(kernels, "driver_version", lambda: (m.toolkit[0], 0))
    assert kernels.shared_library(lib / "manifest.toml", torch.device("cuda"))[1].startswith(f"{m.tag}:sm_")
    assert [w for w in loaded if w.startswith("cuModuleLoadData")]


@pytest.mark.gpu
@pytest.mark.parametrize("name", [p.name for p in BUILT if (p / "manifest.compat.toml").is_file()])
def test_compat_build_loads(monkeypatch, name):
    """On a driver for the compat toolkit only, a library with a compat build loads that build."""
    mod = importlib.import_module(f"fastforks.kernels.{name}")  # needs the GPU library
    path = LIBS / name / "manifest.toml"
    if kernels.platform_manifest(path) != path:
        pytest.skip("the Windows build of this library has no compat build")
    m = read_manifest(path)
    assert m.compat is not None
    monkeypatch.setattr(kernels, "driver_version", lambda: m.compat.toolkit)
    device = torch.device("cuda")
    if name == "fvm_conv":
        tag = mod.FvmLibrary(path, device, mod.SIGNATURES).tag
    elif m.kind == "cubin":
        tag = kernels.CubinModule(m, device, mod.SIGNATURES).tag  # not `load`: that one caches per device
    else:
        tag = kernels.shared_library(path, device)[1]
    assert tag.startswith(f"{m.compat.tag}:")


@pytest.mark.parametrize("changed", ["build.toml", "second.cu"])
def test_refresh_symbols_checks_all_sources_before_writing(tmp_path, monkeypatch, changed):
    """A later stale build must leave even the first library's existing hashes untouched."""
    monkeypatch.setattr(build_kernels, "LIBS", tmp_path)
    config = b'sources = ["first.cu", "second.cu"]\n'
    first = b'extern "C" __global__ void launch() {}\n'
    second = b'extern "C" __global__ void other() {}\n'
    digest = hashlib.sha256(config + first + second).hexdigest()
    original = f'sources_sha256 = "{digest}"\n\n[toolchain]\n\n[symbols]\nold = "old"\n'
    for name in ("ok", "stale"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / build_kernels.manifest_name()).write_text(original, encoding="utf-8")
        for filename, data in (("build.toml", config), ("first.cu", first), ("second.cu", second)):
            (folder / filename).write_bytes(data.replace(b"\n", b"\r\n"))
    with (tmp_path / "stale" / changed).open("ab") as f:
        f.write(b"\n")
    with pytest.raises(SystemExit, match="stale: sources differ"):
        build_kernels.refresh_symbols("ok", "stale")
    for name in ("ok", "stale"):
        path = tmp_path / name / build_kernels.manifest_name()
        assert path.read_text(encoding="utf-8") == original
    build_kernels.refresh_symbols("ok")
    updated = tomllib.loads((tmp_path / "ok" / build_kernels.manifest_name()).read_text(encoding="utf-8"))
    assert set(updated["symbols"]) == {"launch", "other"}
    assert updated["sources_sha256"] == digest


@pytest.mark.builds
@pytest.mark.parametrize("path", MANIFESTS, ids=_manifest_id)
def test_manifest_symbols_are_current(path):
    """`[symbols]` matches the sources (refresh with `tools/build_kernels.py --symbols`)."""
    from fastforks._core.kernel_symbols import library_symbols  # noqa: PLC0415

    lib = path.parent
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    if path.name == "manifest.aarch64.toml" and raw["sources_sha256"] != platform_check.sources(lib):
        pytest.skip("an older Jetson build: its sources are not here")
    got = library_symbols(
        lib, build_kernels.lf_bytes(lib / "build.toml").decode(), raw["toolchain"], sources_sha256=raw["sources_sha256"]
    )
    assert raw["symbols"] == got, "stale [symbols]: run tools/build_kernels.py --symbols " + lib.name


@pytest.mark.parametrize("lib", BUILT, ids=lambda p: p.name)
def test_every_export_has_a_manifest_hash(lib):
    """Every `extern "C"` function (macro-generated ones too) and every declared signature has a `[symbols]` hash."""
    from fastforks._core.kernel_symbols import exports  # noqa: PLC0415

    cfg = tomllib.loads((lib / "build.toml").read_text(encoding="utf-8"))
    manifest = lib / "manifest.toml" if (lib / "manifest.toml").is_file() else lib / "manifest.windows.toml"
    raw = tomllib.loads(manifest.read_text(encoding="utf-8"))
    exported = exports([(lib / s).read_text(encoding="utf-8") for s in cfg["sources"]])
    assert not set(exported) - set(raw["symbols"]), f"exports without a hash in {lib.name}/{manifest.name}"
    assert not set(raw["symbols"]) - set(exported), "hash for a function the sources no longer export"
    mod = importlib.import_module(f"fastforks.kernels.{lib.name}")
    assert not set(getattr(mod, "SIGNATURES", {})) - set(raw["symbols"]) - _only_amd(mod), "declared kernel, no hash"
    if own := _only_amd(mod):
        hip = tomllib.loads((lib / "manifest.hip.toml").read_text(encoding="utf-8"))
        if hip["kind"] == "cubin":  # a shared library's functions of its own have no hash
            assert not own - set(hip["symbols"]), "declared kernel, no hash for AMD GPUs"


_SRC_MACRO = """
#define K_(V) extern "C" __global__ void __launch_bounds__(64) kern_v##V(int* o) { o[0] = V; }
K_(1)
K_(2)
#undef K_
"""


def test_macro_generated_exports_are_hashed():
    from fastforks._core.kernel_symbols import exports, symbol_hashes  # noqa: PLC0415

    assert exports([_SRC_MACRO]) == ["kern_v1", "kern_v2"]
    h = symbol_hashes([_SRC_MACRO], ["kern_v1", "kern_v2"], "env")
    assert h["kern_v1"] != h["kern_v2"]


_SRC_NESTED = """
#define K_(D, T, V) extern "C" __global__ void __launch_bounds__(64) k##D##_##T(int* o) { o[0] = V; }
#define ALL_(D) K_(D, a, 1) K_(D, b, 2)
ALL_(8) ALL_(9)
K_(7, c, 3)
"""


def test_nested_and_same_line_macro_exports():
    """Several invocations a line and macros invoking export macros (a macro of macros) give every export."""
    from fastforks._core.kernel_symbols import exports, symbol_hashes  # noqa: PLC0415

    names = ["k7_c", "k8_a", "k8_b", "k9_a", "k9_b"]
    assert exports([_SRC_NESTED]) == names
    assert len(set(symbol_hashes([_SRC_NESTED], names, "env").values())) == len(names)


_SRC = """
#include <cuda.h>
#define K 3  // comment { with brace
struct P { int a; };
__device__ int helper(int x) { return x * K; }
__device__ int other(int x) { return x + 1; }
__global__ void ka(int* o) { o[0] = helper(1); const char* s = "}{"; }
__global__ void kb(int* o) { o[0] = other(1); }
extern "C" void run_a(int* o) { ka<<<1, 1>>>(o); }
extern "C" void run_b(int* o) { kb<<<1, 1>>>(o); }
"""
_SRC_LB = """
__device__ int helper(int x) { return x + 1; }
extern "C" __global__ void __launch_bounds__(256) ka(int* o) { o[0] = helper(1); }
extern "C" __global__ void __launch_bounds__(128) kb(int* o) { o[0] = 2; }
"""


def test_symbol_hashes_follow_dependencies():
    from fastforks._core.kernel_symbols import exports, symbol_hashes  # noqa: PLC0415

    assert exports([_SRC]) == ["run_a", "run_b"]
    base = symbol_hashes([_SRC], ["run_a", "run_b"], "env")
    assert base["run_a"] != base["run_b"]
    edited = symbol_hashes([_SRC.replace("x + 1", "x + 2")], ["run_a", "run_b"], "env")
    assert edited["run_a"] == base["run_a"], "an edit to a function run_a does not call changed its hash"
    assert edited["run_b"] != base["run_b"]
    assert symbol_hashes([_SRC.replace("// comment", "// other  words")], ["run_a"], "env") == {"run_a": base["run_a"]}
    assert symbol_hashes([_SRC], ["run_a"], "env2")["run_a"] != base["run_a"], "environment is part of the hash"
    shared = symbol_hashes([_SRC.replace("#define K 3", "#define K 4")], ["run_a", "run_b"], "env")
    assert shared["run_a"] != base["run_a"], "a changed macro invalidates everything"
    with pytest.raises(ValueError, match="no definition"):
        symbol_hashes([_SRC], ["missing"], "env")


def test_symbol_hashes_skip_launch_bounds():
    from fastforks._core.kernel_symbols import exports, symbol_hashes  # noqa: PLC0415

    assert exports([_SRC_LB]) == ["ka", "kb"]
    base = symbol_hashes([_SRC_LB], ["ka", "kb"], "env")
    edited = symbol_hashes([_SRC_LB.replace("x + 1", "x + 2")], ["ka", "kb"], "env")
    assert edited["kb"] == base["kb"], "kernels that share __launch_bounds__ do not depend on each other"
    assert edited["ka"] != base["ka"]


def test_binary_needs_cuda():
    m = read_manifest(BUILT[0] / "manifest.toml")
    with pytest.raises(KernelUnavailableError, match="needs a CUDA device") as e:
        kernels.binary(m, torch.device("cpu"))
    assert e.value.library == m.name


def test_linear_launch():
    assert kernels.linear(1) == ((1, 1, 1), (256, 1, 1))
    assert kernels.linear(257)[0] == (2, 1, 1)
    assert kernels.linear(10**12)[0] == (65535 * 8, 1, 1)


def test_fallback_counters():
    kernels.reset_fallbacks()
    kernels.note_fallback("lib", "conv 3x3")
    kernels.note_fallback("lib", "conv 3x3")
    assert kernels.fallbacks() == {("lib", "conv 3x3"): 2}
    kernels.reset_fallbacks()
    assert kernels.fallbacks() == {}


def test_cuda_device_passthrough():
    assert kernels.cuda_device(torch.device("cpu")) == torch.device("cpu")
    assert kernels.cuda_device(torch.device("cuda:3")) == torch.device("cuda:3")


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"hip": "6.4"}, "this build is for NVIDIA GPUs; torch .* is ROCm/HIP"),
        ({"platform": "darwin", "machine": "arm64"}, r"built for Linux and Windows x86-64, not darwin arm64"),
        ({"machine": "aarch64"}, r"no aarch64 \(Jetson\) build yet"),
        ({"machine": "riscv64"}, r"built for Linux and Windows x86-64, not linux riscv64"),
        ({"platform": "win32", "machine": "ARM64"}, r"built for Linux and Windows x86-64, not win32 ARM64"),
        ({"platform": "win32", "machine": "AMD64", "kind": "shared"}, r"Linux \.so .*only cubin kernel libraries"),
    ],
)
def test_binary_rejects_other_platforms(monkeypatch, patch, match):
    monkeypatch.setattr(torch.version, "hip", patch.get("hip"))
    monkeypatch.setattr(kernels.sys, "platform", patch.get("platform", "linux"))
    monkeypatch.setattr(kernels.platform, "machine", lambda: patch.get("machine", "x86_64"))
    m = read_manifest(BUILT[0] / "manifest.toml")
    m = dataclasses.replace(m, kind=patch.get("kind", m.kind))
    with pytest.raises(KernelUnavailableError, match=match):
        kernels.binary(m, torch.device("cuda", 0))


def test_torch_remedy():
    assert kernels.torch_remedy((13, 2)).endswith("whl/cu130`")
    assert kernels.torch_remedy((12, 0)).endswith("whl/cu126`")
    assert "driver" in kernels.torch_remedy((11, 4))


@pytest.mark.parametrize(("os_name", "machine"), [("linux", "x86_64"), ("win32", "AMD64")])
def test_cubin_libraries_pass_the_platform_gate(monkeypatch, os_name, machine):
    """A cubin is loaded by the driver API on Linux and Windows alike: the gate lets both through to the CUDA checks."""
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(kernels.sys, "platform", os_name)
    monkeypatch.setattr(kernels.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    m = dataclasses.replace(read_manifest(BUILT[0] / "manifest.toml"), kind="cubin")
    assert kernels.platform_reason(m) is None
    with pytest.raises(KernelUnavailableError, match="has no usable CUDA"):
        kernels.binary(m, torch.device("cuda", 0))


@pytest.mark.parametrize(
    ("os_name", "system", "ok"),
    [
        ("linux", "linux", True),
        ("linux", "windows", False),
        ("linux", "linux-aarch64", False),
        ("win32", "linux", False),
        ("win32", "windows", True),
    ],
)
def test_shared_libraries_load_only_on_their_os(monkeypatch, os_name, system, ok):
    """A `shared` library is a host binary: the .so build runs on Linux, the DLL build (os = "windows") on Windows."""
    monkeypatch.setattr(kernels.sys, "platform", os_name)
    monkeypatch.setattr(kernels.platform, "machine", lambda: "AMD64" if os_name == "win32" else "x86_64")
    m = dataclasses.replace(read_manifest(BUILT[0] / "manifest.toml"), kind="shared", system=system)
    assert (kernels.platform_reason(m) is None) == ok


@pytest.mark.parametrize("kind", ["cubin", "shared"])
def test_aarch64_loads_only_its_own_builds(monkeypatch, tmp_path, kind):
    """A Jetson takes `manifest.aarch64.toml` and refuses the x86-64 builds, cubins included (their toolkit is newer
    than JetPack's driver)."""
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(kernels.sys, "platform", "linux")
    monkeypatch.setattr(kernels.platform, "machine", lambda: "aarch64")
    x86 = tmp_path / "manifest.toml"
    assert kernels.platform_manifest(x86) == x86
    own = tmp_path / "manifest.aarch64.toml"
    own.touch()
    assert kernels.platform_manifest(x86) == own
    m = dataclasses.replace(read_manifest(BUILT[0] / "manifest.toml"), kind=kind)
    assert kernels.platform_reason(m) is not None
    assert kernels.platform_reason(dataclasses.replace(m, system="linux-aarch64")) is None


def _windows_manifest(tmp_path, kind="shared", name="manifest.windows.toml"):
    text = (BUILT[0] / "manifest.toml").read_text(encoding="utf-8")
    text = re.sub(r'(?m)^kind = ".*"$', f'kind = "{kind}"\nos = "windows"', text, count=1)
    (tmp_path / name).write_text(text, encoding="utf-8")
    return tmp_path / name


def test_host_without_a_build_reports_kernel_unavailable(monkeypatch, tmp_path):
    """Missing host builds should let auto choose, while explicit kernels still fail."""
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(kernels, "_host", lambda: "linux")
    _windows_manifest(tmp_path)
    path = tmp_path / "manifest.toml"
    device = torch.device("cuda:0")
    with pytest.raises(KernelUnavailableError, match="no kernel build") as error:
        kernels.cubin_library(path, {})(device)
    assert error.value.library == tmp_path.name
    with pytest.raises(KernelUnavailableError, match="no kernel build"):
        kernels.shared_library(path, device)


def test_windows_manifest_is_read_and_preferred_on_windows(monkeypatch, tmp_path):
    """`manifest.windows.toml` (os = "windows", a DLL build) is what Windows loads next to `manifest.toml`; Linux keeps
    `manifest.toml`, and a library without a Windows build keeps its Linux manifest (rejected by the platform gate)."""
    monkeypatch.setattr(torch.version, "hip", None)
    path = _windows_manifest(tmp_path)
    assert read_manifest(path).system == "windows"
    linux = tmp_path / "manifest.toml"
    monkeypatch.setattr(kernels.sys, "platform", "linux")
    assert kernels.platform_manifest(linux) == linux
    monkeypatch.setattr(kernels.sys, "platform", "win32")
    monkeypatch.setattr(kernels.platform, "machine", lambda: "AMD64")  # _host() checks both
    assert kernels.platform_manifest(linux) == path
    path.unlink()
    assert kernels.platform_manifest(linux) == linux


@pytest.mark.parametrize(("os_name", "system", "ok"), [("linux", "windows", False), ("win32", "windows", True)])
def test_windows_cubin_build_runs_on_windows_only(monkeypatch, tmp_path, os_name, system, ok):
    """A cubin with a kernel parameter over 4 KB carries host-OS parameter metadata: its Windows build
    (`manifest.windows.toml`, kind cubin) is read, preferred on Windows and refused on Linux."""
    m = read_manifest(_windows_manifest(tmp_path, kind="cubin"))
    assert (m.kind, m.system) == ("cubin", system)
    monkeypatch.setattr(kernels.sys, "platform", os_name)
    monkeypatch.setattr(kernels.platform, "machine", lambda: "AMD64" if os_name == "win32" else "x86_64")
    assert (kernels.platform_reason(m) is None) == ok


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL loader")
def test_dll_image_loads_from_a_private_copy():
    """Windows has no memfd: the verified bytes are written to a fresh per-process directory and loaded from there,
    with the DLL search limited to System32 (no DLL planting from the current or PATH directories)."""
    src = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "version.dll"
    lib = kernels._load_dll_image(src.read_bytes(), "ff_test_version.dll")
    assert lib.GetFileVersionInfoSizeW
    copy = kernels._dll_dir() / "ff_test_version.dll"
    assert copy.read_bytes() == src.read_bytes()
    # a second load (e.g. a second model using the library) never overwrites a loaded copy: it gets its own file
    again = kernels._load_dll_image(src.read_bytes(), "ff_test_version.dll")
    assert again.GetFileVersionInfoSizeW
    assert copy.read_bytes() == (kernels._dll_dir() / "ff_test_version.1.dll").read_bytes()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL loader")
def test_dll_image_loads_under_a_suffixless_cache_blob_name():
    """A downloaded library is a content-addressed cache blob named by its SHA-256, with no suffix; LoadLibrary
    appends ".dll" to a path without one, so the private copy must carry the suffix itself."""
    src = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "version.dll"
    lib = kernels._load_dll_image(src.read_bytes(), "ab" * 32)
    assert lib.GetFileVersionInfoSizeW
    assert (kernels._dll_dir() / f"{'ab' * 32}.dll").is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL loader")
def test_dll_dirs_older_than_an_hour_are_swept_and_a_swept_live_dir_comes_back(tmp_path, monkeypatch):
    """Every process that loads a kernel library leaves a directory of copies; a new process removes the hour-old
    ones no process holds, and a live process whose unloaded copies were swept with their directory makes it again."""
    monkeypatch.setattr(kernels.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(kernels, "_DLL_DIR", [])
    old, new = tmp_path / "fastforks-dll-old", tmp_path / "fastforks-dll-new"
    for d in (old, new):
        d.mkdir()
        (d / "x.dll").write_bytes(b"x")
    os.utime(old, (time.time() - 2 * kernels._STALE_DLL_DIR_S,) * 2)
    mine = kernels._dll_dir()
    assert not old.exists()
    assert new.exists()
    mine.rmdir()  # what a sweep in another process does to a directory without a loaded copy
    src = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "version.dll"
    assert kernels._load_dll_image(src.read_bytes(), "ff_test_version.dll").GetFileVersionInfoSizeW
    assert (mine / "ff_test_version.dll").is_file()


def test_dll_copy_lost_before_load_is_retried(tmp_path, monkeypatch):
    directory = tmp_path / "dlls"
    directory.mkdir()
    monkeypatch.setattr(kernels, "_dll_dir", lambda: directory)
    image = b"verified image"
    loaded = object()
    paths = []

    def load(path, *, winmode):
        assert winmode == kernels._LOAD_LIBRARY_SEARCH_SYSTEM32
        copy = Path(path)
        assert copy.read_bytes() == image
        paths.append(copy)
        if len(paths) == 1:
            copy.unlink()
            directory.rmdir()
            msg = "copy disappeared before loading"
            raise OSError(msg)
        return loaded

    monkeypatch.setattr(kernels.ctypes, "CDLL", load)
    assert kernels._load_dll_image(image, "kernel.dll") is loaded
    assert paths == [directory / "kernel.dll"] * 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows cmd environment")
def test_msvc_env_preserves_unicode_paths(tmp_path, monkeypatch):
    vswhere = tmp_path / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    vswhere.parent.mkdir(parents=True)
    vswhere.touch()
    install = tmp_path / "Visual Studio 測定!"
    bat = install / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    bat.parent.mkdir(parents=True)
    bat.write_text('@echo off\nset "INCLUDE=%FF_TEST_UNICODE_PATH%"\n', encoding="ascii")
    monkeypatch.setenv("PROGRAMFILES(X86)", str(tmp_path))
    monkeypatch.setenv("FF_TEST_UNICODE_PATH", str(install))
    run = build_kernels.subprocess.run

    def fake_vswhere(args, **kwargs):
        if isinstance(args, list) and args[0] == vswhere:
            assert "-utf8" in args
            return build_kernels.subprocess.CompletedProcess(args, 0, stdout=str(install).encode("utf-8"))
        return run(args, **kwargs)

    monkeypatch.setattr(build_kernels.subprocess, "run", fake_vswhere)
    assert build_kernels.msvc_env()["INCLUDE"] == str(install)


@pytest.mark.parametrize(
    ("system", "machine", "manifest_name", "remedy"),
    [
        ("linux", "x86_64", "manifest.toml", "update the NVIDIA driver to >= 580"),
        ("win32", "AMD64", "manifest.windows.toml", "update the NVIDIA driver to a version that supports CUDA 13.0"),
    ],
)
def test_binary_names_the_driver_remedy(monkeypatch, system, machine, manifest_name, remedy):
    _patch_gpu(monkeypatch, (12, 4), system=system, machine=machine)
    manifest = read_manifest(LIBS / "fvm_conv" / manifest_name)
    message = f"driver supports CUDA 12.4, kernels need >= 13.0; {remedy}"
    with pytest.raises(KernelUnavailableError, match=re.escape(message)):
        kernels.binary(manifest, torch.device("cuda", 0))


def _cubin_module(monkeypatch, signature, launch=None, index=0):
    """A loaded `CubinModule` with the kernel `example`, launched by `launch` instead of the driver."""
    monkeypatch.setattr(torch.version, "hip", None)  # a test for AMD sets it after this
    module = object.__new__(kernels.CubinModule)
    module.device = torch.device("cuda", index)
    module.tag = "test"
    module.signatures, module._funcs, module._smem = {"example": signature}, {"example": None}, {}
    module._local = threading.local()
    module._get_device, module._get_stream = (lambda: 0), (lambda _: 0)
    monkeypatch.setattr(kernels, "_libcuda", type("Lib", (), {"cuLaunchKernel": staticmethod(launch)}))
    return module


def test_cubin_launch_checks_the_current_device(monkeypatch):
    module = _cubin_module(monkeypatch, "p", index=1)
    with pytest.raises(RuntimeError, match=r"cannot launch example on cuda:0; the module is bound to cuda:1"):
        module.launch("example", (1, 1, 1), (1, 1, 1))


@pytest.mark.parametrize("signature", ["p", "ppiiiiii", "ipfl", "ilpf" + "f" * 7, "ppppppppp" + "iii" + "f" * 1890])
def test_launch_passes_one_parameter_buffer(monkeypatch, signature):
    """Laid out as in C: by-value structs (spelled as their field codes, e.g. mvsanywhere's `MlpWeights`) stay
    contiguous; per-parameter pointers split them (2026-12-03)."""
    got = []

    def launch(*args):
        extra = args[-1]
        got.append(ctypes.string_at(extra[1], ctypes.c_size_t.from_address(extra[3]).value))

    module = _cubin_module(monkeypatch, signature, launch)
    monkeypatch.setattr(module, "records", lambda _: True)  # asks the device: none on a CPU host
    x = torch.zeros(3)
    pointers = itertools.cycle((x, None, 4099))
    args = [
        next(pointers) if c == "p" else k * 4099 + 17 if c in "il" else k * 0.5 - 3 for k, c in enumerate(signature)
    ]
    module.launch("example", (1, 1, 1), (1, 1, 1), *args)
    want = [x.data_ptr() if a is x else a or 0 for a in args]
    assert got == [struct.pack("@" + "".join({"p": "P", "l": "q"}.get(c, c) for c in signature), *want)]
    with pytest.raises(TypeError, match="arguments for"):
        module.launch("example", (1, 1, 1), (1, 1, 1), *args, 0)


def _h(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=torch.float16)


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda fb: fb.dwgate(_h(1, 4, 4, 8), torch.ones(9, 8), torch.ones(8).half()), "dwgate"),
        (
            lambda fb: fb.win_rpe_attn(
                _h(1, 4, 4, 1, 96), _h(48, 96), None, heads=1, ws=4, n=1, grid=(4, 4), shift=0, scale=1.0
            ),
            r"\[49, 96\] table",
        ),
        (
            lambda fb: fb.win_rpe_attn(
                _h(1, 4, 4, 1, 96), _h(49, 96), None, heads=1, ws=4, n=1, grid=(4, 4), shift=4, scale=1.0
            ),
            "shift 4 outside",
        ),
        (
            lambda fb: fb.win_rpe_attn(
                _h(1, 4, 4, 1, 96),
                _h(49, 96),
                torch.zeros(0, 16, 16),
                heads=1,
                ws=4,
                n=1,
                grid=(4, 4),
                shift=0,
                scale=1.0,
            ),
            "nW >= 1",
        ),
    ],
)
def test_fastbb_rejects_misfit_arguments_before_launch(call, match):
    """Shapes, dtypes and window geometry the fastbb kernels would read out of bounds raise with the reason."""
    from fastforks.kernels import fastbb  # noqa: PLC0415

    with pytest.raises(ValueError, match=match):
        call(fastbb)


def test_symbol_hashes_namespace_needs_no_semicolon():
    from fastforks._core.kernel_symbols import items, symbol_hashes  # noqa: PLC0415

    src = "namespace { int h(int x) { return x; } }\nconstexpr int N = 4;\n"
    src += 'extern "C" int run(int x) { return h(x) + N; }\n'
    assert len(items(src)) == 3, "the statement after a namespace is its own item"
    assert set(symbol_hashes([src], ["run"], "env")) == {"run"}


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="memfd_create is Linux-only")
def test_in_memory_images_do_not_alias():
    """Two images loaded one after the other each get their own handle (a reused /proc/self/fd/N would not)."""
    found = [
        next((p for d in ("/usr/lib/x86_64-linux-gnu", "/lib64", "/usr/lib64") if (p := Path(d, n)).is_file()), None)
        for n in ("libm.so.6", "libz.so.1")
    ]
    if None in found:
        pytest.skip("libm / libz not found")
    first = kernels._load_image(found[0].read_bytes(), "first")
    second = kernels._load_image(found[1].read_bytes(), "second")
    assert first.cos
    assert second.zlibVersion  # the bug returned libm's handle again: AttributeError


@pytest.mark.gpu
def test_edge_component_threshold():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    components = importlib.import_module("fastforks.kernels.edge_components")
    mask = torch.zeros((2, 20, 20), dtype=torch.bool, device="cuda")
    mask[0, 2, 1:12] = True
    mask[0, 3, 12] = True  # Diagonal contact does not join components.
    mask[1, 2, 1:13] = True
    expected = torch.zeros_like(mask)
    expected[1] = mask[1]
    torch.testing.assert_close(components.keep_twelve(mask), expected)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(13, 7), (4, 19), (32, 37), (17, 23)])
def test_pil_cuda_integer_resampling(size):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    resize = importlib.import_module("fastforks.shared.pil_resize")
    image = torch.randint(256, (2, 3, 17, 23), dtype=torch.uint8, device="cuda")
    torch.testing.assert_close(resize.pil_bicubic_cuda(image, size), resize.pil_bicubic(image, size), atol=0, rtol=0)
    want = torch.nn.functional.interpolate(image.cpu(), size, mode="bicubic", antialias=True)
    assert torch.equal(resize.torch_bicubic_cuda(image, size).cpu(), want)


@pytest.mark.gpu
@pytest.mark.parametrize("factor", [4, 8])
def test_convex_flow_upsampling(factor):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    module = importlib.import_module("fastforks.kernels.flow_upsample")
    utils = importlib.import_module("fastforks.flow.models.gmflow.net.utils")
    flow = torch.randn(2, 2, 5, 11, device="cuda")
    mask = torch.randn(2, 9 * factor**2, 5, 11, device="cuda")
    want = utils.upsample_flow_with_mask(flow, mask, upsample_factor=factor)
    torch.testing.assert_close(module.convex(flow, mask, factor), want, atol=4e-6, rtol=2e-6)


@pytest.mark.gpu
@pytest.mark.parametrize("channels", [12, 16, 32])  # 12: the per-channel kernel; 16, 32: deform_sample8
def test_multiscale_deformable_sampling(channels):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    module = importlib.import_module("fastforks.kernels.msda")
    portable = importlib.import_module("fastforks.shared.deformable")
    levels = [(9, 12), (5, 6), (2, 3)]
    shapes = torch.tensor(levels, device="cuda")
    sizes = shapes.prod(1)
    starts = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)[:-1]))
    args = {"dtype": torch.float16, "device": "cuda"}
    value = torch.randn(2, sum(h * w for h, w in levels), 4, channels, **args)
    locations = torch.rand(2, 19, 4, len(levels), 4, 2, **args) * 1.2 - 0.1
    weights = torch.randn(2, 19, 4, len(levels), 4, **args)
    weights = weights.flatten(-2).softmax(-1).reshape_as(weights)
    want = portable.deformable_sample(value, locations.flatten(3, 4), weights.flatten(3), levels, 4)
    got = module.sample(value, shapes, levels, starts, locations, weights, 0)
    torch.testing.assert_close(got, want, atol=0, rtol=0)

    reference = torch.rand(2, 19, len(levels), 2, **args)
    offsets = torch.randn_like(locations) * 2
    locations = reference[:, :, None, :, None] + offsets / shapes.flip(1)[:, None]
    want = module.sample(value, shapes, levels, starts, locations, weights, 0)
    got = module.sample(value, shapes, levels, starts, offsets, weights, 0, reference)
    torch.testing.assert_close(got, want, atol=0, rtol=0)


@pytest.mark.gpu
def test_grounding_dino_fusion():
    """The fusion layer in kernels mode against the network's own in float64."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks.detection.models.grounding_dino import kernels, net  # noqa: PLC0415
    from fastforks.shared.hf_net import Config  # noqa: PLC0415

    kernels.gdino.load(torch.device("cuda"))
    torch.manual_seed(3)
    d = kernels.gdino.WIDTH
    layer: Any = net._Fusion(
        Config(d_model=d, encoder_ffn_dim=8 * d, encoder_attention_heads=8, layer_norm_eps=1e-5)
    ).eval()
    for p in layer.parameters():
        p.data = torch.randn_like(p) * (p.shape[-1] ** -0.5 if p.ndim == 2 else 0.5)
    layer.cuda().requires_grad_(requires_grad=False)
    x, pos, text = (torch.randn(n, d, device="cuda") for n in (700, 700, 13))
    want = [t[0] for t in copy.deepcopy(layer).double()(x.double()[None], text.double()[None])]
    layer.half()
    layer.ff_text = kernels._text_side(layer)
    got, moved, got_text = kernels._fuse(layer, x.half(), pos.half(), text.half())
    for a, b in ((got, want[0]), (moved, want[0] + pos), (got_text, want[1])):
        torch.testing.assert_close(a.double(), b, atol=1e-2, rtol=1e-2)


def _cubin(sizes: dict[str, int]) -> bytes:
    """An ELF with one empty-named and one `.nv.constant0.<kernel>` section per kernel (headers only, no code)."""
    names = b"\0" + b"".join(b".nv.constant0." + k.encode() + b"\0" for k in sizes)
    rows = [struct.pack("<IIQQQQII16x", 0, 3, 0, 0, 64, len(names), 0, 0)]
    at = 1
    for kernel, size in sizes.items():
        rows.append(struct.pack("<IIQQQQII16x", at, 1, 0, 0, 0, size, 0, 0))
        at += len(b".nv.constant0.") + len(kernel) + 1
    header = b"\x7fELF".ljust(40, b"\0") + struct.pack("<Q", 64 + len(names))
    return header.ljust(58, b"\0") + struct.pack("<HHH", 64, len(rows), 0) + names + b"".join(rows)


def test_kernels_with_large_parameters_are_found():
    """The Windows driver rejects a Linux cubin with parameters over 4 KB: the Linux build names such a library."""
    small, large = _cubin({"a": 1232, "b": 4096}), _cubin({"tao_post": 11116, "c": 900})
    assert build_kernels.large_parameters(small) == {}
    assert build_kernels.large_parameters(b"fatbin header" + small + b"\0" * 7 + large) == {"tao_post": 11116}
    assert build_kernels.large_parameters(b"PTX only") == {}
