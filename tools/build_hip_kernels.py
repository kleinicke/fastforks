"""Build kernel libraries for AMD GPUs (one HIP code object per architecture) and write their `manifest.hip.toml`.

    python tools/build_hip_kernels.py LIB [LIB ...] [--clang amdclang++] [--targets gfx1100 ...]

Needs ROCm's `amdclang++` with the HIP headers, no GPU. The binaries go to `build/kernels/<lib>/`: point
`FASTFORKS_KERNEL_PATH` at `build/kernels` to use them before they are published.

On Windows it builds the shared libraries as DLLs and writes `manifest.hip.windows.toml`. The code objects of the other
libraries run there as they are. It needs Visual Studio's C++ tools and the wheel `rocm-sdk-core`, whose compiler is the
Linux build's (`.github/workflows/hip-windows.yml`).

A library compiles from the same sources as for CUDA, with the headers of `kernels/hip/` in place of CUDA's and of
ours of the same name (`fused_conv.h`: the convolutions on AMD's matrix instructions). A `<name>.hip.cu`
replaces the source `<name>.cu`. A shared library binds to the HIP runtime that PyTorch has loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from build_kernels import (
    LIBS,
    ROOT,
    URL,
    WINDOWS,
    c_exports,
    check_no_home_path,
    host_compiler,
    lf_bytes,
    msvc_env,
    symbol_lines,
    tomllib,
)

if TYPE_CHECKING:
    from pathlib import Path

HEADERS = LIBS / "hip"
# The RX 7900 cards, then one binary each for the other cards of RDNA 3 / 3.5 and for RDNA 4 (code object version 6)
TARGETS = ("gfx1100", "gfx11-generic", "gfx12-generic")
RECIPE = "7"  # bump when the command line changes: it is part of the build id
# The largest block of a kernel without `__launch_bounds__`: with clang's 1024 it gets 96 registers and keeps the rest
# in scratch memory. A larger launch fails.
THREADS = "--gpu-max-threads-per-block=256"
# A group's waves on one compute unit: they share its cache and get all of its shared memory's bandwidth
COMMON = (THREADS, "-mcumode", "-include", "hip/cuda_runtime.h")  # nvcc includes its own by itself
SHARED = ("-shared", "-fPIC", "-Wl,--strip-all", "-fno-rtlib-add-rpath")
# For Windows clang's defaults are the opposite, also in the GPU's code. So it is byte by byte that of the Linux build
AS_ON_LINUX = ("-fstrict-aliasing", "-fno-wrapv")
# The C runtime is linked in, so a DLL needs nothing but the HIP runtime and Windows. /Brepro: no time stamps
SHARED_WINDOWS = ("-shared", *AS_ON_LINUX, "-fms-runtime-lib=static", "-fuse-ld=lld", "-Wl,/Brepro", "-Wl,/NOIMPLIB")
SCRATCH_BYTES = 512  # private memory per thread that a shared library reserves (hip/scratch.cpp): its kernels' largest
# nvcc flag -> clang's; the others are the same in both
FLAGS = {"--expt-relaxed-constexpr": None, "--use_fast_math": "-ffast-math", "--fmad=false": "-ffp-contract=off"}


_LDMATRIX = re.compile(
    r"asm volatile\(\s*\"ldmatrix\.sync\.aligned\.m8n8\.x[124](\.trans)?\.shared\.b16 [^\"]*\""
    r"\s*:([^:;]*):\s*\"r\"\((.*?)\)\);",
    re.DOTALL,
)
_APPROX = re.compile(
    r"asm\(\"(ex2|rcp|tanh)\.approx(?:\.ftz)?\.f32 %0, %1;(?:\\n)?\"\s*:\s*\"=f\"\((\w+)\)\s*:\s*\"f\"\((.*?)\)\);"
)
_FUNCTIONS = {"ex2": "__builtin_amdgcn_exp2f", "rcp": "__builtin_amdgcn_rcpf", "tanh": "tanhf"}


def translate(text: str) -> str:
    """Kernel code with NVIDIA's assembler statements as calls of `hip/tensor_core.h` and of clang's builtins."""

    def load(m: re.Match[str]) -> str:
        outputs = ", ".join(re.findall(r"\"=r\"\(([^()]+)\)", m[2]))
        return f"load_tiles<{'true' if m[1] else 'false'}>({m[3]}, {outputs});"

    return _APPROX.sub(lambda m: f"{m[2]} = {_FUNCTIONS[m[1]]}({m[3]});", _LDMATRIX.sub(load, text))


def toolchain(clang: str) -> tuple[str, dict[str, str]]:
    """(HIP version `major.minor`, what the manifest records about the compiler)."""
    text = subprocess.run([clang, "--version"], check=True, capture_output=True, text=True).stdout
    probe = "#include <hip/hip_version.h>\nHIP_VERSION_MAJOR.HIP_VERSION_MINOR\n"
    cmd = [clang, "-x", "hip", "--offload-device-only", f"--offload-arch={TARGETS[0]}", "-E", "-P", "-"]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True, input=probe).stdout
    hip = re.sub(r"\s", "", out.strip().splitlines()[-1])
    if not re.fullmatch(r"\d+\.\d+", hip):
        sys.exit(f"cannot read the HIP version: {hip!r}")
    tools = {"clang": text.splitlines()[0].strip()}
    if WINDOWS:  # clang takes the C++ headers and libraries from the environment that `main` sets
        sdk = os.environ["WINDOWSSDKVERSION"].rstrip("\\")
        tools |= {"msvc": host_compiler("", dict(os.environ)), "windows_sdk": sdk, "c_runtime": "static"}
    return hip, tools


def check_imports(path: Path) -> None:
    """Exit if a DLL needs more than the HIP runtime and Windows' own DLLs."""
    out = subprocess.run(["dumpbin", "/dependents", path], check=True, capture_output=True, text=True).stdout
    needs = {d.lower() for d in re.findall(r"^\s+(\S+\.dll)\s*$", out, re.MULTILINE | re.IGNORECASE)}
    print(f"{path.name} imports {', '.join(sorted(needs))}")
    if not any(d.startswith("amdhip64_") for d in needs) or len(needs - {"kernel32.dll"}) != 1:
        sys.exit(f"{path}: imports {sorted(needs)}, expected amdhip64_*.dll and kernel32.dll")


def object_symbols(data: bytes, build_id: str) -> list[str]:
    """The manifest's `[symbols]` table of a code object from a `.hip.cu`, whose kernels can differ from the `.cu`'s."""
    names = sorted({m.decode() for m in re.findall(rb"(?<=\0)(\w+)\.kd(?=\0)", data)})  # kernel descriptors
    if not names:
        sys.exit("no kernels in the code object")
    return ["", "[symbols]", *(f'{k} = "{hashlib.sha256(f"{build_id} {k}".encode()).hexdigest()[:16]}"' for k in names)]


def file_lines(images: dict[str, bytes], file: str) -> list[str]:
    """The manifest's `[files]` table; `file` is the name with `{}` for the target."""
    return [
        f'{t} = {{ name = "{file.format(t)}", sha256 = "{hashlib.sha256(d).hexdigest()}", size = {len(d)} }}'
        for t, d in images.items()
    ]


def link_flags(exports: Path, compiled: list[str], cuda: list[str]) -> list[str]:
    """The flags for a shared library that exports only its C API, through the file `exports` (not part of the output).

    `compiled`: the functions of the compiled sources; `cuda`: those of the CUDA sources, which a `.hip.cu` can lack.
    """
    if WINDOWS:  # a `.def` file may name only what is there
        lines = ["EXPORTS", *sorted({"reserve_scratch", *compiled})]
        exports.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return [*SHARED_WINDOWS, f"-Wl,/DEF:{exports}"]
    names = sorted({"reserve_scratch", *compiled, *cuda})
    exports.write_text(f"{{ global: {'; '.join(names)}; local: *; }};\n", encoding="utf-8")
    return [*SHARED, f"-Wl,--version-script={exports}"]


def compiled_sources(lib: Path, sources: list[str]) -> list[Path]:
    """The `.cu` files among `sources`, each replaced by its `.hip.cu` if there is one."""
    paths = [lib / s for s in sources if s.endswith(".cu")]
    return [h if (h := p.with_suffix(".hip.cu")).is_file() else p for p in paths]


def functions(lib: Path, compiled: list[Path]) -> list[str]:
    """The C API of the sources `compiled`, with that of the `.cu` files they include (a `.hip.cu` its `.cu`)."""
    names = [p.name for p in compiled]
    for path in compiled:
        names += re.findall(r"^#include \"(\w+\.cu)\"", path.read_text(encoding="utf-8"), re.MULTILINE)
    return c_exports(lib, {"sources": names})


def hash_build(compiled: list[Path], recipe: str) -> str:
    """The build id: from the sources, the headers and the toolchain, for Windows also from settings and C API."""
    build = hashlib.sha256(recipe.encode())
    for path in (*compiled, *sorted(HEADERS.glob("*.h")), *HEADERS.glob("*.cpp")):
        build.update(lf_bytes(path))
    if WINDOWS:
        build.update(repr((SHARED_WINDOWS, functions(compiled[0].parent, compiled))).encode())
    return build.hexdigest()[:12]


def build_lib(name: str, clang: str, targets: list[str]) -> None:
    """Compile library `name` for every architecture of `targets` and write its manifest."""
    lib = LIBS / name
    config = lib / "build.toml"
    cfg = tomllib.loads(config.read_text(encoding="utf-8"))
    shared = cfg["kind"] == "shared"
    if WINDOWS and not shared:
        sys.exit(f"{name}: a code object, build it on Linux; Windows runs the same file")
    hip, tools = toolchain(clang)
    sources = [lib / s for s in cfg["sources"]]
    compiled = compiled_sources(lib, cfg["sources"])
    src = hashlib.sha256(lf_bytes(config))
    for path in sources:
        src.update(lf_bytes(path))
    build_id = hash_build(compiled, f"{RECIPE} {hip} {sorted(tools.items())} {src.hexdigest()}")
    out = ROOT / "build" / "kernels" / name
    out.mkdir(parents=True, exist_ok=True)
    flags = [flag for f in cfg["flags"] if (flag := FLAGS.get(f, f))]
    units = [str(p.relative_to(LIBS)) for p in compiled]
    if len(units) != 1 and not shared:
        sys.exit(f"{name}: {len(units)} .cu files; a code object is built from one")
    exports = out / f".{name}-{build_id}.{'def' if WINDOWS else 'exports'}"  # its name gets into the library's symbols
    kind = ["--offload-device-only"]
    if shared:
        units.append("hip/scratch.cpp")
        kind = link_flags(exports, functions(lib, compiled), c_exports(lib, cfg))
    suffix = "dll" if WINDOWS else "so" if shared else "hsaco"
    code = out / f".{name}-{build_id}"  # the kernels directory, translated
    for path in (*LIBS.glob("*.h"), *LIBS.glob("hip/*.cpp"), *LIBS.glob("*/*.h"), *lib.glob("*.cu")):
        copy = code / path.relative_to(LIBS)
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(translate(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")

    def one(target: str) -> bytes:
        path = out / f"{name}-{build_id}-{target}.{suffix}"
        cmd = [clang, "-x", "hip", f"--offload-arch={target}", *COMMON, *kind, *flags, "-I", "hip", "-I", "."]
        cmd += [f"-DSCRATCH_BYTES={SCRATCH_BYTES}"]
        cmd += ["-DFLAT_GRID"] * target.startswith("gfx12")  # `GRID` in hip/fused_conv.h
        # relative paths: no path of this machine gets into the binary
        subprocess.run([*cmd, "-I", name, *units, "-o", str(path)], check=True, cwd=code)
        check_no_home_path(path)
        if WINDOWS:
            check_imports(path)
        return path.read_bytes()

    with ThreadPoolExecutor() as pool:  # each compiler is a process of its own
        images = dict(zip(targets, pool.map(one, targets), strict=True))
    own = not shared and compiled[0].name.endswith(".hip.cu")
    symbols = object_symbols(images[targets[-1]], build_id) if own else symbol_lines(lib, tools, src.hexdigest())
    exports.unlink(missing_ok=True)
    shutil.rmtree(code)
    meta = tomllib.loads((lib / "meta.toml").read_text(encoding="utf-8"))
    lines = [
        "# Generated by tools/build_hip_kernels.py from build.toml, meta.toml and the sources; do not edit.",
        f'name = "{name}"',
        f'build_id = "{build_id}"',
        f'toolkit = "{hip}"',
        f'sources_sha256 = "{src.hexdigest()}"  # build.toml + sources, checked by the tests',
        f'kind = "{cfg["kind"]}"',
        f'os = "{"hip-windows" if WINDOWS else "hip"}"',
        f'url = "{URL}"',
        f"licence = {json.dumps(meta['licence'])}",
        f"derived_from = {json.dumps(meta['derived_from'])}",
        "",
        "[toolchain]",
        *(f"{k} = {json.dumps(v)}" for k, v in tools.items()),
        "",
        "[files]",
        *file_lines(images, f"{name}-{build_id}-{{}}.{suffix}"),
        *symbols,
    ]
    (lib / f"manifest.hip{'.windows' * WINDOWS}.toml").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"{name}@{build_id}: {', '.join(targets)}")


def main() -> None:
    """Build the named libraries."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("libs", nargs="+", help="library names")
    ap.add_argument("--clang", default="amdclang++", help="ROCm's compiler (default: amdclang++)")
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), help="architectures (default: %(default)s)")
    a = ap.parse_args()
    if WINDOWS:
        os.environ |= msvc_env()  # Visual Studio's prompt: its headers, libraries and dumpbin
    for name in a.libs:
        build_lib(name, a.clang, a.targets)


if __name__ == "__main__":
    main()
