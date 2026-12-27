"""Build kernel-library binaries (one per target) and regenerate their `manifest.toml`.

    uv sync --group kernels
    uv run python tools/build_kernels.py [LIB ...] [--jobs N] [--cuda-home DIR] [--ccbin GCC]

Binaries go to `build/kernels/<lib>/` (point `FASTFORKS_KERNEL_PATH` at `build/kernels` to use them before they
are published). The default toolkit is the pip `nvidia-cuda-nvcc` of the `kernels` dependency group (local
development); `--cuda-home` selects another one, `--ccbin` its host compiler. CUDA < 13.1 headers clash with the
`rsqrt` declarations of glibc >= 2.42 unless patched (`shared/patches/cuda13.0-glibc2.42-rsqrt.patch`); the check
below uses the glibc the host compiler builds against. A `shared` library must run on glibc 2.28, so it needs a
`--ccbin` with a sysroot that old: conda-forge's `gxx_linux-64` with `sysroot_linux-64=2.28`.

Use `--symbols` to refresh function hashes after a change to the hash calculation. Each selected manifest must
match the build configuration and CUDA sources. If any differ, the command leaves all selected manifests unchanged.

On Windows x64 it builds the `shared` libraries as DLLs into `manifest.windows.toml`. Cubin libraries are built on
Linux and load on Windows too, except one with a kernel parameter over 4 KB. Its parameter metadata (`.nv.info`)
differs by host OS, and the Windows driver rejects a Linux-built one (`CUDA_ERROR_INVALID_IMAGE`). Such a library gets
a Windows cubin build: name it explicitly on Windows (it is rebuilt by default once it has a `manifest.windows.toml`).
On aarch64 Linux (Jetson) it builds every library for the Orin's sm_87, plus compute_87 PTX that the driver of a newer
aarch64 GPU (Jetson Thor, DGX Spark, GH200) JIT-compiles, into `manifest.aarch64.toml`, with the JetPack toolkit:
`--cuda-home /usr/local/cuda`.

It needs the MSVC build tools (Visual Studio 2022 Build Tools, C++ workload),
found through vswhere; `--ccbin` is unused there. The DLLs link the CUDA runtime and the C runtime statically (/MT),
export only the `extern "C"` API (a .def file) and are linked with /Brepro (no time stamps).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: fastforks-core depends on tomli there
    import tomli as tomllib

if TYPE_CHECKING:
    from collections.abc import Iterable

ROOT = Path(__file__).resolve().parents[1]
LIBS = ROOT / "src" / "fastforks" / "kernels"
sys.path.insert(0, str(ROOT / "src"))
# Provisional host: one HF repo, a folder per library.
URL = "https://huggingface.co/fastforks/kernel-libs/resolve/main/{lib}/{file}"
# Bump when the nvcc command line changes: it is part of the build id, so other flags give other ids.
# 2: shared libraries strip their symbol table (it named nvcc's per-process temp file); 3: static libstdc++;
# 4: compile from STAGE (nvcc names internal-linkage symbols after the absolute source path)
RECIPE = "4"
WINDOWS = sys.platform == "win32"
LARGE_PARAMETERS = 4096  # bytes: above it the Windows driver rejects a cubin built on Linux
JETSON = sys.platform == "linux" and platform.machine() == "aarch64"
MAX_GLIBC = (2, 28)  # what PyTorch's x86-64 wheels need (RHEL 8, Ubuntu 20.04, Debian 11 and newer)
JETSON_TARGETS = ["sm_87", "compute_87"]  # every Jetson Orin; the PTX is JIT-compiled on newer aarch64 GPUs (Thor)
# Fixed, so every checkout compiles the same source path; build_lib refuses it unless it is ours and private.
STAGE = Path(r"C:\fastforks-build" if WINDOWS else "/tmp/fastforks-build")  # noqa: S108 - owner (and mode) checked


def _check_stage() -> None:
    r"""Refuse a STAGE someone else could write to.

    Linux: owned by us with mode 700. Windows: owned by us (a new directory under C:\ is writable by its creator only:
    the root's inherited ACL gives other users read access).
    """
    STAGE.mkdir(mode=0o700, exist_ok=True)
    st = STAGE.lstat()
    if not STAGE.is_dir() or STAGE.is_symlink():
        sys.exit(f"{STAGE} must be a directory")
    if WINDOWS:
        # an elevated process creates objects owned by Administrators, who can write anywhere anyway
        if _windows_owner(STAGE) not in {_windows_user(), "S-1-5-32-544"}:
            sys.exit(f"{STAGE} must be owned by you (it was created by another account: remove it)")
    elif st.st_uid != os.getuid() or st.st_mode & 0o077:
        sys.exit(f"{STAGE} must be a directory owned by you with mode 700")


def _windows_user() -> str:
    """The SID of the current user."""
    out = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], check=True, capture_output=True, text=True).stdout
    return out.strip().rsplit(",", 1)[-1].strip('"')


def _windows_owner(path: Path) -> str:
    """The SID of the owner of `path`."""
    import ctypes  # noqa: PLC0415 - Windows only
    from ctypes import wintypes  # noqa: PLC0415

    advapi = ctypes.WinDLL("advapi32")
    sid, sd = ctypes.c_void_p(), ctypes.c_void_p()
    # SE_FILE_OBJECT = 1, OWNER_SECURITY_INFORMATION = 1
    err = advapi.GetNamedSecurityInfoW(str(path), 1, 1, ctypes.byref(sid), None, None, None, ctypes.byref(sd))
    if err:
        raise OSError(err, f"GetNamedSecurityInfoW({path})")
    text = wintypes.LPWSTR()
    try:
        if not advapi.ConvertSidToStringSidW(sid, ctypes.byref(text)):
            raise ctypes.WinError()
        return str(text.value)
    finally:
        ctypes.WinDLL("kernel32").LocalFree(text)
        ctypes.WinDLL("kernel32").LocalFree(sd)


def msvc_env() -> dict[str, str]:
    """The environment of the newest Visual Studio's x64 developer prompt (`vcvars64.bat`).

    It puts cl.exe, link.exe and the Windows SDK on PATH / INCLUDE / LIB; nvcc gets it with --use-local-env (no search
    of its own).
    """
    vswhere = Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"))
    vswhere = vswhere / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    vc_tools = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
    found = ""
    if vswhere.is_file():
        found = (
            subprocess.run(
                [vswhere, "-latest", "-products", "*", "-requires", vc_tools, "-property", "installationPath", "-utf8"],
                check=True,
                capture_output=True,
            )
            .stdout.decode("utf-8")
            .strip()
        )
    if not found:
        sys.exit(
            "no MSVC found: install the Visual Studio 2022 Build Tools with the C++ workload, e.g. winget install"
            ' --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --norestart --add'
            ' Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
        )
    bat = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    # `cmd /u` writes the built-in `set` output as UTF-16LE, preserving paths outside the console code page.
    # Expand the batch path once, inside quotes, and disable delayed expansion for paths that contain `!`.
    key = "FASTFORKS_VCVARS64"
    out = subprocess.run(
        f'cmd.exe /d /v:off /u /s /c ""%{key}%" >nul && set"',
        executable=os.environ.get("COMSPEC", "cmd.exe"),
        env={**os.environ, key: str(bat)},
        check=True,
        capture_output=True,
    ).stdout.decode("utf-16-le")
    environment = dict(line.split("=", 1) for line in out.splitlines() if "=" in line and not line.startswith("="))
    environment.pop(key, None)
    return environment


def manifest_name() -> str:
    """The manifest a build writes: a Windows build (DLL, or cubin) has its own, next to the Linux one."""
    if JETSON:
        return "manifest.aarch64.toml"
    return "manifest.windows.toml" if WINDOWS else "manifest.toml"


def pip_cuda_home() -> Path:
    import nvidia  # noqa: PLC0415 - only present with the kernels group

    return Path(next(iter(nvidia.__path__))) / "cu13"


def toolkit(nvcc: Path) -> tuple[str, str]:
    """(`major.minor`, full build line) of `nvcc`."""
    out = subprocess.run([nvcc, "--version"], check=True, capture_output=True, text=True).stdout
    m = re.search(r"release (\d+\.\d+)", out)
    if m is None:
        sys.exit(f"cannot parse nvcc version:\n{out}")
    return m[1], out.strip().splitlines()[-1]


def cuda_include(cuda: Path) -> Path:
    """Header directory of the toolkit: `include/`, or `targets/x86_64-linux/include/` in a conda-forge one."""
    conda = cuda / "targets" / "x86_64-linux" / "include"
    return conda if (conda / "cuda_runtime.h").is_file() else cuda / "include"


def host_compiler(ccbin: str, env: dict[str, str] | None = None) -> str:
    """First line of `<ccbin> --version`; on Windows the banner of `cl` (on stderr) in the MSVC environment."""
    if WINDOWS:
        cl = shutil.which("cl", path=(env or {}).get("Path") or (env or {}).get("PATH"))
        if cl is None:
            sys.exit("cl.exe is not on the MSVC environment's PATH")
        out = subprocess.run([cl], check=False, capture_output=True, text=True, errors="replace", env=env).stderr
        # the banner is localized (its language is part of the build id otherwise): keep the version only
        m = re.search(r"\b(\d+\.\d+\.\d+(?:\.\d+)?)\b.*\b(x64|x86|ARM64)\b", out)
        if m is None:
            sys.exit(f"cannot parse the cl banner:\n{out}")
        return f"MSVC cl {m[1]} {m[2]}"
    return subprocess.run([ccbin, "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]


def host_glibc(ccbin: str) -> tuple[int, int]:
    """The glibc version of the headers `ccbin` compiles against (its sysroot), `(0, 0)` if not glibc."""
    out = subprocess.run(
        [ccbin, "-dM", "-E", "-include", "features.h", "-x", "c", "-"],
        input="",
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    ver = dict(re.findall(r"#define __GLIBC(_MINOR)?__ (\d+)", out))
    return (int(ver[""]), int(ver["_MINOR"])) if len(ver) == 2 else (0, 0)  # noqa: PLR2004 - major + minor


def check_glibc(path: Path) -> None:
    """Exit if a Linux x86-64 library needs a newer glibc than PyTorch's wheels do.

    Read from the versions in the ELF string table: a newer build host does not always mean that newer symbols are used.
    """
    versions = [(int(a), int(b)) for a, b in re.findall(rb"GLIBC_(\d+)\.(\d+)(?:\.\d+)?\x00", path.read_bytes())]
    if not versions:
        sys.exit(f"{path}: missing glibc symbol versions in Linux shared library")
    if max(versions) > MAX_GLIBC:
        need, most = (".".join(map(str, v)) for v in (max(versions), MAX_GLIBC))
        sys.exit(f"{path}: requires glibc {need}; build with a --ccbin whose sysroot has glibc {most}")


def check_no_home_path(path: Path) -> None:
    """Exit if a binary names a home directory: a source path, or the run path in the `specs` of conda's gcc."""
    found = re.search(rb"(?:/home/|/Users/|\\Users\\)[\x20-\x7e]+", path.read_bytes())
    if found:
        sys.exit(f"{path}: contains the build machine's path {found[0].decode()}")


def host_toolchain(nvcc_build: str, ccbin: str, glibc_patch: bool, msvc: dict[str, str] | None) -> dict[str, str]:  # noqa: FBT001
    """The manifest's `[toolchain]` table (part of the build id)."""
    if msvc is not None:
        return {
            "nvcc": nvcc_build,
            "host_compiler": host_compiler(ccbin, msvc),
            "windows_sdk": msvc.get("WindowsSDKVersion", "").rstrip("\\"),  # the UCRT headers / static libraries
            "c_runtime": "static (/MT)",
        }
    return {
        "nvcc": nvcc_build,
        "host_compiler": host_compiler(ccbin),
        "glibc": "{}.{}".format(*host_glibc(ccbin)),  # the sysroot sets the GLIBC symbol versions a .so needs
        "glibc_rsqrt_patch": str(glibc_patch).lower(),
    }


def gencode(target: str) -> str:
    kind, num = target.split("_")
    return f"-gencode=arch=compute_{num},code={kind}_{num}"


def c_exports(lib_dir: Path, cfg: dict) -> list[str]:
    """Names of the `extern "C"` functions in the library's sources (its ctypes API)."""
    from fastforks._core.kernel_symbols import exports  # noqa: PLC0415

    return exports((lib_dir / s).read_text(encoding="utf-8") for s in cfg["sources"])


def symbol_lines(lib_dir: Path, toolchain: dict, sources_sha256: str) -> list[str]:
    """The manifest's `[symbols]` table: a hash per exported function (see `fastforks._core.kernel_symbols`)."""
    from fastforks._core.kernel_symbols import library_symbols  # noqa: PLC0415

    hashes = library_symbols(
        lib_dir, lf_bytes(lib_dir / "build.toml").decode(), toolchain, sources_sha256=sources_sha256
    )
    return ["", "[symbols]", *(f'{k} = "{v}"' for k, v in hashes.items())]


def _symbol_update(name: str) -> tuple[Path, str]:
    """Prepare only the `[symbols]` table of an existing manifest (no rebuild, same `build_id`)."""
    lib_dir = LIBS / name
    path = lib_dir / manifest_name()
    path = path if path.is_file() else lib_dir / "manifest.toml"  # a cubin library without a Windows build
    text = path.read_text(encoding="utf-8")
    text = text.split("\n\n[symbols]", 1)[0].rstrip("\n")
    raw = tomllib.loads(text)
    lines = symbol_lines(lib_dir, raw["toolchain"], raw["sources_sha256"])
    return path, "\n".join([text, *lines]) + "\n"


def refresh_symbols(*names: str) -> None:
    """Check all requested builds before writing any changes to their recorded function hashes."""
    try:
        updates = [_symbol_update(name) for name in names]
    except ValueError as exc:
        sys.exit(str(exc))
    for path, text in updates:
        path.write_text(text, encoding="utf-8", newline="\n")


def large_parameters(cubin: bytes) -> dict[str, int]:
    """Kernels of a cubin whose parameter constant bank is over 4 KB, with its size in bytes.

    The bank (`.nv.constant0.<kernel>`) also holds up to 1 KB of driver data, so a kernel close to the limit counts too.
    """
    found: dict[str, int] = {}
    at = cubin.find(b"\x7fELF")
    while at >= 0:
        elf = memoryview(cubin)[at:]
        (table,) = struct.unpack_from("<Q", elf, 40)
        entry, count, names = struct.unpack_from("<HHH", elf, 58)
        sections = [struct.unpack_from("<IIQQQQ", elf, table + i * entry) for i in range(count)]
        strings = bytes(elf[sections[names][4] :][: sections[names][5]]) if count else b""
        for name, _, _, _, _, size in sections:
            section = strings[name:].split(b"\0", 1)[0].decode()
            if section.startswith(".nv.constant0.") and size > LARGE_PARAMETERS:
                kernel = section.removeprefix(".nv.constant0.")
                found[kernel] = max(size, found.get(kernel, 0))
        at = cubin.find(b"\x7fELF", at + 4)
    return found


def report_large_parameters(name: str, cubins: Iterable[Path]) -> None:
    """Say after a Linux build of a cubin library that Windows cannot load it."""
    large = {k: n for p in cubins if p.suffix == ".fatbin" for k, n in large_parameters(p.read_bytes()).items()}
    if large and not WINDOWS:
        print(f"{name}: kernel parameters over 4 KB ({large}): Windows needs its own build of this library")


def nvcc_cmd(  # noqa: PLR0913, PLR0917 - internal helper, all inputs needed
    cuda: Path, src_dir: Path, cfg: dict, target: str, out: Path, ccbin: str, exports: Path
) -> list[str]:
    host = [] if WINDOWS else [f"-ccbin={ccbin}"]  # Windows: the vcvars environment's cl.exe (--use-local-env)
    cmd = [str(cuda / "bin" / "nvcc"), *host, *cfg["flags"], gencode(target), f"-I{cuda_include(cuda)}"]
    if cfg["kind"] == "cubin":
        cmd.append("-fatbin")
    elif WINDOWS:
        # As on Linux, the toolkit is passed explicitly; MSVC comes from the vcvars environment (--use-local-env).
        # /MT links the C runtime statically (no MSVC redistributable needed); the .def file exports only our C API;
        # /Brepro drops the PE time stamps and /d1trimfile the stage path from __FILE__, for the same bytes on rebuild.
        cmd += [
            "--use-local-env",
            "--dont-use-profile",
            "-ldir",
            str(cuda / "nvvm" / "libdevice"),
            "-isystem",
            str(cuda_include(cuda) / "cccl"),
            "-cudadevrt",
            "none",
            "-shared",
            "-cudart",
            "static",
            f"-L{cuda / 'lib' / 'x64'}",
            "-Xcompiler",
            "/MT,/EHsc,/Brepro,/Zc:__cplusplus",
            "-Xcompiler",
            f"/d1trimfile:{src_dir}\\",
            "-Xlinker",
            f"/DEF:{exports}",
            "-Xlinker",
            "/Brepro",
            "-Xlinker",
            "/NOIMPLIB",
            "-Xlinker",
            "/NOEXP",
        ]
    else:
        # pip nvcc: its nvcc.profile embeds absolute build-machine paths, so pass the toolkit explicitly; the CUDA
        # runtime is linked statically so the library needs only the driver.
        cmd += [
            "--dont-use-profile",
            "-ldir",
            str(cuda / "nvvm" / "libdevice"),
            "-isystem",
            str(cuda_include(cuda) / "cccl"),
            "-cudadevrt",
            "none",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-cudart",
            "static",
            "-Xlinker",
            f"-L{cuda}/lib",
            "-Xlinker",
            f"-L{cuda}/lib64",
            "-Xcompiler",
            f"-ffile-prefix-map={src_dir}=.",
            "-Xlinker",
            "--strip-all",  # same bytes from every checkout and run; ctypes needs only the dynamic symbols
            # No tie to the build compiler's libstdc++ (GCC 14: GLIBCXX_3.4.32, newer than e.g. Ubuntu 22.04's); the
            # ctypes C ABI shares no C++ objects with the caller.
            "-Xcompiler",
            "-static-libstdc++",
            "-Xcompiler",
            "-static-libgcc",
            "-Xlinker",
            f"--version-script={exports}",  # export only our C API, not the static libstdc++ copy
        ]
    return [*cmd, "-o", str(out), *(str(src_dir / s) for s in cfg["sources"] if s.endswith(".cu"))]


def stack_frames(path: Path, cuda: Path) -> str:
    """The kernels of a binary with a stack frame: a run-time indexed array or spilled registers, slow in a hot loop."""
    tool = shutil.which("cuobjdump", path=f"{cuda / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}")
    if tool is None:  # the pip and conda-forge toolkits come without it
        return "unknown (no cuobjdump)"
    elf = subprocess.run([tool, "-elf", path], check=False, capture_output=True, text=True).stdout
    frames = re.findall(r"function: (\w+)\(0x\w+\)\s+frame size: 0x(\w+)", elf)
    return ", ".join(f"{kernel} {int(size, 16)} B" for kernel, size in frames if int(size, 16)) or "none"


def lf_bytes(path: Path) -> bytes:
    """The file with LF line ends: a Windows checkout with `core.autocrlf` hashes like a Linux one."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def build_hashes(lib_dir: Path, cfg: dict, tk: str, toolchain: dict[str, str]) -> tuple[str, hashlib._Hash]:
    """(build id, sources hash) of a library."""
    h = hashlib.sha256(lf_bytes(lib_dir / "build.toml") + tk.encode() + RECIPE.encode())
    h.update(repr(sorted(toolchain.items())).encode())  # same id <=> same sources, settings and toolchain
    src = hashlib.sha256(lf_bytes(lib_dir / "build.toml"))
    for s in cfg["sources"]:
        h.update(lf_bytes(lib_dir / s))
        src.update(lf_bytes(lib_dir / s))
    return h.hexdigest()[:12], src


def build_lib(
    name: str,
    cuda: Path,
    jobs: int,
    glibc_patch: bool,  # noqa: FBT001
    ccbin: str,
) -> None:
    lib_dir = LIBS / name
    cfg = tomllib.loads((lib_dir / "build.toml").read_text(encoding="utf-8"))
    tk, nvcc_build = toolkit(cuda / "bin" / "nvcc")
    msvc = msvc_env() if WINDOWS else None
    toolchain = host_toolchain(nvcc_build, ccbin, glibc_patch, msvc)
    build_id, src = build_hashes(lib_dir, cfg, tk, toolchain)
    out_dir = ROOT / "build" / "kernels" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".fatbin" if cfg["kind"] == "cubin" else ".dll" if WINDOWS else ".so"
    targets = JETSON_TARGETS if JETSON else cfg["targets"]
    suffix = "-aarch64" if JETSON and cfg["kind"] == "shared" else ""
    files = {t: out_dir / f"{name}-{build_id}-{t}{suffix}{ext}" for t in targets}
    tools = os.pathsep.join(str(d) for d in (cuda / "bin", cuda / "nvvm" / "bin"))
    if WINDOWS:  # module-definition file: the DLL's exports (the import library is not written)
        exports = out_dir / f".{name}-{build_id}.def"
        exports.write_text("EXPORTS\n" + "".join(f"    {s}\n" for s in c_exports(lib_dir, cfg)), encoding="utf-8")
    else:  # linker version script, not part of the output
        exports = out_dir / f".{name}-{build_id}.exports"
        exports.write_text(f"{{ global: {'; '.join(c_exports(lib_dir, cfg))}; local: *; }};\n", encoding="utf-8")
    src_dir = STAGE / f"{name}-{build_id}"
    _check_stage()
    src_dir.mkdir(exist_ok=True)
    for s in cfg["sources"]:  # same bytes for the same build id; replace() keeps concurrent builds safe
        name_ = Path(s).name  # a shared header (`../fused_conv.h`) goes next to the library's own sources
        tmp_src = src_dir / f".{name_}.{os.getpid()}"
        tmp_src.write_bytes((lib_dir / s).read_bytes())
        tmp_src.replace(src_dir / name_)
    base = dict(msvc if msvc is not None else os.environ)
    path = base.pop("Path", "") or base.pop("PATH", "")  # Windows environment keys are case-insensitive
    env = dict(base, PATH=f"{tools}{os.pathsep}{path}")

    def one(target: str) -> None:
        if files[target].is_file():
            return
        tmp = files[target].with_suffix(".tmp")
        print(f"{name} {target} ...", flush=True)
        subprocess.run(nvcc_cmd(cuda, src_dir, cfg, target, tmp, ccbin, exports), check=True, env=env)
        check_no_home_path(tmp)
        if ext == ".so" and not JETSON:
            check_glibc(tmp)
        tmp.replace(files[target])
        print(f"{name} {target}: stack frames: {stack_frames(files[target], cuda)}", flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, targets))
    exports.unlink()
    meta = tomllib.loads((lib_dir / "meta.toml").read_text(encoding="utf-8"))
    lines = [
        "# Generated by tools/build_kernels.py from build.toml, meta.toml and the sources; do not edit.",
        f'name = "{name}"',
        f'build_id = "{build_id}"',
        f'toolkit = "{tk}"',
        f'sources_sha256 = "{src.hexdigest()}"  # build.toml + sources, checked by the tests',
        f'kind = "{cfg["kind"]}"',
        *(['os = "windows"'] if WINDOWS else ['os = "linux-aarch64"'] if JETSON else []),
        f'url = "{URL}"',
        f"licence = {json.dumps(meta['licence'])}",
        f"derived_from = {json.dumps(meta['derived_from'])}",
        "",
        "[toolchain]",
        *(f"{k} = {json.dumps(v)}" for k, v in toolchain.items()),
        "",
        "[files]",
    ]
    for t, p in files.items():
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f'{t} = {{ name = "{p.name}", sha256 = "{digest}", size = {p.stat().st_size} }}')
    lines += symbol_lines(lib_dir, toolchain, src.hexdigest())
    (lib_dir / manifest_name()).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    report_large_parameters(name, files.values())
    print(f"{name}@{build_id}: {sum(p.stat().st_size for p in files.values()) / 2**20:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("libs", nargs="*", help="library names (default: all with a build.toml)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel nvcc processes")
    ap.add_argument("--cuda-home", type=Path, help="CUDA toolkit (default: the pip nvidia-cuda-nvcc)")
    ap.add_argument("--ccbin", default="gcc", help="host compiler (default: gcc)")
    ap.add_argument("--symbols", action="store_true", help="only refresh the [symbols] tables (no build)")
    a = ap.parse_args()
    if a.symbols:
        names = a.libs or sorted(p.parent.name for p in LIBS.glob("*/build.toml"))
        refresh_symbols(*names)
        return
    cuda = a.cuda_home or pip_cuda_home()
    tk, _ = toolkit(cuda / "bin" / "nvcc")
    names = a.libs or sorted(p.parent.name for p in LIBS.glob("*/build.toml"))
    if WINDOWS:
        kinds = {n: tomllib.loads((LIBS / n / "build.toml").read_text(encoding="utf-8"))["kind"] for n in names}
        # A cubin library gets a Windows build only on request (named, or it already has one): see the docstring.
        win = {n for n, k in kinds.items() if k == "shared" or a.libs or (LIBS / n / "manifest.windows.toml").is_file()}
        if skipped := sorted(set(names) - win):
            print(f"skipping the cubin libraries (built on Linux, they load on Windows): {', '.join(skipped)}")
        for name in (n for n in names if n in win):
            build_lib(name, cuda, a.jobs, False, a.ccbin)  # noqa: FBT003 - no glibc
        return
    header = (cuda_include(cuda) / "crt" / "math_functions.h").read_text(encoding="utf-8")
    patched = "_NV_RSQRT_SPECIFIER" in header
    if tuple(map(int, tk.split("."))) < (13, 1) and host_glibc(a.ccbin) >= (2, 42) and not patched:
        sys.exit(
            f"CUDA {tk} headers clash with glibc >= 2.42 (rsqrt): patch them (shared/patches/) or use a host compiler"
            " with an older sysroot"
        )
    for name in names:
        build_lib(name, cuda, a.jobs, patched, a.ccbin)


if __name__ == "__main__":
    main()
