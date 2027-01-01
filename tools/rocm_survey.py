"""Models on a rented AMD GPU, one at a time: download, compare with the golden, time, delete the weights.

    python tools/rocm_survey.py                       # one variant per family, weights up to 0.5 GB, smallest first
    python tools/rocm_survey.py --limit 5             # a first look
    python tools/rocm_survey.py --max-gb 20 --all     # every variant
    python tools/rocm_survey.py --only raft-small resnet50.tv2_in1k

For a container whose Python already has a ROCm build of PyTorch (`rocm/pytorch`), on native Linux or WSL2. It installs
the libraries the models need with torch and torchvision pinned to the image's builds (pip would otherwise replace them
with CUDA wheels), checks one matmul and one convolution against the CPU, adds this GPU to docs/data/devices.toml
(`detect` of tools/speed_survey.py) and then runs that tool's `prepare` and `run` for one ref at a time with a cache of
its own, removed after each ref: the disk only ever holds one model.

Rows land in docs/data/speed/<slug>.jsonl of this checkout; `--work`/results.jsonl is a copy after every model, for a
machine that can disappear. Finished rows are skipped, so the same command continues a stopped run. Under WSL2 the
device entry gets `-wsl2` in its slug and `hidden = true`: the Windows driver runs the GPU there, so its times are not
those of native Linux. Gated weights are left out: no Hugging Face token belongs on a stranger's machine.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
REGISTRY = ROOT / "docs" / "data" / "devices.toml"
_PROBE = """
import json, torch
import torchvision
out = {"torch": torch.__version__, "torchvision": torchvision.__version__, "hip": torch.version.hip, "gpu": ""}
if torch.version.hip and torch.cuda.is_available():
    out["gpu"] = torch.cuda.get_device_name(0)
    torch.manual_seed(0)
    a, x, k = torch.randn(256, 256), torch.randn(1, 8, 64, 64), torch.randn(16, 8, 3, 3)
    conv = torch.nn.functional.conv2d
    pairs = [(a @ a, a.cuda() @ a.cuda()), (conv(x, k), conv(x.cuda(), k.cuda()))]
    out["max_diff"] = max(float((c - g.cpu()).abs().max()) for c, g in pairs)
print(json.dumps(out))
"""
_BRIDGE_HINT = """
Under WSL2 the host's librocdxg.so can be older than the image's ROCm (Salad, 2026-12-27: `undefined symbol:
hsaKmtSetPersistingCacheSize`, then a segmentation fault). Use an image with an older ROCm, or, on a machine without an
integrated GPU, the image's own library:
    mkdir -p ~/dxg
    ln -sf "$(python3 -c 'import _rocm_sdk_core as m; print(m.__path__[0])')/lib/librocdxg.so.1" ~/dxg/
    ln -sf librocdxg.so.1 ~/dxg/librocdxg.so && export LD_LIBRARY_PATH=~/dxg:$LD_LIBRARY_PATH"""
MAX_DIFF = 1e-3  # CPU against GPU in the probe, values of order 10


def is_wsl(version: str | None = None) -> bool:
    """Whether this Linux runs under WSL2 (its kernel names Microsoft; `/dev/dxg` is the GPU there)."""
    return "microsoft" in (platform.release() if version is None else version).lower() or Path("/dev/dxg").exists()


def requirements(project: dict[str, Any]) -> list[str]:
    """What the models and the golden check need from pyproject.toml, without torch and torchvision."""
    groups = project["dependency-groups"]
    dev = [r for r in groups["dev"] if isinstance(r, str) and r.startswith("pytest==")]
    wanted = [*project["project"]["dependencies"], *groups["vision"], *dev]
    return [r for r in wanted if re.split(r"[^A-Za-z0-9_-]", r, maxsplit=1)[0] not in {"torch", "torchvision"}]


def device_entry(detected: str, *, wsl: bool) -> tuple[str, str]:
    """`(slug, devices.toml table)` from `speed_survey.py detect`'s output; WSL2 gets a hidden entry of its own."""
    slug = detected.split("]", 1)[0].removeprefix("[")
    if not wsl:
        return slug, detected.strip() + "\n"
    table = detected.strip().replace(f"[{slug}]", f"[{slug}-wsl2]", 1)
    table = re.sub(r'^name = "(.*)"$', r'name = "\1 (WSL2)"', table, count=1, flags=re.MULTILINE)
    return f"{slug}-wsl2", table + "\nhidden = true\n"


def _probe() -> dict[str, Any]:
    r = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        hint = _BRIDGE_HINT if r.returncode < 0 and is_wsl() else ""
        msg = f"PyTorch does not work on this GPU (exit code {r.returncode}):\n{r.stderr[-2000:]}{hint}"
        raise SystemExit(msg)
    info = json.loads(r.stdout.strip().splitlines()[-1])
    if not info["hip"]:
        msg = f"torch {info['torch']} is not a ROCm build: start from an image such as rocm/pytorch"
        raise SystemExit(msg)
    if not info["gpu"]:
        msg = f"torch {info['torch']} sees no AMD GPU: check `rocminfo` (WSL2 needs ROCm 7.1 or newer in the image)"
        raise SystemExit(msg)
    if not info["max_diff"] <= MAX_DIFF:  # also NaN
        msg = f"{info['gpu']}: a matmul or convolution differs from the CPU by {info['max_diff']:.3g}"
        raise SystemExit(msg)
    return info


def _install(info: dict[str, Any]) -> None:
    if sys.version_info >= (3, 11):
        import tomllib  # noqa: PLC0415
    else:
        import tomli as tomllib  # noqa: PLC0415
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    pip = [sys.executable, "-m", "pip", "install", "--quiet"]
    with tempfile.TemporaryDirectory() as tmp:
        pins = Path(tmp) / "pins.txt"
        pins.write_text(f"torch=={info['torch']}\ntorchvision=={info['torchvision']}\n", encoding="utf-8")
        subprocess.run([*pip, "-c", str(pins), *requirements(project)], check=True)
    subprocess.run([*pip, "--no-deps", "-e", str(ROOT)], check=True)
    after = _probe()
    if (after["torch"], after["hip"]) != (info["torch"], info["hip"]):
        msg = f"the install replaced torch {info['torch']} with {after['torch']}: start again from a fresh container"
        raise SystemExit(msg)


def _register() -> str:
    r = subprocess.run(
        [sys.executable, str(TOOLS / "speed_survey.py"), "detect"], capture_output=True, text=True, check=False
    )
    if r.returncode != 0:
        msg = f"speed_survey.py detect failed:\n{r.stderr[-2000:]}"
        raise SystemExit(msg)
    slug, table = device_entry(r.stdout, wsl=is_wsl())
    text = REGISTRY.read_text(encoding="utf-8")
    if f"[{slug}]" not in text:
        REGISTRY.write_text(f"{text.rstrip()}\n\n{table}", encoding="utf-8")
    return slug


def _models(slug: str, a: argparse.Namespace) -> list[tuple[float, str, str]]:
    """`(GB of weights, survey ref, golden ref)`, smallest first."""
    import goldens  # noqa: PLC0415
    import speed_survey  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    gated = {
        ref
        for family in goldens.load_all(registry.TASKS).values()
        for ref, entry in family["refs"].items()
        if entry.get("gated")
    }
    jobs = speed_survey.plan(speed_survey._device(slug), a.only, [a.mode], subset=not (a.all or a.only))  # noqa: SLF001
    out = set()  # a device with two dtypes per ref has two jobs of it
    for job in jobs:
        variant = registry.resolve(job["task"], job["ref"])[1]
        gb = sum(w.size or 0 for w in variant.weights) / 1e9
        if not job["skip"] and variant.ref not in gated and (a.only or gb <= a.max_gb):
            out.add((gb, job["ref"], variant.ref))
    return sorted(out)[: a.limit]


def _fetch_golden(ref: str, folder: Path) -> None:
    import fetch_goldens  # noqa: PLC0415
    import goldens  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415
    from fastforks._core.files import FileSpec, download, sha256_of  # noqa: PLC0415

    entries = {r: e for family in goldens.load_all(registry.TASKS).values() for r, e in family["refs"].items()}
    if ref not in entries:
        return  # the survey row says `golden: skip`
    name, sha256 = goldens.platform_golden(ref, entries[ref])
    if not (folder / name).is_file() or sha256_of(folder / name) != sha256:
        url = fetch_goldens.GOLDEN_URL.format(file=quote(name, safe=""))
        download(url, folder / name, FileSpec(name, sha256))


def _rows(slug: str, mode: str) -> dict[str, dict[str, Any]]:
    path = ROOT / "docs" / "data" / "speed" / f"{slug}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return {row["ref"]: row for row in map(json.loads, filter(str.strip, lines)) if row["mode"] == mode}


def wsl_env() -> dict[str, str]:
    """The workers ask for expandable segments; AMD's WSL2 driver rejects them (hipErrorInvalidValue on first use).

    A download longer than 30 s is no hang (fastforks._core.amd_runtime), also for a worker that asks for the GPU first.
    """
    pauses = {"ROCR_DISABLE_WAIT_TIMEOUT": "1"}
    return {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"} | pauses if is_wsl() else {}


def survey(slug: str, models: list[tuple[float, str, str]], a: argparse.Namespace) -> list[str]:
    """Measure `models`; the refs that could not be prepared (weights or golden not downloaded)."""
    cache, golden = a.work / "cache", a.work / "golden"
    golden.mkdir(parents=True, exist_ok=True)
    env = (
        wsl_env()
        | os.environ
        | {
            "FASTFORKS_CACHE": str(cache / "fastforks"),
            "HF_HOME": str(cache / "hf"),
            "TORCH_HOME": str(cache / "torch"),
            "FASTFORKS_GOLDEN_PATH": str(golden),
            "FASTFORKS_NONCOMMERCIAL": "1",
        }
    )
    tool, missing = [sys.executable, str(TOOLS / "speed_survey.py")], []
    for n, (gb, ref, golden_ref) in enumerate(models, 1):
        if ref in _rows(slug, a.mode) and not a.force:
            continue
        print(f"\n[{n}/{len(models)}] {ref} ({gb:.2f} GB)", flush=True)
        select = ["--device", slug, "--only", ref]
        try:
            _fetch_golden(golden_ref, golden)
            subprocess.run([*tool, "prepare", *select], env=env, check=True)
            subprocess.run(
                [*tool, "run", *select, "--modes", a.mode, "--timeout", str(a.timeout), "--force"],
                env=env,
                check=True,
            )
        except (subprocess.CalledProcessError, OSError, RuntimeError) as e:  # the next model may still work
            print(f"   not measured: {' '.join(str(e).split())[:300]}", flush=True)
            missing.append(ref)
        finally:
            if not a.keep_weights:
                shutil.rmtree(cache, ignore_errors=True)
        rows = ROOT / "docs" / "data" / "speed" / f"{slug}.jsonl"
        if rows.is_file():
            shutil.copyfile(rows, a.work / "results.jsonl")
    return missing


def summary(rows: dict[str, dict[str, Any]], refs: list[str], missing: list[str]) -> str:
    """Counts, then one line per model that did not pass."""
    got = {ref: rows[ref] for ref in refs if ref in rows and ref not in missing}
    passed = [r for r, row in got.items() if row["status"] == "ok" and row.get("golden") == "pass"]
    lines = [f"{len(passed)} of {len(refs)} models match their golden"]
    for ref in refs:
        if ref in passed:
            continue
        row = got.get(ref)
        if row is None:
            why = "not measured (download failed or the run stopped)"
        elif row["status"] != "ok":
            why = f"{row['status']}: {row.get('error', '')}"
        else:
            why = f"golden {row.get('golden', 'missing')}: {row.get('golden_error') or row.get('golden_msg') or ''}"
        lines.append(f"  {ref}: {' '.join(why.split())[:200]}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=[], metavar="REF", help="these models, whatever their size")
    ap.add_argument("--all", action="store_true", help="every variant instead of one per family")
    ap.add_argument("--max-gb", type=float, default=0.5, help="largest weights of one model (default 0.5)")
    ap.add_argument("--limit", type=int, help="stop after this many models")
    ap.add_argument("--timeout", type=float, default=900, help="seconds per model")
    ap.add_argument("--work", type=Path, default=Path.home() / "ff-rocm", help="weights, goldens, results.jsonl")
    ap.add_argument("--mode", choices=("portable", "kernels"), default="portable", help="default: %(default)s")
    ap.add_argument("--force", action="store_true", help="measure models again that already have a row")
    ap.add_argument("--keep-weights", action="store_true", help="do not delete a model's weights after its run")
    ap.add_argument("--skip-install", action="store_true", help="the libraries are installed already")
    a = ap.parse_args()
    a.work = a.work.expanduser().absolute()
    info = _probe()
    print(f"{info['gpu']}, torch {info['torch']}, HIP {info['hip']}, {'WSL2' if is_wsl() else 'native Linux'}")
    if not a.skip_install:
        _install(info)
    sys.path[:0] = [str(ROOT / "src"), str(TOOLS)]
    importlib.invalidate_caches()  # packages pip just installed
    slug = _register()
    models = _models(slug, a)
    if not models:
        msg = "no model matches --only / --max-gb"
        raise SystemExit(msg)
    print(f"{len(models)} models, {sum(m[0] for m in models):.1f} GB to download in total, device {slug}", flush=True)
    missing = survey(slug, models, a)
    print("\n" + summary(_rows(slug, a.mode), [ref for _, ref, _ in models], missing))
    print(f"rows: {a.work / 'results.jsonl'}\ndevice entry: the [{slug}] table of {REGISTRY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
