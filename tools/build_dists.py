"""Build the core wheel, the model distributions of dists.toml and the `fastforks` metapackage into dist/.

    uv run python tools/build_dists.py [DIST ...]

The core wheel `fastforks-core` ships every model family whose code licence is permissive (`CORE_CLASSES`);
dists.toml cuts the other families into separate distributions by class of the code licence, across all tasks. Each is
staged in a temporary directory: the selected model directories, their upstream licence files (listed in the wheel
metadata), and a generated pyproject.toml pinning the same fastforks-core version and the libraries its models need
(the cards' `ModelCard.requires`, with the version specs of the core pyproject extras). The core wheel gets one extra
per distribution (`fastforks-core[nc]` = fastforks-nc of the same version); its licence expression and licence files
gain those of the families it ships. `fastforks` is a metapackage without code: fastforks-core with every distribution
and the `libs` extra (every optional library but TensorRT), so `pip install fastforks` installs everything. All of this
is added at build time only: the distributions are not on an index that `uv lock` could resolve. A plain `uv build`
(or `pip install .`) of the source tree is one wheel with every model family, like `pip install -e .`.

The wheels hold no compiled code, but each is published once per platform of `PLATFORMS` instead of as `any`: pip on a
platform left out takes the last release that covers it, as Arm Linux did for 0.5.1, which had no kernels for the
Jetson. This needs that no source distribution is published.
"""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: fastforks-core depends on tomli there
    import tomli as tomllib

from fastforks._core import registry
from fastforks._core.cards import LIBRARY_EXTRA, ModelCard

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


# Linux on x86-64 and Arm (Jetson), Windows, Apple silicon (torch >= 2.8 has no wheels for Intel Macs)
PLATFORMS = ("manylinux_2_17_x86_64", "manylinux_2_17_aarch64", "win_amd64", "win_arm64", "macosx_11_0_arm64")

CORE = "fastforks-core"
META = "fastforks"
CORE_CLASSES = ("permissive",)
"""Code-licence classes whose model families ship in the core wheel."""


def _cards(spec: dict) -> list[ModelCard]:
    """One card per model family of a dists.toml entry: its tasks (default: all) and classes of the code licence."""
    tasks, classes = spec.get("tasks", registry.TASKS), spec["code_classes"]
    found = {(card.task, card.family): card for t in tasks for card, _ in registry.cards(t).values()}
    return [card for _, card in sorted(found.items()) if card.licence.code_class in classes]


def select(spec: dict) -> list[Path]:
    """Model directories of a dists.toml entry (sorted by task, then family)."""
    return [ROOT / "src" / "fastforks" / card.task / "models" / card.family for card in _cards(spec)]


def library_requirements(spec: dict, extras: dict[str, list[str]]) -> list[str]:
    """Requirement strings of the optional libraries the models of a dists.toml entry need.

    Args:
        spec: The dists.toml entry.
        extras: The core pyproject `[project.optional-dependencies]`.

    Returns:
        The requirements (version specs from the extras that install the needed libraries), sorted, no duplicates.
    """
    wanted = {LIBRARY_EXTRA[lib] for card in _cards(spec) for lib in card.requires}
    return sorted({req for extra in wanted for req in extras[extra]})


def _licences(dirs: list[Path]) -> tuple[set[str], list[str]]:
    """The code licence expressions and the licence files (relative to the source root) of model directories."""
    licences, files = set(), []
    for d in dirs:
        card = tomllib.loads((d / "card.toml").read_text(encoding="utf-8"))
        licences.add(card["licence"]["code"])
        files += [(d / f).relative_to(ROOT).as_posix() for f in card["licence"]["files"]]
    return licences, files


def _expression(licences: set[str]) -> str:
    """`a AND b AND ...` over SPDX expressions; compound ones in parentheses unless they are plain AND chains."""
    terms = set()
    for x in licences:
        terms |= set(x.split(" AND ")) if " OR " not in x and "(" not in x else {f"({x})"}
    return " AND ".join(sorted(terms))


def stage(name: str, spec: dict, version: str, out: Path, extras: dict[str, list[str]] | None = None) -> None:
    dirs = select(spec)
    for d in dirs:
        shutil.copytree(
            d, out / d.relative_to(ROOT), ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "golden.toml")
        )
    licences, files = _licences(dirs)
    include = [d.relative_to(ROOT).as_posix() for d in dirs]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    if extras is None:
        extras = project["optional-dependencies"]
    deps = [f"{CORE}=={version}", *library_requirements(spec, extras)]
    pyproject = f"""\
[project]
name = "{name}"
version = "{version}"
description = "{spec["summary"]}"
readme = "README.md"
requires-python = ">=3.10"
license = "{_expression(licences)}"
license-files = {files!r}
dependencies = {json.dumps(deps)}

{_urls(project)}
[build-system]
requires = ["hatchling>=1.27"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
only-include = {json.dumps(include)}
sources = ["src"]
"""
    (out / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    (out / "README.md").write_text(f"# {name}\n\n{spec['summary']}\n", encoding="utf-8")


def _urls(project: dict) -> str:
    """Return the `[project.urls]` table of the source pyproject, for the generated distributions."""
    return "[project.urls]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in project.get("urls", {}).items())


_MODELS_EXCLUDE = '"src/fastforks/*/models/*/golden.toml"'


def core_pyproject(text: str, dists: dict, version: str) -> str:
    """Return the core pyproject.toml: the permissive model families, their licences and one extra per distribution.

    Args:
        text: The source pyproject.toml.
        dists: The parsed dists.toml.
        version: The fastforks version.

    Returns:
        The pyproject.toml text for the core wheel.
    """
    if META in dists or CORE in dists:
        msg = f"dists.toml: {META} and {CORE} are built from pyproject.toml, not from dists.toml"
        raise ValueError(msg)
    project = tomllib.loads(text)["project"]
    licences, files = _licences(select({"code_classes": CORE_CLASSES}))
    lines = text.splitlines(keepends=True)
    for key, value in (
        ("license", json.dumps(_expression({project["license"], *licences}))),
        ("license-files", json.dumps([*project["license-files"], *files])),
    ):
        i = next((i for i, x in enumerate(lines) if x.startswith(f"{key} = ")), None)
        if i is None:
            msg = f"pyproject.toml has no top-level `{key} = ...` line"
            raise ValueError(msg)
        lines[i] = f"{key} = {value}\n"
    text = "".join(lines)
    if _MODELS_EXCLUDE not in text:
        msg = f"pyproject.toml: the wheel exclude has no {_MODELS_EXCLUDE}"
        raise ValueError(msg)
    others = [d.relative_to(ROOT).as_posix() + "/" for spec in dists.values() for d in select(spec)]
    exclude = ", ".join([*(json.dumps(x) for x in others), _MODELS_EXCLUDE])
    text = text.replace(_MODELS_EXCLUDE, exclude, 1)
    extras = "".join(f'{name.removeprefix("fastforks-")} = ["{name}=={version}"]\n' for name in dists)
    head = "[project.optional-dependencies]\n"
    if head not in text:
        msg = "pyproject.toml has no [project.optional-dependencies] table"
        raise ValueError(msg)
    return text.replace(head, head + extras, 1)


def build_core(dists: dict, version: str, out: Path = DIST) -> None:
    """Build the core wheel from a staged copy of the tree with the pyproject.toml of `core_pyproject`."""
    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp)
        for name in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
            shutil.copy2(ROOT / name, stage_dir / name)
        shutil.copytree(ROOT / "src", stage_dir / "src", ignore=shutil.ignore_patterns("__pycache__", "*.so"))
        text = core_pyproject((ROOT / "pyproject.toml").read_text(encoding="utf-8"), dists, version)
        (stage_dir / "pyproject.toml").write_text(text, encoding="utf-8")
        subprocess.run(["uv", "build", "--quiet", "--wheel", "-o", out, stage_dir], check=True)


def meta_pyproject(text: str, dists: dict, version: str) -> str:
    """Return the pyproject.toml of the `fastforks` metapackage: fastforks-core with every distribution and `libs`.

    Args:
        text: The source pyproject.toml (description, authors, keywords, classifiers, URLs and the `libs` extra check).
        dists: The parsed dists.toml.
        version: The fastforks-core version.

    Returns:
        The pyproject.toml text of a wheel without code that pins fastforks-core of the same version.
    """
    project = tomllib.loads(text)["project"]
    if "libs" not in project["optional-dependencies"]:
        msg = "pyproject.toml has no `libs` extra (every optional library), which the metapackage installs"
        raise ValueError(msg)
    picks = ",".join([*(name.removeprefix("fastforks-") for name in dists), "libs"])
    # The same extras as fastforks-core, so `pip install "fastforks[sfm]"` works (what the install hints name).
    extras = sorted(
        {*project["optional-dependencies"], *(name.removeprefix("fastforks-") for name in dists)} - {"libs"}
    )
    extra_lines = "\n".join(f'{e} = ["{CORE}[{e}]=={version}"]' for e in extras)
    tables = (", ".join(f"{k} = {json.dumps(v)}" for k, v in a.items()) for a in project["authors"])
    authors = ", ".join("{" + x + "}" for x in tables)  # TOML inline tables
    return f"""\
[project]
name = "{META}"
version = "{version}"
description = {json.dumps(project["description"])}
readme = "README.md"
license = "Apache-2.0"
license-files = ["LICENSE"]
authors = [{authors}]
requires-python = {json.dumps(project["requires-python"])}
keywords = {json.dumps(project.get("keywords", []))}
classifiers = {json.dumps(project["classifiers"])}
dependencies = ["{CORE}[{picks}]=={version}"]

[project.optional-dependencies]
{extra_lines}

{_urls(project)}
[build-system]
requires = ["hatchling>=1.27"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
bypass-selection = true
"""


def build_meta(dists: dict, version: str, out: Path = DIST) -> None:
    """Build the `fastforks` metapackage (no code; README and LICENSE of the project)."""
    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp)
        for name in ("README.md", "LICENSE"):
            shutil.copy2(ROOT / name, stage_dir / name)
        (stage_dir / "pyproject.toml").write_text(
            meta_pyproject((ROOT / "pyproject.toml").read_text(encoding="utf-8"), dists, version), encoding="utf-8"
        )
        subprocess.run(["uv", "build", "--quiet", "--wheel", "-o", out, stage_dir], check=True)


def split_platforms(wheel: Path) -> list[Path]:
    """Replace a `py3-none-any` wheel by one with the same files for each of `PLATFORMS`."""
    if not wheel.name.endswith("-py3-none-any.whl"):
        msg = f"{wheel.name} is not a py3-none-any wheel"
        raise ValueError(msg)
    out = []
    with zipfile.ZipFile(wheel) as src:
        info = next(n for n in src.namelist() if n.endswith(".dist-info/WHEEL"))
        record = info.replace("/WHEEL", "/RECORD")
        for platform in PLATFORMS:
            text = src.read(info).decode().replace("Tag: py3-none-any", f"Tag: py3-none-{platform}")
            digest = base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest()).rstrip(b"=").decode()
            lines = src.read(record).decode().splitlines()
            rows = [f"{info},sha256={digest},{len(text.encode())}" if x.startswith(f"{info},") else x for x in lines]
            changed = {info: text, record: "\n".join(rows) + "\n"}
            out.append(wheel.with_name(wheel.name.replace("-any.whl", f"-{platform}.whl")))
            with zipfile.ZipFile(out[-1], "w", zipfile.ZIP_DEFLATED) as dst:
                for item in src.infolist():
                    dst.writestr(copy.copy(item), changed.get(item.filename) or src.read(item))  # writestr changes it
    wheel.unlink()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dists", nargs="*", help=f"names from dists.toml, {CORE} or {META} (default: all)")
    ap.add_argument("--out", type=Path, default=DIST, help="output directory (default: dist/)")
    a = ap.parse_args()
    dists = tomllib.loads((ROOT / "dists.toml").read_text(encoding="utf-8"))
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    for name in a.dists or [CORE, META, *dists]:
        if name in (CORE, META):
            (build_core if name == CORE else build_meta)(dists, version, a.out)
            continue
        if not select(dists[name]):
            print(f"{name}: no models yet, skipped")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            stage(name, dists[name], version, Path(tmp))
            subprocess.run(["uv", "build", "--quiet", "--wheel", "-o", a.out, tmp], check=True)
    for wheel in sorted(a.out.glob("fastforks*-py3-none-any.whl")):
        split_platforms(wheel)


if __name__ == "__main__":
    main()
