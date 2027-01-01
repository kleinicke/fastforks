"""Passed GPU tests and what they ran: a pass counts again while nothing it used has changed (`tools/gpu_suite.py`).

A pass is stored with a digest of the files the test used and of its environment (`environment`: GPU, driver, Python,
every installed package, the FASTFORKS_* settings). The files are the modules of this repository that were loaded when
the test ended (`FF_TEST_FILES`, written by tests/conftest.py), with the data files of their packages: card.toml pins
the weights, golden.toml the reference, manifest.toml the kernel binaries, each by SHA-256.

A process runs several tests, so a test of one model sees the modules of the models before it. Those are left out,
unless the model imports them too (`select_tests.family_closures`). A test that starts other processes uses all of src/,
as nobody sees what those load. Tables with an entry per model count with the entry of the test's model only.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
from typing import TYPE_CHECKING, Any

import select_tests

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

ONE_OWNER = re.compile(r"src/fastforks/(?:[^/]+/models|kernels)/[^/]+/")  # a model family's or kernel library's folder
REF_TABLES = re.compile(r"src/fastforks/_core/[^/]+\.json|tools/golden/(?:validated|not_worse)\.json")
NEW_PROCESS = re.compile(r"^\s*(?:import|from) (?:subprocess|multiprocessing)\b", re.MULTILINE)
NO_DATA = {".md", ".pyc", ".so", ".o"}
NOT_RESULTS = re.compile(r"_(?:PATH|CACHE|CACHES|DATA)$")  # settings that say where files are, not what they hold

_ENVIRONMENT = """
import importlib.metadata as m, json, platform, subprocess, torch
try:
    q = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    gpu = subprocess.run(q, capture_output=True, text=True, check=True).stdout.strip()
except (OSError, subprocess.CalledProcessError):
    gpu = torch.cuda.get_device_name() + " " + platform.release()
dists = sorted({f"{d.name}=={d.version}" for d in m.distributions() if d.name != "fastforks-core"})
print(json.dumps([gpu, platform.platform(terse=True), platform.python_version(), torch.__version__, dists]))
"""


def environment(python: Sequence[str]) -> str:
    """Digest of what the tests run on, asked from the interpreter `python` that runs them."""
    out = subprocess.run([*python, "-c", _ENVIRONMENT], capture_output=True, text=True, check=True).stdout
    settings = {k: v for k, v in os.environ.items() if k.startswith("FASTFORKS_") and not NOT_RESULTS.search(k)}
    return _sha(out.splitlines()[-1], json.dumps(settings, sort_keys=True))


def _sha(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:24]


class Tree:
    """The files of a worktree as they are now; make a new one after an edit."""

    def __init__(self, root: Path) -> None:
        """Index src/, tests/ and tools/ of `root`."""
        self.root = root
        names = [p.relative_to(root).as_posix() for top in ("src", "tests", "tools") for p in _files(root / top)]
        self.files = frozenset(names)
        self._data: dict[str, list[str]] = {}  # package folder -> its files that are not modules
        for f in names:
            if f.startswith("src/") and not f.endswith(".py"):
                self._data.setdefault(self._package(f), []).append(f)
        self._loose = [f for f in names if not f.startswith("src/") and not f.endswith(".py")]
        self.families = select_tests.families(root)
        self.family = {ref: name for name, f in self.families.items() for ref in f["refs"]}
        self._refs = sorted(self.family, key=len, reverse=True)

    def _package(self, file: str) -> str:
        folder = file.rpartition("/")[0]
        while folder and f"{folder}/__init__.py" not in self.files:
            folder = folder.rpartition("/")[0]
        return folder

    @functools.cached_property
    def closures(self) -> dict[str, set[str]]:
        """Family -> the files its models import (read from the source, a few seconds)."""
        return select_tests.family_closures(select_tests.Graph(self.root), self.families)

    def ref(self, test: str) -> str | None:
        """The model a test id names (`test_x[REF-kernels]`)."""
        return next((r for r in self._refs if f"[{r}-" in test or f"[{r}]" in test), None)

    def state(self) -> str:
        """Changes when a file is edited, added or removed: a run during an edit proves nothing."""
        stats = ((p, p.stat()) for top in ("src", "tests", "tools") for p in _files(self.root / top))
        return _sha(*(f"{p}:{s.st_mtime_ns}:{s.st_size}" for p, s in stats))

    def used(self, test: str, before: Iterable[str], after: Iterable[str]) -> set[str]:
        """The modules that count for `test`, from those loaded in its process before and after it."""
        before, after = set(before), set(after)
        ref = self.ref(test)
        if ref is not None:
            own = self.closures[self.family[ref]]
            after -= {f for f in before - own if ONE_OWNER.match(f)}
            after |= own & self.files
        mine = [f for f in after if f.startswith(("tests/", "tools/")) and f != "tests/conftest.py"]
        if any(NEW_PROCESS.search(self._text(f)) for f in mine if f.startswith("tests/")):
            after |= {f for f in self.files if f.startswith("src/") and f.endswith(".py")}
        return after

    def digest(self, test: str, modules: Iterable[str]) -> str:
        """Digest of `modules` and the data files that go with them, for `test`."""
        modules = sorted(modules)
        folders = {self._package(f) for f in modules if f.startswith("src/")}
        data = {d for folder in folders for d in self._data.get(folder, [])}
        text = "".join(self._text(f) for f in modules if not f.startswith("src/"))
        data |= {d for d in self._loose if d.rpartition("/")[2] in text}
        ref = self.ref(test)
        return _sha(
            *(f"{f}:{self._content(f, ref if REF_TABLES.fullmatch(f) else None)}" for f in (*modules, *sorted(data)))
        )

    @functools.cache  # noqa: B019 - one tree per run
    def _text(self, file: str) -> str:
        path = self.root / file
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    @functools.cache  # noqa: B019 - one tree per run
    def _content(self, file: str, ref: str | None) -> str:
        path = self.root / file
        if not path.is_file():
            return "missing"
        if ref is None:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        return _sha(json.dumps(self._entry(json.loads(self._text(file)), ref), sort_keys=True))

    def _entry(self, table: Any, ref: str) -> Any:  # noqa: ANN401 - JSON
        """`table` without the entries of other models, and without the kernel builds of all models (`builds`)."""
        if isinstance(table, list):
            return [v for v in table if not (isinstance(v, str) and v in self.family and v != ref)]
        if not isinstance(table, dict):
            return table
        keep = (k for k in table if k == ref or (k not in self.family and k != "builds"))
        return {k: self._entry(table[k], ref) for k in keep}


def _files(top: Path) -> list[Path]:
    return sorted(p for p in top.rglob("*") if p.suffix not in NO_DATA and "__pycache__" not in p.parts and p.is_file())


class Store:
    """The passes of this machine, one JSON line each; the last line of a test counts."""

    def __init__(self, path: Path, env: str, commit: str = "") -> None:
        """Read `path` (a line cut off by a crash is ignored); new passes are of the environment `env`."""
        self.path, self.env, self.commit = path, env, commit
        self._sets: dict[str, list[str]] = {}  # the tests of a file share their list of modules
        self.rows: dict[str, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else ():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if "modules" in row:
                self._sets[row["set"]] = row["modules"]
            else:
                self.rows[row["id"]] = row

    def add(self, tree: Tree, test: str, modules: set[str], sec: float) -> None:
        """Store a pass."""
        names = sorted(modules)
        key = _sha(*names)
        row = {"id": test, "digest": tree.digest(test, names), "env": self.env, "set": key, "sec": sec}
        row["commit"] = self.commit  # for people: where it passed
        lines = [] if key in self._sets else [{"set": key, "modules": names}]
        self._sets[key], self.rows[test] = names, row
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(x) + "\n" for x in (*lines, row))

    def drop(self, test: str) -> None:
        """A failure ends the earlier pass."""
        if test in self.rows:
            sec = self.rows[test]["sec"]
            self.rows[test] = row = {"id": test, "digest": "", "env": "", "set": "", "sec": sec, "commit": ""}
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    def holds(self, tree: Tree, test: str) -> bool:
        """Whether `test` passed with the files and the environment of now."""
        row = self.rows.get(test)
        if row is None or row["env"] != self.env or row["set"] not in self._sets:
            return False
        return row["digest"] == tree.digest(test, self._sets[row["set"]])

    def seconds(self, test: str) -> float | None:
        """How long `test` took the last time."""
        row = self.rows.get(test)
        return row["sec"] if row else None
