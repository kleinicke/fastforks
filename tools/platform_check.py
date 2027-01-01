"""What a release still has to test on AMD, Jetson, Windows and Mac, from the results in this repository.

    python tools/platform_check.py                     # every platform: nothing to test, or which models and why
    python tools/platform_check.py amd --refs          # only the names, for tools/rocm_check.py
    python tools/platform_check.py add mac pytest.log  # passes of `pytest -v` or of tools/rocm_check.py (rows.jsonl)

Every platform has kernel files of its own, pinned in its manifests, so a release can ship files of older
sources that passed there.
A test is required ("must") for

- a kernel build that no passed result names,
- a build of older sources than today's whose library's Python side changed after its last passed result (a build of
  today's sources goes with today's Python, which the NVIDIA tests run),
- changed lines that name the platform (`is_amd`, `_orin`) or are in files for it: no other platform runs them,
- a family that never passed there.

The few smallest models that cover all of that are listed: for a shared file, of the family it is named after or whose
code imports it most directly; for functions beside the models, their unit tests instead. "Should" are other changes of
model and shared code since: the other platforms run the same code, so a release can go out without them. "Known" are
models that failed on their last run there: trying them again is a decision, not a duty.

Results: passed rows of docs/data/speed/<device>.jsonl (with commit and kernel builds), the Windows records of
tools/golden/validated.json, and docs/data/checks/<platform>.jsonl, which `add` writes. The commit says which code ran.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import select_tests
from gpu_suite import weights_table

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: fastforks-core depends on tomli there
    import tomli as tomllib

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ROOT = Path(__file__).resolve().parents[1]
CHECKS = "docs/data/checks"
KERNELS = "src/fastforks/kernels/"
APPLE = re.compile(r"(?:^|[/_])(?:mlx|mps|metal|apple)|\.metal$")  # files only a Mac runs
NOT_CODE = re.compile(
    r"\.(?:cu|h|cpp|md|txt|npz)$|/(?:LICENSE|NOTICE|golden\.toml|build\.toml|meta\.toml|manifest[^/]*)$"
)
TEXT = re.compile(r'#|"""|import |from .* import ')  # lines that run nothing of their own
ANY = re.compile(r"\w")
OUTCOME = re.compile(r"(tests/\S+\.py)::[^\s\[]+(?:\[(.+?)\])? (PASSED|FAILED|ERROR)")


@dataclass(frozen=True)
class Platform:
    """Where its results are, which kernel builds it runs, and the words of code only it runs."""

    devices: str  # glob in docs/data/speed
    words: re.Pattern[str]
    manifest: str = ""

    def runs(self, file: str) -> bool:
        """Whether a change of `file` can matter there (kernel builds count by their ids instead)."""
        if NOT_CODE.search(file) or select_tests.REF_TABLES.fullmatch(file):
            return False
        return not self.manifest or not APPLE.search(file)


PLATFORMS = {
    "amd": Platform(
        "rx-*", re.compile(r"amd|(?<![a-z])hip(?![a-z])|rocm|miopen|gfx\d", re.IGNORECASE), "manifest.hip.toml"
    ),
    "jetson": Platform(
        "jetson-*",
        re.compile(r"jetson|orin(?![a-z])|tegra|aarch64|sm_87|is_integrated", re.IGNORECASE),
        "manifest.aarch64.toml",
    ),
    "windows": Platform("*-windows-*", re.compile(r"win32|windows|\.dll|msvc", re.IGNORECASE), "manifest.windows.toml"),
    "mac": Platform("apple-m*", re.compile(r"(?<![a-z])(?:mps|mlx|metal)(?![a-z])|darwin", re.IGNORECASE)),
}


@dataclass(frozen=True)
class Result:
    """A model that matched its reference: the code it ran and the kernel builds (`lib@build`)."""

    ref: str
    commit: str
    builds: frozenset[str]
    passed: bool = True


class History:
    """The repository now and at the commits of the results."""

    def __init__(self, root: Path) -> None:
        """Read the families of `root`."""
        self.root = root
        self.families = select_tests.families(root)
        self.family = {ref: name for name, f in self.families.items() for ref in f["refs"]}
        self.ref = {ref.partition("@")[0]: ref for ref in sorted(self.family)}  # rows can omit the revision
        self.weights = weights_table(root)

    def git(self, *args: str) -> str:
        """Output of a git command, empty if it fails (an unknown commit)."""
        r = subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, check=False)
        return r.stdout if r.returncode == 0 else ""

    @functools.cache  # noqa: B019 - one per run
    def time(self, commit: str) -> int:
        """When `commit` was made. It need not be part of the current history, which is squashed for releases."""
        return int(self.git("log", "-1", "--format=%ct", commit) or 0)

    @functools.cache  # noqa: B019 - one per run
    def commit(self, name: str) -> str:
        """The full hash of a recorded commit; of work in progress (`+dirty`), its parent."""
        return self.git(
            "rev-parse", "--verify", "--quiet", name.partition("+")[0].partition("-")[0] + "^{commit}"
        ).strip()

    @functools.cache  # noqa: B019
    def before(self, date: str) -> str:
        """The last commit before the day `date`, for records without a commit."""
        return self.git("rev-list", "-1", f"--before={date}T00:00:00", "HEAD").strip()

    @functools.cache  # noqa: B019
    def changed(self, commit: str) -> frozenset[str]:
        """Files of src/ that differ between `commit` and the worktree."""
        return frozenset(self.git("diff", "--name-only", "--no-renames", commit, "--", "src").splitlines())

    @functools.cached_property
    def release(self) -> str:
        """The commit of the last release."""
        return self.commit(self.git("describe", "--tags", "--abbrev=0", "--match", "v*").strip())

    def names(self, commit: str, file: str, words: re.Pattern[str]) -> bool:
        """Whether a line of code of `file` changed since `commit` and holds one of `words`."""
        diff = self.git("diff", "-U0", "--no-renames", commit, "--", file).splitlines()
        lines = [x[1:].strip() for x in diff if x[:1] in "+-" and x[:3] not in {"+++", "---"}]
        return file.endswith(".py") and any(words.search(x) and not TEXT.match(x) for x in lines)

    @functools.cached_property
    def closures(self) -> dict[str, set[str]]:
        """Family -> the files its models import."""
        return select_tests.family_closures(self.graph, self.families)

    @functools.cached_property
    def graph(self) -> select_tests.Graph:
        """Which file imports which."""
        return select_tests.Graph(self.root)

    @functools.cached_property
    def distance(self) -> dict[str, dict[str, int]]:
        """Family -> file -> how many imports lie between the family's own code and it."""
        out = {}
        for family, f in self.families.items():
            far = dict.fromkeys((x for x in self.closures[family] if x.startswith(f["dir"] + "/")), 0)
            todo = list(far)
            for file in todo:  # grows: breadth first
                new = [x for x in self.graph.imports(file) if x not in far]
                far |= dict.fromkeys(new, far[file] + 1)
                todo += new
            out[family] = far
        return out

    def nearest(self, file: str, families: set[str]) -> set[str]:
        """The families most likely to run `file`: those it is named after, else those whose code is closest to it."""
        path = Path(file)
        stem, folders = path.stem.replace("_", ""), {x.replace("_", "") for x in path.parts[:-1]}
        names = {f: f.replace("_", "") for f in families}
        if named := {f for f, n in names.items() if n in {stem, *folders} or (n[2:] and n in stem)}:
            return named
        far = {f: self.distance[f].get(file, 99) for f in families}
        return {f for f in families if far[f] == min(far.values())}

    def unit_tests(self, file: str, families: set[str]) -> list[str]:
        """The tests of a file of functions beside the models, which no model's own code imports."""
        task = file.removeprefix("src/fastforks/").partition("/")[0]
        if task not in {f["task"] for f in self.families.values()} or file.endswith("/_api.py"):  # every model runs it
            return []
        if any(self.distance[f].get(file, 99) <= 1 for f in families):
            return []
        tests = [t for t in self.graph.name if t.startswith("tests/test_") and t != "tests/test_golden.py"]
        return sorted(t for t in tests if file in self.graph.imports(t))


def _rows(files: Iterable[Path]) -> Iterator[dict[str, Any]]:
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def results(history: History, name: str) -> list[Result]:
    """The results of platform `name`, the newest code first."""
    p, data = PLATFORMS[name], history.root / "docs/data"
    found = [
        (r["ref"], r["commit"], (r.get("backend") or {}).get("kernels") or [], r.get("golden") == "pass")
        for r in _rows(sorted((data / "speed").glob(f"{p.devices}.jsonl")))
        if r.get("commit")
        and r.get("status") != "unsupported"
        and r.get("golden") != "skip"
        and (r["mode"] == "kernels" or not p.manifest)
    ]
    found += [
        (r["ref"], r["commit"], r["kernels"], "miss" not in r)
        for r in _rows((history.root / CHECKS).glob(f"{name}.jsonl"))
        if "ref" in r
    ]
    if name == "windows":
        records = json.loads((history.root / "tools/golden/validated.json").read_text(encoding="utf-8"))["records"]
        found += [
            (ref, history.before(w["date"]), w["kernels"], True)
            for ref, r in records.items()
            if (w := r.get("windows"))
        ]
    out = []
    for ref, commit, builds, ok in found:
        full, known = history.ref.get(ref.partition("@")[0]), history.commit(commit) if commit else ""
        if full and known:
            out.append(Result(full, known, frozenset(b.partition(":")[0] for b in builds), ok))
    return sorted(out, key=lambda r: (-history.time(r.commit), not r.passed))


def sources(lib: Path) -> str:
    """Digest of a kernel library's sources, as its manifests hold it."""
    text = (lib / "build.toml").read_bytes()
    files = [lib / name for name in tomllib.loads(text.decode())["sources"]]
    return hashlib.sha256(
        b"".join(x.replace(b"\r\n", b"\n") for x in (text, *(f.read_bytes() for f in files)))
    ).hexdigest()


def _cover(reasons: dict[str, set[str]], weights: dict[str, float], chosen: list[str]) -> list[str]:
    """Few small models that settle all `reasons` `chosen` does not: each time the one that settles most."""
    left = {why: refs for why, refs in reasons.items() if refs and not refs & set(chosen)}
    out: list[str] = []
    while left:
        count: dict[str, int] = defaultdict(int)
        for refs in left.values():
            for ref in refs:
                count[ref] += 1
        best = min(count, key=lambda r: (-count[r], weights.get(r, 0.0), r))
        out.append(best)
        left = {why: refs for why, refs in left.items() if best not in refs}
    return out


class Plan:
    """What platform `name` has to test: each reason with the models that would settle it, and the chosen models."""

    def __init__(self, history: History, name: str) -> None:
        """Compare the code and the kernel builds of now with the results."""
        self.history, self.name, self.platform = history, name, PLATFORMS[name]
        ran = results(history, name)
        self.ran, self.passed = ran, [r for r in ran if r.passed]
        newest = {r.ref: r.passed for r in reversed(ran)}
        self.good = {ref for ref, ok in newest.items() if ok}
        self.must: dict[str, set[str]] = {}
        self.should: dict[str, set[str]] = {}
        self.known: dict[str, set[str]] = {}
        self.tests: dict[str, list[str]] = {}  # file -> the unit tests it needs there
        self.older: list[str] = []  # builds of older sources than today's
        self._builds()
        self._shared()
        self._families()
        failed = set(newest) - {r.ref for r in self.passed}
        self.known |= {why: refs for why, refs in self.must.items() if refs <= failed}
        self.must = {why: refs for why, refs in self.must.items() if why not in self.known}
        self.models = _cover(self.must, history.weights, [])
        self.more = _cover(self.should, history.weights, self.models)

    def _smallest(self, families: Iterable[str]) -> set[str]:
        """The smallest model of each family, one that passed before if there is any."""
        every = [self.history.families[f]["refs"] for f in families]
        refs = [[r for r in e if r in self.good] or e for e in every if e]
        return {min(r, key=lambda x: (self.history.weights.get(x, 0.0), x)) for r in refs}

    def _named(self, files: Iterable[str], since: str) -> bool:
        """Whether lines for this platform changed in `files`."""
        mac = not self.platform.manifest
        return any(self.history.names(since, f, ANY if mac and APPLE.search(f) else self.platform.words) for f in files)

    def _changed(self, what: str, files: Iterable[str], since: str, families: Iterable[str]) -> None:
        """Note that `files` changed since a passed commit: a duty only if the lines are for this platform."""
        named = self._named(files, since)
        why = f"{what} changed in lines for {self.name}" if named else f"{what} changed"
        (self.must if named else self.should)[why] = self._smallest(families)

    def _builds(self) -> None:
        """Kernel builds without a pass, and the Python side of the others."""
        if not self.platform.manifest:
            return
        users: dict[str, set[str]] = defaultdict(set)
        for family, f in self.history.families.items():
            for lib in f["kernel_libs"]:
                users[lib].add(family)
        for lib, families in sorted(users.items()):
            folder = self.history.root / KERNELS / lib
            path = folder / self.platform.manifest
            if not path.is_file() and self.name == "windows":  # it also runs the Linux cubins
                path = folder / "manifest.toml"
            if not path.is_file():
                continue
            manifest = tomllib.loads(path.read_text(encoding="utf-8"))
            tag = f"{lib}@{manifest['build_id']}"
            older = manifest["sources_sha256"] != sources(folder)
            self.older += [tag] if older else []
            ran = next((r for r in self.passed if tag in r.builds), None)
            if ran is None:
                self.must[f"kernel build {tag} never passed"] = self._smallest(families)
                continue
            files = self.history.changed(ran.commit)
            code = [f for f in files if f.startswith(f"{KERNELS}{lib}/") and self.platform.runs(f)]
            if code and older:
                why = f"{tag} is of older sources, and the Python side of {lib} changed"
                self.must[why] = self._smallest(families)
            elif code:
                self._changed(f"Python side of {lib}", code, ran.commit, families)

    def _shared(self) -> None:
        """Code that several families import."""
        by_file: dict[str, set[str]] = defaultdict(set)
        for family, closure in self.history.closures.items():
            if self._runs_family(family):
                for file in closure:
                    by_file[file].add(family)
        for file, families in sorted(by_file.items()):
            own = "/models/" in file or (self.platform.manifest and file.startswith(KERNELS) and file.count("/") > 3)  # noqa: PLR2004 - in a library's folder
            if own or not file.startswith("src/") or not self.platform.runs(file):
                continue
            if tests := self.history.unit_tests(file, families):
                self._unit_tests(file, tests)
                continue
            near = self.history.nearest(file, families)
            ran = next((r for r in self.passed if self.history.family[r.ref] in near), None)
            if ran and file in self.history.changed(ran.commit):
                self._changed(file, [file], ran.commit, near)

    def _unit_tests(self, file: str, tests: list[str]) -> None:
        """Lines for this platform in `file` changed since its `tests` passed (never: since the last release)."""
        rows = _rows((self.history.root / CHECKS).glob(f"{self.name}.jsonl"))
        last = {r["test"]: self.history.commit(r["commit"]) for r in rows if "test" in r}
        since = {last.get(t) or self.history.release for t in tests}
        if any(c and file in self.history.changed(c) and self._named([file], c) for c in since):
            self.tests[file] = tests

    def _families(self) -> None:
        """Families without a pass, and those whose own code changed."""
        for family, f in sorted(self.history.families.items()):
            if not f["refs"] or not self._runs_family(family):
                continue
            ran = next((r for r in self.passed if self.history.family[r.ref] == family), None)
            if ran is None:
                self.must[f"{family} never passed"] = self._smallest([family])
                continue
            last = next(r for r in self.ran if self.history.family[r.ref] == family)
            files = self.history.changed(last.commit)
            if not last.passed:
                self.known[f"{last.ref} missed on its last run"] = {last.ref}
            if code := [x for x in files if x.startswith(f["dir"] + "/") and self.platform.runs(x)]:
                self._changed(family, code, last.commit, [family])

    def _runs_family(self, family: str) -> bool:
        """Whether the platform has code of its own in `family`: kernels, or what its card declares for MPS and MLX."""
        f = self.history.families[family]
        if self.platform.manifest:
            return bool(f["kernel_libs"])
        return (
            "mps_" in (card := (self.history.root / f["dir"] / "card.toml").read_text(encoding="utf-8"))
            or "mlx_" in card
        )


def add(history: History, name: str, log: Path) -> int:
    """Append the passes of a log to the platform's checks; the worktree has to be at the commit that ran."""
    commit = history.git("rev-parse", "--short=12", "HEAD").strip()
    text = log.read_text(encoding="utf-8")
    if log.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines()]
        found = {r["ref"]: (r["commit"], r["kernels"]) for r in rows if r["ok"] and r["mode"] == "kernels"}
    else:
        ended: dict[str, set[str]] = defaultdict(set)  # model or test file -> outcomes
        for test, case, outcome in OUTCOME.findall(text):
            ref = next((r for r in history.family if case == r or case.startswith(f"{r}-")), None)
            golden = test == "tests/test_golden.py"
            if ref and golden and PLATFORMS[name].manifest:
                sys.exit("a pytest log does not name kernel builds: use tools/rocm_check.py or tools/speed_survey.py")
            ended[(ref or "") if golden else test].add(outcome)
        found = {x: (commit, []) for x, outcomes in ended.items() if x and outcomes == {"PASSED"}}
    path = history.root / CHECKS / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for ref, (ran, builds) in sorted(found.items()):
            what = {"test": ref} if ref.startswith("tests/") else {"ref": ref, "kernels": sorted(builds)}
            f.write(json.dumps(what | {"commit": ran}) + "\n")
    print(f"{len(found)} passes added to {path.relative_to(history.root)}")
    return 0


def _print(todo: Plan, *, full: bool) -> None:
    gb = sum(todo.history.weights.get(r, 0.0) for r in todo.models)
    print(
        f"\n{todo.name}: "
        + (f"must test {len(todo.models)} models ({gb:.1f} GB)" if todo.models else "no model must be tested")
    )
    for why in list(todo.must)[: None if full else 8]:
        print(f"  {why}")
    if len(todo.must) > 8 and not full:  # noqa: PLR2004 - a screenful
        print(f"  ... and {len(todo.must) - 8} more reasons (--why)")
    if todo.models:
        print("  models: " + " ".join(todo.models))
    for file, tests in todo.tests.items():
        print(f"  unit tests, {file} changed in lines for {todo.name}: {' '.join(tests)}")
    if todo.known:
        print("  known: " + "; ".join(todo.known))
    if todo.older:
        print("  ships older kernel builds: " + " ".join(todo.older))
    if todo.more:
        print(f"  should, when convenient: {len(todo.more)} more models for {len(todo.should)} other changes")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("args", nargs="*", metavar="PLATFORM", help=f"{', '.join(PLATFORMS)}; or: add PLATFORM LOG")
    ap.add_argument("--refs", action="store_true", help="print only the models that must be tested")
    ap.add_argument("--all", action="store_true", help="with --refs: also those that should be")
    ap.add_argument("--why", action="store_true", help="every reason")
    a = ap.parse_args()
    history = History(ROOT)
    adding = a.args[:1] == ["add"]
    names = a.args[1:2] if adding else a.args or list(PLATFORMS)
    if not names or set(names) - set(PLATFORMS) or (adding and len(a.args) != 3):  # noqa: PLR2004 - add PLATFORM LOG
        ap.error(f"platforms: {', '.join(PLATFORMS)}")
    if adding:
        return add(history, names[0], Path(a.args[2]))
    waiting = False
    for name in names:
        todo = Plan(history, name)
        waiting |= bool(todo.models or todo.tests)
        if a.refs:
            print(" ".join([*todo.models, *(todo.more if a.all else [])]))
        else:
            _print(todo, full=a.why)
    return int(waiting)


if __name__ == "__main__":
    sys.exit(main())
