"""Read and write the per-family `golden.toml` files (`src/fastforks/<task>/models/<family>/golden.toml`).

Each holds `[tolerance]` (parity bounds) and `[refs."<id>@<rev>"]` (SHA-256 + provenance of each golden output). A
reference's optional `file` names its published file when multiple versions of a fixture are available. The files stay
out of the wheels.

`tools/golden/validated.json` (`RECORDS`) says which kernel builds a GPU run checked each ref with; `load` / `dump` read
and write it as the section `"validated"`. It is generated (`pytest -m gpu --record`): one line per kernel build with
the hash of each function, one line per ref with its builds and errors. A Windows run's record is the ref's `"windows"`.

A golden whose reference run itself differs by OS (PyTorch's CPU ops built with MSVC vs GCC) has a per-OS golden: a
`[refs."<id>@<rev>".windows]` sub-table with its own `sha256` and provenance, file `<id>@<rev>.windows.npz`, written
by the family's `tools/golden/<family>.py` run on that OS (`FASTFORKS_GOLDEN_OS=windows`, see `_common.write`).
The tests on that OS compare with it (`platform_golden`); everything else, tolerances included, stays the entry's.
"""

from __future__ import annotations

import copy
import functools
import json
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: fastforks-core depends on tomli there
    import tomli as tomllib

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

SRC = Path(__file__).resolve().parents[1] / "src" / "fastforks"
RECORDS = Path(__file__).with_name("golden") / "validated.json"
SECTIONS = ("tolerance", "refs")
HEADER = """\
# Golden outputs of this family (tests/synth.py pair, files in $FASTFORKS_GOLDEN_PATH), written by
# tools/golden/<family>.py from `upstream` (+ `patch` from tools/golden/patches/). [tolerance]: max |diff| on CPU
# float32 (`cpu_atol`), and on GPU the main output's mean |diff| and 99th percentile (disparity: px; divided by the
# reference's median |value| if `relative = true`). Not shipped in wheels.
"""
DEFAULT_TOLERANCE = {"cpu_atol": 2e-3, "gpu_mean": 0.02, "gpu_p99": 0.25}
# Per-OS records inside a ref's validation record: a Windows GPU run validates the Windows DLL builds of the `shared`
# kernel libraries (manifest.windows.toml) next to the Linux record, which stays the entry's own keys. `aarch64` is the
# same for a Jetson run (manifest.aarch64.toml builds). As sub-tables in `[refs."<ref>"]`: a per-OS golden file.
OS_SLOTS = ("windows", "aarch64")


def os_slot() -> str | None:
    """This platform's slot (`"windows"`, `"aarch64"`), or None (x86-64 Linux and macOS use the entries' own keys)."""
    if sys.platform == "linux" and platform.machine() == "aarch64":
        return "aarch64"
    return "windows" if sys.platform == "win32" else None


def golden_files(ref: str, entry: dict) -> list[tuple[str | None, str, str, str]]:
    """`(slot, local file, published file, sha256)` of every golden file of a `[refs]` entry: its own, then per OS."""
    own = f"{ref}.npz"
    out: list[tuple[str | None, str, str, str]] = [(None, own, entry.get("file", own), entry["sha256"])]
    for slot in OS_SLOTS:
        if slot in entry:
            name = f"{ref}.{slot}.npz"
            out.append((slot, name, entry[slot].get("file", name), entry[slot]["sha256"]))
    return out


def platform_golden(ref: str, entry: dict) -> tuple[str, str, str]:
    """`(local file, published file, sha256)` of the golden the tests on this OS compare with."""
    files = {slot: rest for slot, *rest in golden_files(ref, entry)}
    local, published, sha = files.get(os_slot(), files[None])
    return local, published, sha


def text_codes(texts: list[str]) -> np.ndarray:
    """OCR goldens store texts as `[N, L]` float32 Unicode code points, zero-padded (exact up to 2^24)."""
    out = np.zeros((len(texts), max(map(len, texts), default=0)), np.float32)
    for i, t in enumerate(texts):
        out[i, : len(t)] = [ord(c) for c in t]
    return out


def path(family: str, task: str = "stereo") -> Path:
    """The `golden.toml` of `family`."""
    return SRC / task / "models" / family / "golden.toml"


def load(family: str, task: str = "stereo") -> dict:
    """Contents of a family's file (empty sections if it does not exist yet)."""
    p = path(family, task)
    data = tomllib.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    unknown = set(data) - set(SECTIONS)
    if unknown:
        msg = f"{p}: unknown section(s) {sorted(unknown)}"
        raise ValueError(msg)
    data = {"tolerance": dict(DEFAULT_TOLERANCE), "refs": {}} | data
    records = load_records()
    return data | {"validated": {ref: copy.deepcopy(records[ref]) for ref in data["refs"] if ref in records}}


def _map_records(entry: dict, change: Callable[[dict], dict]) -> dict:
    """`change` applied to a ref's own validation record and to the one of each other target."""
    slots = {k: change(entry[k]) for k in record_slots(entry) if k in entry}
    own = {k: v for k, v in entry.items() if k not in slots}
    return (change(own) if own else {}) | slots


def _builds(record: dict) -> dict[str, str]:
    """Library -> `lib@build` of a validation record."""
    return {k.split("@")[0]: k.split(":")[0] for k in record.get("kernels", ())}


def load_records() -> dict[str, dict]:
    """Every ref's validation record, with the function hashes (`symbols`) of its kernel builds filled in."""
    if not RECORDS.is_file():
        return {}
    stat = RECORDS.stat()
    return _load_records(RECORDS, stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=1)
def _load_records(path: Path, _mtime: int, _size: int) -> dict[str, dict]:
    data = json.loads(path.read_text(encoding="utf-8"))

    def fill(record: dict) -> dict:
        builds, used = _builds(record), record.get("symbols", {})
        hashes = {lib: data["builds"][builds[lib]] for lib in used}
        full = {lib: hashes[lib] if n == "all" else {k: hashes[lib][k] for k in n} for lib, n in used.items()}
        return record | ({"symbols": full} if "symbols" in record else {})

    return {ref: _map_records(entry, fill) for ref, entry in data["records"].items()}


def dump_records(records: dict[str, dict]) -> None:
    """Write `RECORDS`: the function hashes once per build; one line per build and per ref, so merges stay readable."""
    builds: dict[str, dict[str, str]] = {}
    for entry in records.values():
        for record in validated_records(entry):
            for lib, hashes in record.get("symbols", {}).items():
                builds.setdefault(_builds(record)[lib], {}).update(hashes)

    def strip(record: dict) -> dict:
        tags = _builds(record)
        used = {
            lib: "all" if len(hashes) == len(builds[tags[lib]]) else sorted(hashes)
            for lib, hashes in sorted(record.get("symbols", {}).items())
        }
        return record | ({"symbols": used} if "symbols" in record else {})

    def table(rows: dict[str, dict]) -> str:
        return ",\n".join(f"{json.dumps(k)}: {json.dumps(rows[k])}" for k in sorted(rows))

    sorted_builds = {tag: dict(sorted(hashes.items())) for tag, hashes in builds.items()}
    refs = {ref: _map_records(entry, strip) for ref, entry in records.items()}
    text = f'{{"builds": {{\n{table(sorted_builds)}\n}},\n"records": {{\n{table(refs)}\n}}}}\n'
    tmp = RECORDS.with_suffix(".tmp")  # a run that is stopped here keeps the old file
    tmp.write_text(text, encoding="utf-8", newline="\n")
    tmp.replace(RECORDS)


def load_all(tasks: tuple[str, ...]) -> dict[str, dict]:
    """Every family's file by family name, plus its task under `"task"` (family names are unique across tasks)."""
    out: dict[str, dict] = {}
    for t in tasks:
        for p in sorted(SRC.glob(f"{t}/models/*/golden.toml")):
            if p.parent.name in out:
                msg = f"family {p.parent.name!r} exists in two tasks"
                raise ValueError(msg)
            out[p.parent.name] = load(p.parent.name, t) | {"task": t}
    return out


def _value(v: object) -> str:
    """A TOML value: JSON for scalars and lists, sorted inline tables for dicts."""
    if isinstance(v, dict):
        return "{" + ", ".join(f"{json.dumps(k)} = {_value(v[k])}" for k in sorted(v)) + "}"
    return json.dumps(v)


def _kept(p: Path) -> dict[tuple[str, str], tuple[list[str], str]]:
    """Lines of an existing file by (table header, key): the comment lines above the key and the key's own lines.

    A multi-line array runs up to the line that closes it.
    """
    out: dict[tuple[str, str], tuple[list[str], str]] = {}
    if not p.is_file():
        return out
    table, pending, lines = "", [], iter(p.read_text(encoding="utf-8").splitlines())
    for line in lines:
        if line.startswith("#"):
            pending.append(line)
        elif line.startswith("["):
            table, pending = line, []
        elif "=" in line:
            value = line
            while not _parses(value):
                value += "\n" + next(lines)
            out[table, line.split("=", 1)[0].strip()] = (pending, value)
            pending = []
        else:
            pending = []
    return out


def _parses(text: str) -> bool:
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return False
    return True


def record_slots(entry: dict) -> tuple[str, ...]:
    """Subtables for OS builds and GPU runs that use only a subset of a family's CUDA libraries."""
    return (*OS_SLOTS, *sorted(k for k in entry if k.startswith("target_")))


def record_validation(entry: dict, record: dict, *, subset: tuple[int, int] | None = None) -> dict:
    """Keep the other targets' validation records, including the default full-library Linux run."""
    slot = os_slot()
    if subset is not None and slot is None:
        slot = f"target_linux_sm_{subset[0]}{subset[1]}"
    if slot:
        return entry | {slot: record}
    return record | {k: entry[k] for k in record_slots(entry) if k in entry}


def dump(family: str, data: dict, task: str = "stereo") -> None:
    """Write a family's file (sorted, stable formatting; comments and unchanged lines are kept) and its records."""
    old, new = load(family, task)["validated"], data["validated"]
    if old != new:
        dump_records({ref: v for ref, v in load_records().items() if ref not in old} | new)
    p = path(family, task)
    kept = _kept(p)

    def line(header: str, key: str, value: object) -> list[str]:
        above, old = kept.get((header, key), ([], ""))
        same = old and tomllib.loads(old).get(key) == value  # unchanged: keep its formatting and trailing comment
        return [*above, old if same else f"{key} = {_value(value)}"]

    def table(header: str, values: dict) -> list[str]:
        return [header, *(x for k, v in values.items() for x in line(header, k, v))]

    lines = [HEADER, *table("[tolerance]", data["tolerance"])]
    for ref in sorted(data["refs"]):
        entry = data["refs"][ref]
        slots = {k: entry[k] for k in OS_SLOTS if k in entry}
        lines += ["", *table(f'[refs."{ref}"]', {k: v for k, v in entry.items() if k not in slots})]
        for k, v in slots.items():
            lines += ["", *table(f'[refs."{ref}".{k}]', v)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")  # LF on Windows too


def validated_records(entry: dict) -> list[dict]:
    """The default Linux validation record, if any, followed by the other targets."""
    slots = record_slots(entry)
    own = {k: v for k, v in entry.items() if k not in slots}
    return ([own] if own else []) + [entry[k] for k in slots if k in entry]
