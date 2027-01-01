#!/usr/bin/env python3
"""GPU test suite: runs what has not passed with this code yet, two small tests at once, resumable.

    python3 tools/gpu_suite.py --log suite.log --lock LOCK_COMMAND       # in a memory-capped unit
    python3 tools/gpu_suite.py --log suite.log --no-lock --dry-run       # what would run, and about how long

A pass is kept in `--store` and counts again while the test's code, kernels, weights, reference, GPU, driver and
packages are the same (`tools/test_results.py`). A stopped run therefore continues where it was. A random `--sample` of
the kept passes runs again every time: if one of them fails, none of the kept passes is trusted and all tests run.

Phases:
  1. parallel: tests that are not timed and whose model is not very big, `--workers` pytest processes at once
     (VRAM budget `--vram-gb`, RAM guard `--ram-gb` read from the unit's cgroup, OMP threads = cores / workers).
  2. serial: big-model and timed / measured tests, one pytest process at a time, alone on the GPU.
  3. rerun: every test that failed in phase 1 or timed out runs once more alone; a pass there is logged as DIFF.
Classification is data: `tools/gpu_suite_classes.toml` plus per-ref VRAM from `docs/data/*.jsonl` (peak_reserved_mb) and
the size of the weights. A file whose source uses timing / memory-measuring APIs is serial by default. The tests of one
model share a process, so that they can share what it loaded. The suite holds the GPU lock (`--lock`, env `FF_GPU_LOCK`)
in blocks: it starts units for `--group-sec` seconds, finishes them and lets others have the GPU before the next block.
The log has one line per test (`PASSED|FAILED|ERROR|SKIPPED|KEPT <nodeid>`). Exit code 1 if a test failed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import TextIO

from test_results import Store, Tree, environment

if sys.version_info >= (3, 11):
    import tomllib
else:  # Python 3.10: fastforks-core depends on tomli there
    import tomli as tomllib

HERE = Path(__file__).resolve().parent
RESULT = re.compile(r"^(\S+::\S.*?) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b.*\[\s*\d+%\]\s*$")
TIMED = re.compile(
    r"perf_counter|time\.time\(\)|monotonic|max_memory_|memory_reserved|mem_get_info|nvidia-smi|CUDAGraph|"
    r"cuda\.Event|ru_maxrss|VmRSS|reset_peak"
)
UNIT_TIMEOUT = 420  # minimum per-unit timeout (s); units get max(this, 3 x estimated seconds), at most MAX_TIMEOUT
MAX_TIMEOUT = 1800
DEFAULT_SEC = 1.0  # seconds of a test that has not run here yet (`[seconds]` in gpu_suite_classes.toml: per file)
TIMEOUT_RC = 124  # exit code of a unit killed at its timeout (as `timeout(1)`)
MAX_STALLS = 2  # lock groups in a row without a finished unit before a phase gives up


def pytest_cmd(python: list[str], args: list[str]) -> list[str]:
    return [*python, "-m", "pytest", "-p", "no:cacheprovider", "--slow", "-m", "gpu", *args]


def vram_table(worktree: Path) -> dict[str, tuple[float, float]]:
    """Ref -> its lowest and highest measured peak (GB): on the smallest and the largest input."""
    rows: dict[str, list[float]] = {}
    for f in (worktree / "docs/data").glob("*.jsonl"):
        for line in f.open():
            if "peak_reserved_mb" not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("ref") and row.get("peak_reserved_mb"):
                rows.setdefault(row["ref"], []).append(row["peak_reserved_mb"] / 1024)
    return {ref: (min(v), max(v)) for ref, v in rows.items()}


def weights_table(worktree: Path) -> dict[str, float]:
    """Ref -> size of its weights (GB)."""
    out = {}
    for f in (worktree / "src/fastforks").glob("*/models/*/card.toml"):
        for v in tomllib.loads(f.read_text(encoding="utf-8"))["variants"]:
            out[f"{v['id']}@{v['revision']}"] = sum(w.get("size", 0) for w in v["weights"]) / 1e9
    return out


class Classes:
    """Test classification: timed / big tests run serial, the rest in parallel; VRAM estimates per test."""

    def __init__(self, worktree: Path, big_gb: float, default_gb: float) -> None:
        """Read `gpu_suite_classes.toml` and the per-ref VRAM table of `worktree`."""
        cfg = tomllib.loads((HERE / "gpu_suite_classes.toml").read_text())
        self.serial = set(cfg.get("serial_files", []))
        self.parallel_ok = set(cfg.get("parallel_ok_files", []))
        self.correct = set(cfg.get("correctness_files", []))  # not timed, small inputs
        self.very_big = cfg["very_big_gb"]
        self.by_model = cfg["by_model_files"]
        self.seconds = cfg["seconds"]
        self.worktree, self.big, self.default_gb = worktree, big_gb, default_gb
        self.vram, self.weights = vram_table(worktree), weights_table(worktree)
        self.refs = sorted(self.vram | self.weights, key=len, reverse=True)
        self._timed: dict[str, bool] = {}

    def timed(self, path: str) -> bool:
        """The file is serial: listed, or its source uses timing / memory-measuring APIs (unless parallel-ok)."""
        if path not in self._timed:
            f = self.worktree / path
            self._timed[path] = path in self.serial or (
                path not in self.parallel_ok and f.exists() and bool(TIMED.search(f.read_text()))
            )
        return self._timed[path]

    def gb(self, nodeid: str) -> float | None:
        """VRAM estimate (GB) of a test: the peak of the ref it names, else None."""
        ref = next((r for r in self.refs if r in nodeid), None)
        return self.vram[ref][nodeid.split("::", 1)[0] not in self.correct] if ref in self.vram else None

    def serial_reason(self, nodeid: str) -> str | None:
        """Why the test runs alone (`timed`, `big N GB`), None for the parallel lane."""
        path = nodeid.split("::", 1)[0]
        if self.timed(path):
            return "timed"
        if path in self.correct:
            g, limit = next((self.weights.get(r) for r in self.refs if r in nodeid), None), self.very_big
        else:
            g, limit = self.gb(nodeid), self.big
        return f"big {g:.1f} GB" if g is not None and g > limit else None

    def est(self, nodeid: str) -> float:
        """VRAM estimate used for packing (the default for a test without one)."""
        g = self.gb(nodeid)
        return g if g is not None else self.default_gb


def seconds(test: str, cls: Classes, store: Store) -> float:
    """Estimated seconds of a test: what it took the last time, else its file's `[seconds]`."""
    return store.seconds(test) or cls.seconds.get(test.split("::", 1)[0], DEFAULT_SEC)


def make_units(ids: list[str], cls: Classes, tree: Tree, store: Store, chunk_sec: float) -> list[dict]:
    """Units = one pytest process each, of about `chunk_sec` estimated seconds; the timeout follows from the estimate.

    A unit holds tests of one file. Those of `by_model_files` are put together by model instead: the tests of a model
    stay in one process, and the models of a family next to each other.
    """
    groups: dict[str, dict[str, list[str]]] = {}  # unit name -> tests that stay together
    for i in ids:
        path, ref = i.split("::", 1)[0], tree.ref(i)
        if path in cls.by_model and ref is not None:
            groups.setdefault("models", {}).setdefault(f"{tree.family[ref]} {ref}", []).append(i)
        else:
            groups.setdefault(path, {})[i] = [i]
    units: list[dict] = []
    for name, together in groups.items():
        parts: list[list[str]] = []
        filled = chunk_sec
        for _, tests in sorted(together.items()) if name == "models" else together.items():
            tests.sort(key=lambda i: cls.by_model.index(i.split("::", 1)[0]) if name == "models" else 0)
            est = sum(seconds(i, cls, store) for i in tests)
            if filled + est > chunk_sec:
                parts.append([])
                filled = 0.0
            parts[-1] += tests
            filled += est
        for k, part in enumerate(parts):
            est = sum(seconds(i, cls, store) for i in part)
            units.append(
                {
                    "name": f"{name}#{k}",
                    "ids": part,
                    "gb": max(cls.est(i) for i in part),
                    "timeout": int(min(MAX_TIMEOUT, max(UNIT_TIMEOUT, 3 * est))),
                    "est": round(est),
                }
            )
    return units


def run_unit(unit: dict, python: list[str], outdir: Path, tmp: Path, threads: int) -> dict:
    """Run one pytest process: its result per test, and what the passed ones loaded (`FF_TEST_FILES`) and took."""
    env = {**os.environ, "TMPDIR": str(tmp), "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = outdir / (re.sub(r"\W+", "_", unit["name"]) + ".txt")
    files, timings = log.with_suffix(".files"), log.with_suffix(".sec")
    for f in (files, timings):  # both are appended to: a rerun of the unit starts new ones
        f.unlink(missing_ok=True)
    env |= {"FF_TEST_FILES": str(files), "FF_TEST_TIMINGS": str(timings)}
    with log.open("w") as fh:
        p = subprocess.Popen(
            pytest_cmd(python, ["-v", "-rfE", "--tb=short", *unit["ids"]]),
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            rc = p.wait(unit.get("timeout", UNIT_TIMEOUT))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            rc = TIMEOUT_RC
    res: dict[str, str] = {}
    for line in log.read_text(errors="replace").splitlines():
        m = RESULT.match(line)
        if m:
            res[m.group(1)] = m.group(2)
    for i in unit["ids"]:
        res.setdefault(i, "TIMEOUT" if rc == TIMEOUT_RC else "ERROR")  # no result line: timed out / crashed
    shutil.rmtree(tmp, ignore_errors=True)
    return {"name": unit["name"], "rc": rc, "wall": round(time.time() - t0, 1), "res": res, "log": str(log)}


def _json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def keep_passes(result: dict, tree: Tree, state: str, store: Store) -> None:
    """Store the unit's passes, unless the worktree was edited since the run started (`state`)."""
    log = Path(result["log"])
    if tree.state() != state:
        print("the worktree changed during the run: passes are not kept", flush=True)
        return
    sec: dict[str, float] = {}
    for row in _json_lines(log.with_suffix(".sec")):
        sec[row["id"]] = sec.get(row["id"], 0.0) + row["sec"]
    for row in _json_lines(log.with_suffix(".files")):
        test = row["id"]
        if result["res"].get(test) == "PASSED":
            modules = tree.used(test, row["before"], row["after"])
            store.add(tree, test, modules, round(sec.get(test, 0.0), 2))
    for test, status in result["res"].items():
        if status in ("FAILED", "ERROR"):
            store.drop(test)


def cgroup_mem_gb() -> float:
    try:
        cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[1].strip().lstrip("/")
        stat = dict(ln.split() for ln in (cg / "memory.stat").read_text().splitlines())
        return (int(stat["anon"]) + int(stat.get("shmem", 0))) / 2**30  # file cache is reclaimable, not counted
    except (OSError, IndexError, ValueError):
        return 0.0


def vram_used_gb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        )
        return int(out.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0.0


def group_main(spec_path: str) -> None:
    """Runs inside the lock: start units from the queue until the soft deadline, workers at once."""
    spec = json.loads(Path(spec_path).read_text())
    outdir, tmpbase = Path(spec["outdir"]), Path(spec["tmp"])
    tree, store = Tree(Path.cwd()), Store(Path(spec["store"]), spec["env"], spec["commit"])
    deadline = time.time() + spec["group_sec"]
    queue, running, peak = list(spec["units"]), {}, {"ram": 0.0, "vram": 0.0, "workers": 0}
    n, threads = spec["workers"], max(1, (os.cpu_count() or 16) // spec["workers"])
    free_slots = list(range(n))
    with cf.ThreadPoolExecutor(n) as ex, Path(spec["result"]).open("a") as out:
        while queue or running:
            peak["ram"] = max(peak["ram"], cgroup_mem_gb())
            peak["vram"] = max(peak["vram"], vram_used_gb())
            peak["workers"] = max(peak["workers"], len(running))
            for f in [f for f in running if f.done()]:
                r = f.result()
                free_slots.append(running.pop(f)[1])
                keep_passes(r, tree, spec["state"], store)
                out.write(json.dumps(r) + "\n")
                out.flush()
            if queue and time.time() < deadline and free_slots:
                u = queue[0]
                used = sum(v[0]["gb"] for v in running.values())
                ok = not running or (
                    used + u["gb"] <= spec["vram_gb"]
                    and vram_used_gb() + u["gb"] <= spec["vram_gb"] + 1
                    and cgroup_mem_gb() < spec["ram_gb"]
                )
                if ok:
                    queue.pop(0)
                    s = free_slots.pop(0)
                    running[ex.submit(run_unit, u, spec["python"], outdir, tmpbase / f"w{s}", threads)] = (u, s)
                    continue
            elif not running:
                break  # deadline passed, nothing running: rest stays pending
            time.sleep(1.0)
        out.write(json.dumps({"peak": peak}) + "\n")


def collect(python: list[str], paths: list[str]) -> list[str]:
    cmd = pytest_cmd(python, ["--collect-only", "-q", *paths])
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)  # the ids are the check
    ids = [ln.strip() for ln in p.stdout.splitlines() if "::" in ln and not ln.startswith(" ")]
    if not ids or p.returncode:
        sys.exit(f"collect failed:\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return ids


def run_phase(  # noqa: PLR0913, PLR0917 - one phase: its units, lane width, the CLI settings and its output places
    name: str, units: list[dict], workers: int, a: argparse.Namespace, log: TextIO, outroot: Path, tmp: Path
) -> dict[str, str]:
    """Run `units` in lock groups until all finished or `MAX_STALLS` groups in a row finished none; status per id."""
    results: dict[str, str] = {}
    pending, stalls, k = list(units), 0, 0
    peaks = {"ram": 0.0, "vram": 0.0, "workers": 0}
    while pending:
        k += 1
        spec_f, res_f = outroot / f"{name}{k}.json", outroot / f"{name}{k}.jsonl"
        spec = {
            "units": pending,
            "workers": workers,
            "group_sec": a.group_sec,
            "vram_gb": a.vram_gb,
            "ram_gb": a.ram_gb,
            "outdir": str(outroot),
            "tmp": str(tmp),
            "result": str(res_f),
            "python": a.python,
            "store": str(a.store),
            "state": a.state,
            "env": a.env,
            "commit": a.commit,
        }
        spec_f.write_text(json.dumps(spec))
        t0 = time.time()
        cmd = [
            *([] if a.no_lock else shlex.split(a.lock)),
            "timeout",
            str(a.group_sec + max([u.get("timeout", UNIT_TIMEOUT) for u in pending] + [UNIT_TIMEOUT]) + 60),
            sys.executable,
            __file__,
            "_group",
            str(spec_f),
        ]
        subprocess.run(cmd, check=False)
        done: set[str] = set()
        if res_f.exists():
            for line in res_f.read_text().splitlines():
                r = json.loads(line)
                if "peak" in r:
                    for key, v in r["peak"].items():
                        peaks[key] = max(peaks[key], v)
                    continue
                done.add(r["name"])
                results.update(r["res"])
                log.writelines(f"{s} {i}\n" for i, s in r["res"].items())
                bad = [i for i, s in r["res"].items() if s in ("FAILED", "ERROR", "TIMEOUT")]
                log.write(
                    f"-- {name} unit {r['name']} rc={r['rc']} wall={r['wall']}s tests={len(r['res'])} "
                    f"bad={len(bad)} out={r['log']}\n"
                )
                log.flush()
        stalls = 0 if done else stalls + 1
        pending = [u for u in pending if u["name"] not in done]
        log.write(
            f"-- {name} group {k}: {len(done)} units done, {len(pending)} pending, {time.time() - t0:.0f}s, "
            f"peaks {peaks}\n"
        )
        log.flush()
        if stalls >= MAX_STALLS:
            log.write(f"-- {name}: no progress in {MAX_STALLS} groups, giving up on {len(pending)} units\n")
            for u in pending:
                for i in u["ids"]:
                    log.write(f"ERROR {i}\n")
                    results[i] = "ERROR"
            break
    return results


def split_serial(todo: list[str], cls: Classes) -> tuple[list[str], list[str], dict[str, int]]:
    """`(serial, parallel, count per serial reason)` of the ids to run."""
    ser, par = [], []
    why: dict[str, int] = {}
    for i in todo:
        r = cls.serial_reason(i)
        (ser if r else par).append(i)
        if r:
            why[r.split()[0]] = why.get(r.split()[0], 0) + 1
    return ser, par, why


def run_tests(  # noqa: PLR0913, PLR0917 - the selection, its classification and the CLI settings
    a: argparse.Namespace, ids: list[str], cls: Classes, tree: Tree, log: TextIO, folder: Path
) -> dict[str, str]:
    """The three phases (parallel, serial, rerun of parallel failures and timeouts); status per id."""
    out, tmp = folder / "out", folder / "tmp"
    out.mkdir(parents=True)
    ser, par, why = split_serial(ids, cls)
    log.write(f"== {len(ids)} tests: {len(par)} parallel in {a.workers} processes, {len(ser)} alone {why}\n")

    def units(tests: list[str]) -> list[dict]:
        return make_units(tests, cls, tree, Store(a.store, a.env), a.chunk_sec)

    results = run_phase("parallel", units(par), a.workers, a, log, out, tmp)
    shared = {i for i, s in results.items() if s in ("FAILED", "ERROR")}
    results |= run_phase("serial", units(ser), 1, a, log, out, tmp)
    again = [i for i, s in results.items() if s == "TIMEOUT" or i in shared]
    if again:
        log.write(f"== rerun {len(again)} tests alone (parallel failures and timeouts)\n")
        alone = run_phase("rerun", units(again), 1, a, log, out, tmp)
        log.writelines(
            f"DIFF-PASSED {i}  (failed in parallel, passes alone)\n" for i in shared if alone.get(i) == "PASSED"
        )
        results |= alone
    shutil.rmtree(tmp, ignore_errors=True)
    return results


def run_suite(  # noqa: PLR0913, PLR0917 - the CLI settings, the classification and the selection
    a: argparse.Namespace, cls: Classes, tree: Tree, todo: list[str], kept: list[str], sample: list[str]
) -> bool:
    """Run `todo` and the `sample` of the `kept` passes into `a.log`; whether every test has passed or was skipped."""
    stamp, t0 = time.strftime("%Y%m%d_%H%M%S"), time.time()
    base = Path(os.environ.get("FF_SUITE_TMP", Path.home() / ".cache/ff_gpu_suite")) / f"run_{stamp}"
    with Path(a.log).open("a") as log:
        log.write(f"== gpu_suite {stamp} worktree={tree.root} commit={a.commit} env={a.env}\n")
        log.writelines(f"KEPT {i}\n" for i in kept if i not in sample)
        results = run_tests(a, [*todo, *sample], cls, tree, log, base / "1")
        wrong = [i for i in sample if results[i] not in ("PASSED", "SKIPPED")]
        if wrong:
            kept = [i for i in kept if i not in sample]
            log.write(f"== kept passes that fail now: {wrong}. None is trusted, {len(kept)} more tests run\n")
            results |= run_tests(a, kept, cls, tree, log, base / "2")
        bad = sorted(i for i, s in results.items() if s not in ("PASSED", "SKIPPED"))
        tally = {s: list(results.values()).count(s) for s in sorted(set(results.values()))}
        unused = 0 if wrong else len(kept) - len(sample)
        log.writelines(f"BAD {results[i]} {i}\n" for i in bad)
        log.write(
            f"== done wall={time.time() - t0:.0f}s run={tally} kept={unused} (passed earlier with the same files), "
            f"{len(sample) - len(wrong)} of {len(sample)} kept passes confirmed: {'FAILED' if bad else 'OK'}\n"
        )
    print(f"{'FAILED' if bad else 'OK'}, see {a.log}")
    return not bad


def main() -> int:
    """CLI; `_group SPEC` is the internal entry of one lock group."""
    if sys.argv[1:2] == ["_group"] and sys.argv[2:]:
        group_main(sys.argv[2])
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worktree", default=".")
    ap.add_argument("--log", required=True)
    ap.add_argument("--store", type=Path, default=Path.home() / ".cache/ff_gpu_suite/passed.jsonl", help="kept passes")
    ap.add_argument("--fresh", action="store_true", help="run every test, also those with a kept pass")
    ap.add_argument("--sample", type=float, default=3.0, help="percent of the kept passes that run again")
    ap.add_argument("--python", default="uv run --quiet --group vision python", help="interpreter the tests run with")
    ap.add_argument("--workers", type=int, default=2, help="parallel pytest processes in the small-test phase")
    ap.add_argument("--vram-gb", type=float, default=12.0, help="VRAM budget across the parallel lane")
    ap.add_argument("--ram-gb", type=float, default=10.0, help="do not start a unit while the cgroup uses more")
    ap.add_argument("--big-gb", type=float, default=3.0, help="refs above this peak VRAM are serial")
    ap.add_argument("--default-gb", type=float, default=2.0, help="VRAM estimate for a test without a measured ref")
    ap.add_argument("--group-sec", type=int, default=1600, help="seconds a lock group keeps starting units")
    ap.add_argument("--chunk-sec", type=float, default=150.0, help="target estimated seconds per pytest process")
    ap.add_argument("--lock", default=os.environ.get("FF_GPU_LOCK", ""), help="GPU lock command each group runs under")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--only", default="", help="regex on node ids to run")
    ap.add_argument("--dry-run", action="store_true", help="collect, classify, print counts and the estimated time")
    ap.add_argument("paths", nargs="*", default=["tests"])
    a = ap.parse_args()
    if not (a.lock or a.no_lock):
        ap.error("pass --lock (or set FF_GPU_LOCK), or --no-lock")
    a.log, a.store, a.python = Path(a.log).resolve(), a.store.resolve(), shlex.split(a.python)
    os.chdir(a.worktree)
    git = ["git", "describe", "--always", "--dirty", "--exclude=*"]
    a.commit = subprocess.run(git, capture_output=True, text=True, check=False).stdout.strip()  # only logged
    a.env = environment(a.python)
    tree, store = Tree(Path.cwd()), Store(a.store, a.env)
    a.state = tree.state()
    cls = Classes(tree.root, a.big_gb, a.default_gb)
    ids = [i for i in collect(a.python, a.paths) if re.search(a.only, i)]
    kept = [] if a.fresh else [i for i in ids if store.holds(tree, i)]
    sample = random.sample(kept, math.ceil(len(kept) * a.sample / 100))
    todo = sorted(set(ids) - set(kept), key=ids.index)
    ser, par, why = split_serial([*todo, *sample], cls)
    alone, shared = (sum(seconds(i, cls, store) for i in x) for x in (ser, par))
    minutes = (alone + shared / a.workers) / 60
    print(
        f"{len(ids)} tests, {len(todo)} to run, {len(kept)} passed with the same files ({len(sample)} run again)",
        f"{len(par)} parallel, {len(ser)} alone {why}; about {minutes:.0f} min of GPU time",
        sep="\n",
        flush=True,
    )
    return 0 if a.dry_run or run_suite(a, cls, tree, todo, kept, sample) else 1


if __name__ == "__main__":
    sys.exit(main())
