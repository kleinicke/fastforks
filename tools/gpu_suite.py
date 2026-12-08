#!/usr/bin/env python3
"""GPU test suite runner: small GPU tests in parallel, big / timed tests alone, resumable, one lock holder.

    systemd-run --user --unit=gpusuite -p MemoryMax=20G --working-directory=<worktree> \
        python3 <repo>/tools/gpu_suite.py --worktree <worktree> --log runs/x/gpu_suite.log [--skip-done old.log]

Phases (see docs/dev_log.md "GPU suite runner"):
  1. parallel: tests that are small (< `big_gb` VRAM) and not timed run in `--workers` pytest processes at once
     (VRAM budget `--vram-gb`, RAM guard `--ram-gb` read from the unit's cgroup, OMP threads = cores / workers).
  2. serial: big-model and timed / measured tests, one pytest process at a time, alone on the GPU.
  3. rerun: every test that failed in phase 1 is rerun alone (phase 2 style); a pass there is logged as DIFF.
Classification is data: `tools/gpu_suite_classes.toml` (timed files, parallel-ok overrides, per-file chunk size) plus
per-ref VRAM from `docs/data/*.jsonl` (peak_reserved_mb). A file whose source uses timing / memory-measuring APIs is
serial by default. Every lock group (`shared/bin/gpulock`) starts units for `--group-sec` seconds, then ends.
The log has one named line per test (`PASSED|FAILED|ERROR|SKIPPED <nodeid>`); `--skip-done LOG` (repeatable) skips ids
whose last status there is PASSED/SKIPPED, and a bare file path line skips that whole file.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = "/home/florian/projects/shared/bin/gpulock"
RESULT = re.compile(r"^(\S+::\S.*?) (PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b.*\[\s*\d+%\]\s*$")
TIMED = re.compile(
    r"perf_counter|time\.time\(\)|monotonic|max_memory_|memory_reserved|mem_get_info|nvidia-smi|CUDAGraph|"
    r"cuda\.Event|ru_maxrss|VmRSS|reset_peak"
)
UNIT_TIMEOUT = 420


def pytest_cmd(args: list[str]) -> list[str]:
    return ["uv", "run", "--quiet", "--group", "vision", "pytest", "-v", "-rfE", "--tb=short", "-p", "no:cacheprovider",
            "--slow", "-m", "gpu", *args]


def vram_table(worktree: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for f in (worktree / "docs/data").glob("*.jsonl"):
        for line in f.open():
            if "peak_reserved_mb" not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("ref") and row.get("peak_reserved_mb"):
                out[row["ref"]] = max(out.get(row["ref"], 0.0), row["peak_reserved_mb"] / 1024)
    return out


class Classes:
    def __init__(self, worktree: Path, big_gb: float, default_gb: float):
        cfg = tomllib.loads((HERE / "gpu_suite_classes.toml").read_text())
        self.serial = set(cfg.get("serial_files", []))
        self.parallel_ok = set(cfg.get("parallel_ok_files", []))
        self.chunk = cfg.get("chunk", {})
        self.correct = set(cfg.get("correctness_files", []))  # not timed: big refs share the GPU, estimate capped
        self.cap_gb = cfg.get("correctness_cap_gb", 4.0)
        self.file_gb = cfg.get("file_vram_gb", {})  # per-file VRAM estimate; replaces the per-ref table (see toml)
        self.worktree, self.big, self.default_gb = worktree, big_gb, default_gb
        self.vram = vram_table(worktree)
        self.refs = sorted(self.vram, key=len, reverse=True)
        self._timed: dict[str, bool] = {}

    def timed(self, path: str) -> bool:
        if path not in self._timed:
            f = self.worktree / path
            self._timed[path] = path in self.serial or (path not in self.parallel_ok and f.exists() and bool(TIMED.search(f.read_text())))
        return self._timed[path]

    def gb(self, nodeid: str) -> float | None:
        if nodeid.split("::")[0] in self.file_gb:
            return self.file_gb[nodeid.split("::")[0]]
        hits = [self.vram[r] for r in self.refs if r in nodeid]
        if hits and nodeid.split("::")[0] in self.correct:
            return min(max(hits), self.cap_gb)
        return max(hits) if hits else None

    def serial_reason(self, nodeid: str) -> str | None:
        path = nodeid.split("::")[0]
        if self.timed(path):
            return "timed"
        g = self.gb(nodeid)
        if path in self.correct:
            return None
        return f"big {g:.1f} GB" if g is not None and g > self.big else None

    def est(self, nodeid: str) -> float:
        g = self.gb(nodeid)
        return g if g is not None else self.default_gb


def make_units(ids: list[str], cls: Classes, serial: bool) -> list[dict]:
    """Units = one pytest process: ids of one file (golden: blocks of 5 refs), chunked."""
    by_file: dict[str, list[str]] = {}
    for i in ids:
        by_file.setdefault(i.split("::")[0], []).append(i)
    units = []
    for path, group in by_file.items():
        size = cls.chunk.get(path, 10 if serial else (10 if path.endswith("test_golden.py") else 60))
        for k in range(0, len(group), size):
            part = group[k : k + size]
            units.append({"name": f"{path}#{k // size}", "ids": part, "gb": max(cls.est(i) for i in part)})
    return units


def run_unit(unit: dict, outdir: Path, tmp: Path, threads: int) -> dict:
    env = {**os.environ, "TMPDIR": str(tmp), "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = outdir / (re.sub(r"\W+", "_", unit["name"]) + ".txt")
    with log.open("w") as fh:
        p = subprocess.Popen(pytest_cmd(unit["ids"]), stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            rc = p.wait(UNIT_TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            rc = 124
    res: dict[str, str] = {}
    for line in log.read_text(errors="replace").splitlines():
        m = RESULT.match(line)
        if m:
            res[m.group(1)] = m.group(2)
    for i in unit["ids"]:
        res.setdefault(i, "ERROR")  # no result line (killed / crashed)
    shutil.rmtree(tmp, ignore_errors=True)
    return {"name": unit["name"], "rc": rc, "wall": round(time.time() - t0, 1), "res": res, "log": str(log)}


def cgroup_mem_gb() -> float:
    try:
        cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().split("::")[1].strip().lstrip("/")
        stat = dict(ln.split() for ln in (cg / "memory.stat").read_text().splitlines())
        return (int(stat["anon"]) + int(stat.get("shmem", 0))) / 2**30  # file cache is reclaimable, not counted
    except (OSError, IndexError, ValueError):
        return 0.0


def vram_used_gb() -> float:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return int(out.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0.0


def group_main(spec_path: str) -> None:
    """Runs inside the lock: start units from the queue until the soft deadline, workers at once."""
    spec = json.loads(Path(spec_path).read_text())
    outdir, tmpbase = Path(spec["outdir"]), Path(spec["tmp"])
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
                    running[ex.submit(run_unit, u, outdir, tmpbase / f"w{s}", threads)] = (u, s)
                    continue
            elif not running:
                break  # deadline passed, nothing running: rest stays pending
            time.sleep(1.0)
        out.write(json.dumps({"peak": peak}) + "\n")


def collect(worktree: Path, paths: list[str]) -> list[str]:
    cmd = ["uv", "run", "--quiet", "--group", "vision", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "--slow", "-m", "gpu", *paths]
    p = subprocess.run(cmd, cwd=worktree, capture_output=True, text=True)
    ids = [ln.strip() for ln in p.stdout.splitlines() if "::" in ln and not ln.startswith(" ")]
    if not ids:
        sys.exit(f"collect failed:\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    return ids


def load_done(logs: list[str]) -> tuple[dict[str, str], set[str]]:
    status: dict[str, str] = {}
    files: set[str] = set()
    for lg in logs:
        for line in Path(lg).read_text().splitlines():
            m = re.match(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS|DIFF-PASSED) (\S.*)$", line)
            if m:
                status[m.group(2)] = "PASSED" if m.group(1) == "DIFF-PASSED" else m.group(1)
            elif re.match(r"^tests/\S+\.py$", line.strip()):
                files.add(line.strip())
    return status, files


def run_phase(name: str, units: list[dict], workers: int, a: argparse.Namespace, log, outroot: Path, tmp: Path) -> dict[str, str]:
    results: dict[str, str] = {}
    pending, stalls, k = list(units), 0, 0
    peaks = {"ram": 0.0, "vram": 0.0, "workers": 0}
    while pending:
        k += 1
        spec_f, res_f = outroot / f"{name}{k}.json", outroot / f"{name}{k}.jsonl"
        spec = {"units": pending, "workers": workers, "group_sec": a.group_sec, "vram_gb": a.vram_gb, "ram_gb": a.ram_gb,
                "outdir": str(outroot), "tmp": str(tmp), "result": str(res_f)}
        spec_f.write_text(json.dumps(spec))
        t0 = time.time()
        cmd = [*([] if a.no_lock else [LOCK]), "timeout", str(a.group_sec + UNIT_TIMEOUT + 60), sys.executable, __file__, "_group", str(spec_f)]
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
                for i, s in r["res"].items():
                    log.write(f"{s} {i}\n")
                bad = [i for i, s in r["res"].items() if s in ("FAILED", "ERROR")]
                log.write(f"-- {name} unit {r['name']} rc={r['rc']} wall={r['wall']}s tests={len(r['res'])} bad={len(bad)} out={r['log']}\n")
                log.flush()
        stalls = 0 if done else stalls + 1
        pending = [u for u in pending if u["name"] not in done]
        log.write(f"-- {name} group {k}: {len(done)} units done, {len(pending)} pending, {time.time() - t0:.0f}s, peaks {peaks}\n")
        log.flush()
        if stalls >= 2:
            log.write(f"-- {name}: no progress in 2 groups, giving up on {len(pending)} units\n")
            for u in pending:
                for i in u["ids"]:
                    log.write(f"ERROR {i}\n")
                    results[i] = "ERROR"
            break
    return results


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "_group":
        return group_main(sys.argv[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worktree", default=".")
    ap.add_argument("--log", required=True)
    ap.add_argument("--skip-done", action="append", default=[])
    ap.add_argument("--workers", type=int, default=6, help="parallel pytest processes in the small-test phase")
    ap.add_argument("--vram-gb", type=float, default=11.0, help="VRAM budget across the parallel lane")
    ap.add_argument("--ram-gb", type=float, default=21.0, help="do not start a unit while the cgroup uses more")
    ap.add_argument("--big-gb", type=float, default=3.0, help="refs above this peak VRAM are serial")
    ap.add_argument("--default-gb", type=float, default=2.0, help="VRAM estimate for a test without a measured ref")
    ap.add_argument("--group-sec", type=int, default=240, help="seconds a lock group keeps starting units")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--only", default="", help="regex on node ids to run")
    ap.add_argument("--dry-run", action="store_true", help="collect, classify, print counts")
    ap.add_argument("paths", nargs="*", default=["tests"])
    a = ap.parse_args()
    wt = Path(a.worktree).resolve()
    os.chdir(wt)
    cls = Classes(wt, a.big_gb, a.default_gb)
    ids = collect(wt, a.paths)
    status, files = load_done([a.skip_done] if isinstance(a.skip_done, str) else a.skip_done)
    todo = [i for i in ids if i.split("::")[0] not in files and status.get(i) not in ("PASSED", "SKIPPED") and re.search(a.only, i)]
    ser, par = [], []
    why: dict[str, int] = {}
    for i in todo:
        r = cls.serial_reason(i)
        (ser if r else par).append(i)
        if r:
            why[r.split()[0]] = why.get(r.split()[0], 0) + 1
    print(f"collected {len(ids)}, todo {len(todo)}: parallel {len(par)}, serial {len(ser)} {why}", flush=True)
    if a.dry_run:
        for label, grp in (("serial", ser), ("parallel", par)):
            per: dict[str, int] = {}
            for i in grp:
                per[i.split("::")[0]] = per.get(i.split("::")[0], 0) + 1
            print(label, sorted(per.items(), key=lambda kv: -kv[1])[:14])
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = Path(os.environ.get("FF_SUITE_TMP", Path.home() / ".cache/ff_gpu_suite"))
    outroot, tmp = base / f"run_{stamp}", base / f"tmp_{stamp}"
    outroot.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(a.log, "a") as log:
        log.write(f"== gpu_suite {stamp} worktree={wt} commit={subprocess.getoutput('git rev-parse --short HEAD')} "
                  f"workers={a.workers} parallel={len(par)} serial={len(ser)} ({why})\n")
        par_res = run_phase("parallel", make_units(par, cls, False), a.workers, a, log, outroot, tmp)
        ser_res = run_phase("serial", make_units(ser, cls, True), 1, a, log, outroot, tmp)
        bad = [i for i, s in par_res.items() if s in ("FAILED", "ERROR")]
        diff = 0
        if bad:
            log.write(f"== rerun {len(bad)} parallel failures alone\n")
            rr = run_phase("rerun", make_units(bad, cls, True), 1, a, log, outroot, tmp)
            for i, s in rr.items():
                if s in ("PASSED", "SKIPPED"):
                    diff += 1
                    log.write(f"DIFF-PASSED {i}  (failed in parallel, passes alone)\n")
        allres = {**par_res, **ser_res}
        tally: dict[str, int] = {}
        for s in allres.values():
            tally[s] = tally.get(s, 0) + 1
        log.write(f"== done wall={time.time() - t0:.0f}s tally={tally} parallel_failures_passing_alone={diff}\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"done, see {a.log}")


if __name__ == "__main__":
    main()
