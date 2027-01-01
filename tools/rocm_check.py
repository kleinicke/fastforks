"""Are the kernels right on this AMD GPU? Every model, a few calls against its golden, nothing timed.

    python tools/rocm_check.py                     # every model without gated weights
    python tools/rocm_check.py resnet18.tv_in1k raft-small
    python tools/rocm_check.py --cover             # the few models that load every kernel library between them
    python tools/rocm_check.py --list              # no GPU: how many models and how much to download

For a new kernel build or a new card. tools/rocm_survey.py measures: it starts a process per model and downloads while
the GPU waits. Here one process keeps its GPU context for all models and the downloads run ahead of it, so the network
decides: 640 models are 400 GB. Smallest first; the disk holds at most `--disk` GB of weights. A model that misses with
kernels runs once more in portable mode, which shows whether the kernels are to blame.

Prepare the machine with tools/rocm_survey.py (libraries, device entry), and under WSL2 with its environment. A hang
ends the process there after about 30 s (`hipErrorIllegalAddress`) and can take the card down with it: after `--crashes`
of them the check stops. Gated weights are left out, because no Hugging Face token belongs on a stranger's machine. Name
such a model to check it, with its files already in `--work`/cache/fastforks (made with temporary links, for instance).
Results: `--work`/rows.jsonl; the same command goes on after the last one. Keep them for the next release with
`tools/platform_check.py add amd rows.jsonl`, which says what a release has to check. Windows: docs/OTHER_GPUS.md.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import gc
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import rocm_survey

if TYPE_CHECKING:
    from collections.abc import Iterable

TOOLS = Path(__file__).resolve().parent
CALLS = 5  # the first builds plans; a graph is captured on the 2nd or 4th (`cudnn_hacc.CAPTURE_AFTER`), the 5th replays
ANSWER_S = 240  # a model that says nothing for so long hangs
LOADERS = 4
FATAL = ("hipError", "HSA_")  # after one of these the process has no usable GPU context


@dataclass(frozen=True)
class Job:
    """A model: its name for downloads, the ref of its golden, and its weight files (SHA-256 to GB)."""

    name: str
    ref: str
    files: dict[str, float]

    @property
    def gb(self) -> float:
        """The size of all its files."""
        return sum(self.files.values())


@dataclass
class Room:
    """GB of weights that may lie on the disk at once."""

    limit: float
    held: float = 0.0
    changed: threading.Condition = field(default_factory=threading.Condition)

    def take(self, gb: float) -> None:
        """Wait until `gb` more fit."""
        with self.changed:  # a model above the limit runs alone
            self.changed.wait_for(lambda: self.held <= 0 or self.held + gb <= self.limit)
            self.held += gb

    def give(self, gb: float) -> None:
        """Those `gb` are deleted."""
        with self.changed:
            self.held = max(0.0, self.held - gb)
            self.changed.notify_all()


def _commit() -> str:
    git = ["git", "-C", str(rocm_survey.ROOT), "rev-parse", "--short=12", "HEAD"]
    try:
        return subprocess.run(git, capture_output=True, text=True, check=False).stdout.strip()
    except FileNotFoundError:  # a PC without git, the code from a zip file: fill it in before `platform_check.py add`
        return ""


def check(tg: Any, ref: str, mode: str) -> dict[str, Any]:  # noqa: ANN401 - the tests/test_golden.py module
    """`CALLS` calls of `ref` against its golden, with the limits of the golden tests."""
    from fastforks._core import kernels  # noqa: PLC0415

    want = tg.golden(ref)
    model = tg.API[tg.TASK[ref]].load(ref, mode=mode, device="cuda", **tg.options(ref, want))
    kernels.reset_fallbacks()
    calls = [tg.forward(model, ref, want) for _ in range(CALLS)]
    err = tg.gpu_parity(ref, mode, want, [out for out, _ in calls], calls[-1][1])
    used = {"commit": _commit(), "kernels": sorted(calls[-1][1].kernels)}  # tools/platform_check.py reads them
    return {"ok": True, "mean": round(float(err.mean()), 6), **used}


def worker() -> int:
    """Answer each line `ref mode` with a JSON row; exit status 3 if the GPU is lost."""
    import torch  # noqa: PLC0415

    import merge_check  # noqa: PLC0415

    tg = merge_check._test_golden()  # noqa: SLF001 - the golden tests as a module, as the survey uses them
    answers = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # whatever a library prints
    for line in sys.stdin:
        ref, mode = line.split()
        begin, lost = time.perf_counter(), False
        try:
            row = check(tg, ref, mode)
        except BaseException as e:  # noqa: BLE001 - also pytest's `Failed` and `Skipped`; recorded
            text = " ".join(f"{type(e).__name__}: {e}".split())
            row, lost = {"ok": False, "error": text[:500]}, any(s in text for s in FATAL)
        gc.collect()
        if not lost:
            torch.cuda.empty_cache()
        row = {"ref": ref, "mode": mode, **row, "s": round(time.perf_counter() - begin, 1), "lost": lost}
        print(json.dumps(row), file=answers, flush=True)
        if lost:
            os._exit(3)  # the driver would wait for the hung launch
    return 0


class Worker:
    """The process that runs the models; started again after a crash."""

    def __init__(self, env: dict[str, str], log: Path) -> None:
        """`env`: its environment; `log`: where its stderr goes."""
        self.env, self.log = env, log
        self.process: subprocess.Popen[str] | None = None
        self.answers: queue.Queue[str | None] = queue.Queue()

    def close(self) -> None:
        """End the process: at the end of its input, else by force."""
        if self.process is None or self.process.stdin is None:
            return
        with contextlib.suppress(BrokenPipeError):
            self.process.stdin.close()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process = None

    def _start(self) -> subprocess.Popen[str]:
        self.close()
        with self.log.open("a", encoding="utf-8") as log:
            p = subprocess.Popen(
                [sys.executable, __file__, "--worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf-8",
                env=self.env,
            )
        self.process, self.answers = p, queue.Queue()
        threading.Thread(target=_forward, args=(p.stdout, self.answers), daemon=True).start()
        return p

    def ask(self, ref: str, mode: str) -> dict[str, Any]:
        """The row of `ref`; `lost` if the process died or hangs."""
        p = self.process if self.process and self.process.poll() is None else self._start()
        assert p.stdin is not None  # noqa: S101 - a pipe, see _start
        print(ref, mode, file=p.stdin, flush=True)
        try:
            line = self.answers.get(timeout=ANSWER_S)
        except queue.Empty:
            p.kill()
            line = None
        if line is not None:
            return json.loads(line)
        why = f"no answer: the process ended with {p.wait()} (after {ANSWER_S} s at the latest), see {self.log}"
        return {"ref": ref, "mode": mode, "ok": False, "lost": True, "error": why}


def _forward(lines: IO[str], answers: queue.Queue[str | None]) -> None:
    with lines:
        for line in lines:
            answers.put(line)
    answers.put(None)


def jobs(refs: list[str]) -> list[Job]:
    """The models with kernels and a golden, smallest first; those with gated weights only if `refs` names them."""
    import goldens  # noqa: PLC0415
    from fastforks._core import registry  # noqa: PLC0415

    out, known = [], set()
    for task in registry.TASKS:
        for family in goldens.load_all([task]).values():
            for ref, entry in family["refs"].items():
                card, variant = registry.resolve(task, ref)
                name = ref.partition("@")[0]
                known |= {ref, name}
                wanted = {ref, name} & set(refs) if refs else not entry.get("gated")
                if "kernels" in card.modes and wanted:
                    out.append(Job(name, ref, {w.sha256: (w.size or 0) / 1e9 for w in variant.weights}))
    if unknown := set(refs) - known:
        msg = f"no golden of {', '.join(sorted(unknown))}"
        raise SystemExit(msg)
    return sorted(out, key=lambda j: (j.gb, j.ref))


def cover(todo: list[Job]) -> list[Job]:
    """The smallest models of `todo` (smallest first) that load every kernel library which any of them loads."""
    from fastforks._core import registry  # noqa: PLC0415

    libs = {j.ref: set(registry.resolve_any(j.ref)[0].cuda_kernel_libs((11, 0))) for j in todo}  # (11, 0): AMD
    have: set[str] = set()
    out = []
    for job in todo:
        if libs[job.ref] - have:
            out.append(job)
            have |= libs[job.ref]
    for job in reversed(out):  # a large model often loads all that a smaller one was taken for, or the other way round
        rest = [j for j in out if j is not job]
        if have == set().union(*(libs[j.ref] for j in rest)):
            out = rest
    return out


def fetch(job: Job, golden: Path, env: dict[str, str]) -> str:
    """Golden and weights of `job` into the cache; why it failed, or an empty text."""
    why = ""
    for _ in range(2):  # a stranger's connection
        try:
            rocm_survey._fetch_golden(job.ref, golden)  # noqa: SLF001
            cmd = [sys.executable, "-m", "fastforks", "download", job.name]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600, check=False)
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
            why = f"{type(e).__name__}: {e}"
        else:
            if p.returncode == 0:
                return ""
            why = " ".join(p.stderr.split())[-300:]
    return f"not downloaded: {why}"


def _load(todo: queue.Queue[Job], ready: queue.Queue[tuple[Job, str]], room: Room, golden: Path, env: Any) -> None:  # noqa: ANN401
    while True:
        try:
            job = todo.get_nowait()
        except queue.Empty:
            return
        room.take(job.gb)
        ready.put((job, fetch(job, golden, env)))


def summary(rows: list[dict[str, Any]]) -> str:
    """Counts, then one line per model that missed with kernels, with what portable mode did."""
    last = {(r["ref"], r["mode"]): r for r in rows}
    kernels = {ref: r for (ref, mode), r in last.items() if mode == "kernels"}
    lines = [f"{sum(r['ok'] for r in kernels.values())} of {len(kernels)} models match their golden with kernels"]
    for ref, row in sorted(kernels.items()):
        if not row["ok"]:
            portable = last.get((ref, "portable"))
            state = "not run" if portable is None else "right" if portable["ok"] else "misses too"
            lines.append(f"  {ref}: {row['error'][:200]} (portable: {state})")
    return "\n".join(lines)


def environment(cache: Path, golden: Path) -> dict[str, str]:
    """The variables of the downloads and of the worker."""
    folders = {"FASTFORKS_CACHE": "fastforks", "HF_HOME": "hf", "TORCH_HOME": "torch"}
    own = {name: str(cache / folder) for name, folder in folders.items()}
    own |= {"FASTFORKS_GOLDEN_PATH": str(golden), "FASTFORKS_NONCOMMERCIAL": "1"}
    if sys.platform == "win32":  # where the kernels are off on RDNA 4 until this check has passed
        own |= {"FASTFORKS_AMD_WINDOWS": "1", "PAL_DISABLE_SDMA": "1", "PYTHONUTF8": "1"}  # `_core.amd_runtime`
    return rocm_survey.wsl_env() | os.environ | own


def _drop(files: Iterable[str], uses: dict[str, int], cache: Path) -> None:
    """Delete the weight files that no other model needs."""
    for sha in files:
        uses[sha] -= 1
        if not uses[sha]:
            (cache / "fastforks" / "blobs" / "sha256" / sha[:2] / sha).unlink(missing_ok=True)


def run(todo: list[Job], a: argparse.Namespace) -> int:
    """Check `todo`; 1 if a model missed or the check stopped early."""
    cache, golden, path = a.work / "cache", a.work / "golden", a.work / "rows.jsonl"
    for folder in (cache, golden):
        folder.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    done = {r["ref"] for r in rows if r["ok"] or "not downloaded" not in r["error"]}
    todo = [j for j in todo if j.ref not in done]
    env = environment(cache, golden)
    uses = collections.Counter(sha for job in todo for sha in job.files)  # models that still need a file
    waiting: queue.Queue[Job] = queue.Queue()
    ready: queue.Queue[tuple[Job, str]] = queue.Queue()
    for job in todo:
        waiting.put(job)
    room, gpu, lost = Room(a.disk), Worker(env, a.work / "worker.log"), 0
    for _ in range(LOADERS):
        threading.Thread(target=_load, args=(waiting, ready, room, golden, env), daemon=True).start()
    with path.open("a", encoding="utf-8") as out:
        for n in range(1, len(todo) + 1):
            job, why = ready.get()
            new = [
                {"ref": job.ref, "mode": "kernels", "ok": False, "error": why} if why else gpu.ask(job.ref, "kernels")
            ]
            if not why and not new[0]["ok"] and not new[0]["lost"]:
                new.append(gpu.ask(job.ref, "portable"))
            for row in new:
                rows.append(row)
                print(json.dumps(row), file=out, flush=True)
                state = "ok  " if row["ok"] else "MISS"
                print(f"[{n}/{len(todo)}] {state} {row['ref']} {row['mode']} {row.get('error', '')[:200]}", flush=True)
            _drop(job.files, uses, cache)
            room.give(job.gb)
            lost += sum(bool(row.get("lost")) for row in new)
            if lost >= a.crashes:
                print(f"stopped after {lost} hangs or crashes: the card may not survive more", flush=True)
                break
    gpu.close()
    print("\n" + summary(rows))
    return int(lost >= a.crashes or any(not r["ok"] for r in rows if r["mode"] == "kernels"))


def main() -> int:
    if sys.argv[1:] == ["--worker"]:
        return worker()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("refs", nargs="*", metavar="REF", help="only these models")
    ap.add_argument("--cover", action="store_true", help="only the smallest models that load every kernel library")
    ap.add_argument("--list", action="store_true", help="print how many models and GB, then stop")
    ap.add_argument("--max-gb", type=float, default=12, help="largest weights of one model (default %(default)s)")
    ap.add_argument("--disk", type=float, default=45, help="GB of weights on the disk at once (default %(default)s)")
    ap.add_argument("--crashes", type=int, default=3, help="stop after so many hangs or crashes (default %(default)s)")
    ap.add_argument("--work", type=Path, default=Path.home() / "ff-check", help="weights, goldens, rows.jsonl")
    a = ap.parse_args()
    a.work = a.work.expanduser().absolute()
    todo = [j for j in jobs(a.refs) if j.gb <= a.max_gb]
    todo = cover(todo) if a.cover else todo
    files = {sha: gb for j in todo for sha, gb in j.files.items()}
    print(f"{len(todo)} models, {len(files)} files, {sum(files.values()):.0f} GB to download", flush=True)
    return 0 if a.list else run(todo, a)


if __name__ == "__main__":
    status = main()
    sys.stdout.flush()
    os._exit(status)  # a loader may still wait for a slow download
