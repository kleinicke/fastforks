"""How many warm-up steps finish before `load(ref)` ends them (default user settings). usage: stepcount.py REF"""

import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import os

if os.environ.get("PRE_TORCH") == "1":
    import torch  # noqa: F401 - a user script that imports torch first
import speed_check as sc
from fastforks._core import model as _model

resolved: list[float] = []
_rd = _model.resolve_device


def _resolve(*a, **k):
    r = _rd(*a, **k)
    resolved.append(round(time.perf_counter() - T0, 3))
    return r


_model.resolve_device = _resolve

from fastforks._core import warmup

done: list[float] = []
_steps = warmup._steps
T0 = time.perf_counter()
imports: list[tuple[float, str]] = []


def _audit(ev, args):
    if ev == "import" and (args[0] in ("torch", "torch.nn", "torch.cuda", "safetensors") or args[0].startswith("fastforks.")) and not any(n == args[0] for _, n in imports):
        imports.append((round(time.perf_counter() - T0, 3), args[0]))


sys.addaudithook(_audit)


def steps(device):
    def wrap(f):
        def g():
            a = time.perf_counter() - T0
            f()
            b = time.perf_counter() - T0
            __import__("torch").cuda.synchronize(device)
            done.append((round(a, 3), round(b, 3), round(time.perf_counter() - T0, 3)))
        return g
    return [wrap(f) for f in _steps(device)]


warmup._steps = steps
_start = warmup.start
started: list[float] = []


def start(device):
    started.append(round(time.perf_counter() - T0, 3))
    _start(device)


warmup.start = start
ref = sys.argv[1]
spec = sc.jobs([ref], ["portable"])[0]
task = importlib.import_module(f"fastforks.{spec['task']}")
t = time.perf_counter()
task.load(ref)
print(json.dumps({"ref": ref, "load_start_s": round(t - T0, 3), "load_s": round(time.perf_counter() - t, 3), "resolved_s": resolved, "start_call_s": started, "imports": imports, "steps_done": len(done),
                  "of": len(_steps(__import__("torch").device("cuda"))), "step_end_s": done}), flush=True)
