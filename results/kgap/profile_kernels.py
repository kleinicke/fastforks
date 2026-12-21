"""Kernel-level CUDA profile of one fastforks model call (portable / kernels / compile), for kernels-vs-compile gaps.

    python results/kgap/profile_kernels.py TASK REF HxW MODE [--top N] [--out rows.jsonl]

Warm wall time (median of 15 synchronised calls after 5 warm-ups) on the speed-check bench input, then a torch profiler
trace of 10 calls: the summed CUDA kernel time per call and the kernel list sorted by time (per call). Run it in a
capped unit under the GPU lock.
"""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import time

import torch

from fastforks._core.bench import BenchSize, bench_inputs


def main() -> None:
    """Profile one (ref, mode)."""
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("ref")
    p.add_argument("size")
    p.add_argument("mode")
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--out", default="")
    a = p.parse_args()
    h, w = (int(v) for v in a.size.split("x"))
    task = importlib.import_module(f"fastforks.{a.task}")
    m = task.load(a.ref, mode="portable" if a.mode == "compile" else a.mode, device="cuda")
    if a.mode == "compile":
        m.compile()
    args, kw = bench_inputs(m, BenchSize(h, w, 8))

    def call() -> None:
        with torch.inference_mode():
            m(*args, **kw)

    for _ in range(5):
        call()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(15):
        t = time.perf_counter()
        call()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1e3)
    ms = statistics.median(times)
    peak = torch.cuda.max_memory_allocated() / 2**20
    n = 10
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            call()
        torch.cuda.synchronize()
    kernels: dict[str, list[float]] = {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            k = kernels.setdefault(e.name[:110], [0, 0.0])
            k[0] += 1
            k[1] += e.device_time / 1e3
    total = sum(v[1] for v in kernels.values()) / n
    count = sum(v[0] for v in kernels.values()) / n
    rows = sorted(kernels.items(), key=lambda kv: -kv[1][1])
    print(
        f"{a.ref} {a.size} {a.mode}: wall {ms:.3f} ms, CUDA kernels {total:.3f} ms/call, {count:.0f} kernels/call, "
        f"peak alloc {peak:.0f} MiB"
    )
    for name, (c, t) in rows[: a.top]:
        print(f"  {t / n:7.3f} ms  x{c / n:5.1f}  {name}")
    if a.out:
        row = {
            "ref": a.ref,
            "input": a.size,
            "mode": a.mode,
            "wall_ms": round(ms, 3),
            "cuda_ms": round(total, 3),
            "kernels_per_call": round(count, 1),
            "peak_alloc_mb": round(peak),
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "date": time.strftime("%Y-%m-%d"),
            "top": [[name, round(t / n, 4), round(c / n, 1)] for name, (c, t) in rows[: a.top]],
        }
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
