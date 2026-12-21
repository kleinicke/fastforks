"""LVFace kernels: eager variants of the network call (wall, host issue time, CUDA time). Capped unit + GPU lock.

python results/kgap2/lvface_alts.py REF [--out rows.jsonl]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import time

import torch
import torch.nn.functional as F

from fastforks import retrieval
from fastforks._core import half
from fastforks.shared.cuda_graphs import graph_request


def bench(fn, n=200):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    walls, issue = [], []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        walls.append((t2 - t0) * 1e3)
        issue.append((t1 - t0) * 1e3)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
    cuda = sum(e.device_time for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA) / 10 / 1e3
    nk = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA) / 10
    return statistics.median(walls), statistics.median(issue), cuda, nk


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ref")
    p.add_argument("--out", default="")
    a = p.parse_args()
    m = retrieval.load(a.ref, mode="kernels", device="cuda")
    r = m._runner
    s = r.ctx.params.size
    x = torch.rand(1, 3, s, s, device="cuda").half() * 2 - 1
    ref = r._descriptor(x)
    rows = {}
    with torch.inference_mode():
        rows["A_eager_graph_sized"] = bench(lambda: r._descriptor(x))
        orig = half.graph_sized
        half.graph_sized = contextlib.nullcontext
        import fastforks.retrieval.models.lvface.model as mod

        mod.graph_sized = contextlib.nullcontext
        outB = r._descriptor(x)
        rows["B_eager_fused"] = bench(lambda: r._descriptor(x))
        mod.graph_sized = orig
        half.graph_sized = orig

        def graph():
            with graph_request(allow_replay=True):
                return r.graphs.run((x.device, 1), x)

        graph()
        graph()
        outC = graph()
        rows["C_graph"] = bench(graph)
    print(
        a.ref,
        "B vs A max",
        (outB - ref).abs().max().item(),
        "C vs A",
        (outC - ref).abs().max().item() if outC is not None else None,
    )
    for k, (w, i, c, nk) in rows.items():
        print(f"{a.ref} {k}: wall {w:.3f} issue {i:.3f} cuda {c:.3f} ms kernels {nk:.0f}")
        if a.out:
            with open(a.out, "a") as f:
                f.write(
                    json.dumps(
                        {
                            "ref": a.ref,
                            "variant": k,
                            "wall_ms": round(w, 3),
                            "issue_ms": round(i, 3),
                            "cuda_ms": round(c, 3),
                            "kernels": nk,
                            "date": time.strftime("%Y-%m-%d"),
                            "gpu": torch.cuda.get_device_name(),
                            "torch": torch.__version__,
                        }
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
