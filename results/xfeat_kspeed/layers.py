"""Per-conv timing and memory of XFeat's CNN at 768x1024 (batch 1) under several cuDNN policies.

    python results/xfeat_kspeed/layers.py [--out rows.jsonl]

Policies: ieee (allow_tf32 False, heuristic = current kernels), ieee_bench (allow_tf32 False, benchmark), tf32
(heuristic = portable), tf32_bench. Each conv is timed standalone (median of 20 after 5 warm-ups), with the peak
allocated memory above its inputs/outputs (workspace). Run in a capped unit under the GPU lock.
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch
import torch.nn.functional as F
from torch import nn

import fastforks.matching as task
from fastforks._core.bench import BenchSize, bench_inputs


def timed(fn, n=20):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="")
    a = p.parse_args()
    m = task.load("xfeat", mode="portable", device="cuda")
    net = m._runner.net.xfeat.net  # noqa: SLF001
    args, kw = bench_inputs(m, BenchSize(768, 1024, 8))
    seen: list[tuple[str, nn.Conv2d, torch.Tensor]] = []
    hooks = [
        mod.register_forward_pre_hook(lambda mod, inp, name=name: seen.append((name, mod, inp[0].detach().clone())))
        for name, mod in net.named_modules()
        if isinstance(mod, nn.Conv2d)
    ]
    with torch.inference_mode():
        x = torch.rand(1, 1, 768, 1024, device="cuda")
        net(x)
    for h in hooks:
        h.remove()
    policies = {
        "ieee": {"allow_tf32": False, "benchmark": False},
        "ieee_bench": {"allow_tf32": False, "benchmark": True},
        "tf32": {"allow_tf32": True, "benchmark": False},
    }
    rows = []
    tot = dict.fromkeys(policies, 0.0)
    for name, mod, inp in seen:
        row = {"layer": name, "cin": mod.in_channels, "cout": mod.out_channels, "k": mod.kernel_size[0],
               "s": mod.stride[0], "in": list(inp.shape)}
        for pol, fl in policies.items():
            with torch.backends.cudnn.flags(enabled=True, deterministic=False, **fl), torch.inference_mode():
                f = lambda: F.conv2d(inp, mod.weight, mod.bias, mod.stride, mod.padding)  # noqa: E731
                ms = timed(f)
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                y = f()
                torch.cuda.synchronize()
                ws = (torch.cuda.max_memory_allocated() - base - y.numel() * 4) / 2**20
            row[pol] = round(ms, 4)
            row[pol + "_ws_mb"] = round(ws, 1)
            tot[pol] += ms
        rows.append(row)
        print(json.dumps(row))
    print("total", {k: round(v, 3) for k, v in tot.items()})
    if a.out:
        with open(a.out, "a") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
