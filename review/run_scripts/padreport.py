"""Padding kernels' share of the kernel time per (ref, input) of the 2026-12-04 TensorRT pad trace."""

import json
from pathlib import Path

rows = {}
with Path("results/kgap_trt/final/trace_pad_2026-12-04.jsonl").open() as f:
    for line in f:
        r = json.loads(line)
        if "kernels" not in r:
            continue
        pad = sum(v[0] for k, v in r["kernels"].items() if "AddPadding" in k or "nhwcAdd" in k)
        rows[r["ref"], r["input"]] = (pad, r["kernel_ms"], r["wall_ms"])
print(len(rows), "rows")
for k, (p, kt, w) in sorted(rows.items(), key=lambda x: -x[1][0]):
    if p > 0:
        print(k, f"pad {p:.3f} ms of kernel {kt:.2f} wall {w:.2f} = {100 * p / max(kt, 1e-9):.1f}%")
