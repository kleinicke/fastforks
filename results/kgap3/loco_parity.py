"""LocoTrack outputs on the bench input (480 x 854, 24 frames, 256 queries): save them, or compare with saved ones.

python results/kgap2/loco_parity.py REF MODE DTYPE save OUT.pt
python results/kgap2/loco_parity.py REF MODE DTYPE cmp A.pt [B.pt ...]
"""

from __future__ import annotations

import sys

import torch

from fastforks import tracking
from fastforks._core.bench import BenchSize, bench_inputs

ref, mode, dtype, act, *files = sys.argv[1:]
m = tracking.load(ref, mode=mode, device="cuda", dtype=dtype)
args, kw = bench_inputs(m, BenchSize(480, 854, 8))
with torch.inference_mode():
    r = m(*args, **kw)
out = {"tracks": torch.as_tensor(r.tracks).float().cpu(), "visibility": torch.as_tensor(r.visibility).cpu()}
if act == "save":
    torch.save(out, files[0])
    print("saved", files[0])
else:
    for f in files:
        o = torch.load(f)
        d = (out["tracks"] - o["tracks"]).abs().flatten()
        vis = (
            (out["visibility"] > 0.5) != (o["visibility"] > 0.5)
            if out["visibility"].dtype != torch.bool
            else (out["visibility"] != o["visibility"])
        )
        print(
            f"{ref} {mode} {dtype} vs {f}: tracks mean {d.mean():.5f} p99 {d.quantile(0.99):.5f} max {d.max():.4f} px, "
            f"visibility flips {int(vis.sum())}/{vis.numel()}"
        )
