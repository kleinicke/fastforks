"""Dump / compare MonSter + MonSter++ kernels outputs (golden pair, iters 32 and 5) for the old vs shared forward.

usage: ab_monster.py dump <label> | ab_monster.py cmp  (GPU: run under gpulock)"""

import os
import sys

import numpy as np

sys.path[:0] = ["tests", "tools"]
import test_golden as T  # noqa: E402

REFS = ["monster-sceneflow@1", "monster-mix-all@1", "monster-plusplus-mix-all@1"]
OUT = os.environ["TMPDIR"] + "/ab_monster_{}.npz"

if sys.argv[1] == "dump":
    res = {}
    for ref in REFS:
        want = T.golden(ref)
        for it in (32, 5):
            calls, _ = T.run_or_skip(ref, mode="kernels", device="cuda", opts=T.options(ref, want) | {"iters": it}, want=want)
            for i, c in enumerate(calls):
                for k, v in c.items():
                    res[f"{ref}|{it}|{i}|{k}"] = v.float().cpu().numpy()
    np.savez(OUT.format(sys.argv[2]), **res)
else:
    a, b = np.load(OUT.format("old")), np.load(OUT.format("new"))
    assert set(a) == set(b), (set(a) ^ set(b))
    for k in sorted(a):
        print(f"{k}: max|diff| {np.abs(a[k] - b[k]).max():.3g}  shape {a[k].shape}")
