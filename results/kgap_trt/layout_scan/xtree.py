"""Generic cross-tree A/B of one ref: one process per (tree, ref, mode); TAG base saves outputs, others compare.

    python xtree.py REF H W MODE TAG OUTDIR

Eager (graphs refused) and graph (as shipped) sides. Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x
median of 5. Output tensors (any nesting of dicts / dataclasses / lists) of the bench input, torch.equal + max |diff|.
"""

import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path

import torch

import fastforks
from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import BenchSize, bench_inputs

ROUNDS, CALLS = 3, 5
_allows = lgd.allows


def flat(x, p="") -> dict:  # noqa: ANN001
    if isinstance(x, torch.Tensor):
        return {p: x.detach().cpu()}
    if dataclasses.is_dataclass(x):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {k2: v2 for k, v in x.items() for k2, v2 in flat(v, f"{p}.{k}").items()}
    if isinstance(x, (list, tuple)):
        return {k2: v2 for i, v in enumerate(x) for k2, v2 in flat(v, f"{p}[{i}]").items()}
    if hasattr(x, "__dict__"):
        return flat(vars(x), p)
    return {}


def timed(m, args, kw):  # noqa: ANN001, ANN201
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rounds = []
    for _ in range(ROUNDS):
        ts = []
        for _ in range(CALLS):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        rounds.append(statistics.median(ts))
    mb = 1 << 20
    return round(statistics.median(rounds), 3), torch.cuda.max_memory_allocated() // mb, torch.cuda.max_memory_reserved() // mb


def main() -> None:
    ref, h, w, mode, tag, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], Path(sys.argv[6])
    torch.manual_seed(0)
    m = fastforks.load(ref, mode=mode, device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w))
    row = {"ref": ref, "size": f"{h}x{w}", "mode": mode, "tag": tag, "date": time.strftime("%F"),
           "gpu": torch.cuda.get_device_name(0)}
    for side in ("eager", "graph"):
        lgd.allows = (lambda m, c=None: False) if side == "eager" else _allows
        torch.cuda.synchronize()
        t = time.perf_counter()
        m(*args, **kw)
        torch.cuda.synchronize()
        first = round((time.perf_counter() - t) * 1e3, 1)
        ms, alloc, res = timed(m, args, kw)
        o = flat(m(*args, **kw))
        f = out / f"{ref}_{h}x{w}_{mode}_{side}.pt"
        r = {"ms": ms, "first_ms": first, "peak_alloc_mb": alloc, "peak_reserved_mb": res}
        if tag == "base":
            torch.save(o, f)
        else:
            b = torch.load(f)
            r["same"] = o.keys() == b.keys() and all(torch.equal(o[k], b[k]) for k in o)
            r["maxdiff"] = {k: float((o[k].double() - b[k].double()).abs().max()) for k in o
                            if k in b and o[k].shape == b[k].shape and o[k].is_floating_point() and o[k].numel()}
        row[side] = r
    lgd.allows = _allows
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
