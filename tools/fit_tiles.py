"""Fit the costs of the fused convs' tiles (`kernels/_gemm.py`: `_HALF_RATE`, `_FULL_RATE`) to this GPU.

    uv run python tools/fit_tiles.py [--seconds 240] [--data tiles.jsonl]
    uvx modal run tools/modal_survey.py::tiles --gpu L4 --out tiles.jsonl     # measure on a Modal GPU, then fit here

Times every tile on random GEMMs and convs, in replayed CUDA graphs, and appends them to `--data`. Prints how much
slower the library's choice is than the best tile (geometric mean, and in total time), then the same with fitted costs.
`--seconds 0` only fits. A tile is timed once its load has settled the clock: at the power limit of an L4 the clock
depends on the tile (128x256 takes as many cycles as 128x128 there, at a 20 % higher clock).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from fastforks._optimize import conv_ops
from fastforks.kernels import _gemm

CHANNELS = (8, 16, 24, 32, 40, 48, 64, 96, 128, 168, 192, 256, 320, 384, 512, 768, 1024, 1280, 1536, 2048, 4096)
CALLS = 8  # per graph
SETTLE = 0.12  # seconds until a card at its power limit has found the clock for a new load, and then as long to time it
MAX_OUT, MAX_WEIGHTS, MAX_MACS = 1 << 26, 1 << 25, 1e11


def sample(rng: random.Random) -> dict[str, int] | None:
    """A random problem: M = `h * w` output pixels, `c` -> `k` channels, `r * r` taps; None: too large."""
    r, c, k = rng.choice((1, 1, 3, 3, 3, 5, 7)), rng.choice(CHANNELS), rng.choice(CHANNELS)
    if r == 1 and rng.random() < 0.5:  # noqa: PLR2004 - half of them GEMMs
        h, w = 1, round(math.exp(rng.uniform(0, math.log(16000))))
    else:
        h = round(math.exp(rng.uniform(math.log(4), math.log(240))))
        w = round(h * rng.uniform(1, 1.8))
    m, weights = h * w, k * c * r * r
    if m * max(k, c) > MAX_OUT or weights > MAX_WEIGHTS or m * weights > MAX_MACS or (r > 1 and max(c, k) > 1280):  # noqa: PLR2004
        return None
    return {"r": r, "h": h, "w": w, "c": c, "k": k}


def measure(p: dict[str, int], tiles: list[int], rng: random.Random) -> dict[int, float]:
    """Microseconds of each tile."""
    cl, half = torch.channels_last, {"device": "cuda", "dtype": torch.float16}
    x = torch.randn(1, p["c"], p["h"], p["w"], **half).contiguous(memory_format=cl)
    w = (torch.randn(p["k"], p["c"], p["r"], p["r"], **half) / 32).contiguous(memory_format=cl)
    b, pad = torch.zeros(p["k"], **half), (p["r"] // 2,) * 2
    graphs = {}
    for t in tiles:
        conv_ops.tile = lambda *_a, choice=t, **_k: choice
        conv_ops._geometry.cache_clear()  # noqa: SLF001
        conv_ops.conv_fused(x, w, b, None, pad, (1, 1), 0)
        graphs[t] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[t]):
            for _ in range(CALLS):
                conv_ops.conv_fused(x, w, b, None, pad, (1, 1), 0)

    def us(t: int, replays: int) -> float:
        start, end = (torch.cuda.Event(enable_timing=True) for _ in "ab")
        start.record()
        for _ in range(replays):
            graphs[t].replay()
        end.record()
        end.synchronize()
        return 1e3 * start.elapsed_time(end) / replays / CALLS

    times = {}
    for t in rng.sample(tiles, len(tiles)):
        replays = max(2, round(1e6 * SETTLE / us(t, 2) / CALLS))
        us(t, replays)
        times[t] = us(t, replays)
    return {t % _gemm.ACC32: round(times[t], 3) for t in tiles}


def loss(rows: list[dict[str, Any]], costs: dict[int, float]) -> tuple[float, float]:
    """Time with the choice of these costs over that of the best tile: geometric mean, total."""
    ratios, chosen, best = [], 0.0, 0.0
    for q in rows:
        t = _gemm.cheapest(costs, q["h"] * q["w"], q["k"], q["c"], q["r"] ** 2, q["sms"])
        us, low = q["us"][str(t)], min(q["us"].values())
        ratios.append(math.log(us / low))
        chosen, best = chosen + us, best + low
    return math.exp(statistics.fmean(ratios)), chosen / best


def main() -> None:
    """Measure, then fit."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("tiles.jsonl"))
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng, end = random.Random(a.seed), time.monotonic() + a.seconds  # noqa: S311
    if a.seconds:
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        full = _gemm.tile(1, 8, 8, 0) >= _gemm.ACC32
        tiles = [t + _gemm.ACC32 for t in _gemm._FULL_RATE] if full else list(_gemm._HALF_RATE)  # noqa: SLF001
    with a.data.open("a", encoding="utf-8") as out:
        while time.monotonic() < end:
            if p := sample(rng):
                out.write(json.dumps({**p, "sms": sms, "us": measure(p, tiles, rng)}) + "\n")
                out.flush()
    rows = [json.loads(line) for line in a.data.read_text(encoding="utf-8").splitlines()]
    library = _gemm._FULL_RATE if "8" in rows[0]["us"] else _gemm._HALF_RATE  # noqa: SLF001
    costs = dict(library)
    print(f"{len(rows)} problems; {costs}, {loss(rows, costs)[0]:.4f} / {loss(rows, costs)[1]:.4f} of the best")
    low = sum(loss(rows, costs))
    for _ in range(1500):
        t = rng.choice(list(costs))
        new = {**costs, t: round(costs[t] * rng.uniform(0.85, 1.18))}
        if (s := sum(loss(rows, new))) <= low:
            costs, low = new, s
    scale = library[0] / costs[0]  # only the ratios matter
    fitted = {t: round(c * scale) for t, c in costs.items()}
    print(f"fitted: {fitted}, {loss(rows, costs)[0]:.4f} / {loss(rows, costs)[1]:.4f} of the best")


if __name__ == "__main__":
    main()
