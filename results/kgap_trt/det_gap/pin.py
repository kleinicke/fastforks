"""(det_gap copy of tools/graph_profile.py: also compares masks; no cuda_graphs option, the graph side is the APPROVED registration alone) Eager vs CUDA-graph speed, memory and output parity of one detection model at one planar uint8 size.

    python tools/graph_profile.py REF HEIGHT WIDTH [--out rows.jsonl]

One process per REF (run it under the GPU lock and a capped systemd unit). Protocol of tools/speed_check.py: first call,
3 warm-ups, peak reset, 3 rounds x 5 timed calls, median of the round medians, peak allocated + reserved. The graph
side is admitted through the real `linux_graph_defaults.allows` path by registering the live workload key in
`APPROVED` for this process only; the printed row carries the entry fields of `_measured_graphs.APPROVED`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import fastforks
from fastforks._core import _measured_graphs as mg
from fastforks._core import linux_graph_defaults as lgd
from fastforks.detection import load

if TYPE_CHECKING:
    from collections.abc import Callable

ROUNDS, CALLS = 3, 5


def _time(model: Callable[..., object], image: torch.Tensor) -> tuple[float, int, int]:
    for _ in range(3):
        model(image)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rounds = []
    for _ in range(ROUNDS):
        ts = []
        for _ in range(CALLS):
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(image)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        rounds.append(statistics.median(ts))
    mb = 1 << 20
    return statistics.median(rounds), torch.cuda.max_memory_allocated() // mb, torch.cuda.max_memory_reserved() // mb


def _side(ref: str, image: torch.Tensor, *, graphs: bool) -> tuple[dict, object]:
    model = load(ref, mode="kernels", device="cuda")
    key = lgd._workload_key(model, image, model._device)  # noqa: SLF001
    first = model(image)  # first call (also the graph pre-capture eager calls)
    ms, alloc, reserved = _time(model, image)
    out = model(image)
    admitted = lgd.allows(model, image)
    row = {
        "graphs": graphs,
        "ms": round(ms, 3),
        "peak_alloc_mb": alloc,
        "peak_reserved_mb": reserved,
        "admitted": admitted,
    }
    return row | {"_key": key, "_model": model, "_first": first}, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("height", type=int)
    ap.add_argument("width", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    from fastforks.detection._api import bench_inputs  # noqa: PLC0415 - the speed_check input

    probe = load(a.ref, mode="kernels", device="cuda")
    size = type("S", (), {"height": a.height, "width": a.width})()
    image = bench_inputs(probe, size)[0][0]
    del probe
    # eager reference: graphs off. Graph side: admitted by registering the live key (this process only).
    eager, e_out = _side(a.ref, image, graphs=False)
    model = load(a.ref, mode="kernels", device="cuda")
    key = lgd._workload_key(model, image, model._device)  # noqa: SLF001
    assert key is not None  # noqa: S101 - a graphed workload has a key
    runtime = (
        str(torch.__version__),
        torch.cuda.get_device_name(0),
        torch.cuda.get_allocator_backend(),
        None,
        None,
        None,
        __import__("os").getenv("OMP_NUM_THREADS"),
        torch.get_num_threads(),
    )
    resources = (tuple(sorted(model.backend.kernels)), model.backend.weights)
    mg.APPROVED[key] = (*[(*runtime, *resources)],)
    del model
    torch.cuda.empty_cache()
    graph, g_out = _side(a.ref, image, graphs=True)
    FIELDS = [k for k in ("boxes", "scores", "labels", "masks") if getattr(e_out, k, None) is not None]
    # parity on real COCO val images (random bench input has no detections): same shape, so the graph replays
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    val = sorted(Path("/home/florian/projects/data/coco/val2017").glob("*.jpg"))[:8]
    reals = []
    for f in val:
        im = Image.open(f).convert("RGB").resize((a.width, a.height), Image.BILINEAR)
        reals.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous().to(image.device))
    pairs = [(eager["_model"](r), graph["_model"](r)) for r in reals]
    real_same = all(
        torch.equal(torch.as_tensor(getattr(e, k)), torch.as_tensor(getattr(g, k)))
        for e, g in pairs for k in ("boxes", "scores", "labels", "masks") if getattr(e, k, None) is not None
    )
    real_n = [len(e.scores) for e, _ in pairs]
    same = {
        k: bool(torch.equal(torch.as_tensor(getattr(e_out, k)), torch.as_tensor(getattr(g_out, k))))
        for k in FIELDS
    }
    maxdiff = {
        k: float((torch.as_tensor(getattr(e_out, k)).float() - torch.as_tensor(getattr(g_out, k)).float()).abs().amax()) if torch.as_tensor(getattr(e_out, k)).numel() else 0.0
        for k in FIELDS if torch.as_tensor(getattr(e_out, k)).is_floating_point()
    }
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    row = {
        "ref": a.ref,
        "size": f"{a.height}x{a.width}",
        "key": [str(k) for k in key],  # ty: ignore[not-iterable]
        "runtime": list(runtime),
        "resources": [list(resources[0]), list(resources[1])],
        "eager": {k: v for k, v in eager.items() if not k.startswith("_")},
        "graph": {k: v for k, v in graph.items() if not k.startswith("_")},
        "identical": same,
        "max_abs_diff": maxdiff,
        "n_det": [len(e_out.scores), len(g_out.scores)],
        "coco8_identical": real_same,
        "coco8_n_det": real_n,
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "fastforks": fastforks.__version__ if hasattr(fastforks, "__version__") else "",
        "commit": commit,
        "date": time.strftime("%Y-%m-%d"),
        "protocol": "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5",
    }
    print(json.dumps(row))
    if a.out:
        with Path(a.out).open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
