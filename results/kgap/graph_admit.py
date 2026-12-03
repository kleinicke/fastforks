"""Eager vs admitted CUDA-graph speed, memory and output parity of one image model (tools/graph_profile.py for any
single-image task): python results/kgap/graph_admit.py TASK REF H W [--out rows.jsonl]

Protocol of tools/speed_check.py; the graph side is admitted through `linux_graph_defaults.allows` by registering the
live workload key in `APPROVED` for this process only (the row carries the key, runtime and resources to ship).
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import subprocess
import time
from pathlib import Path

import torch

from fastforks._core import _measured_graphs as mg
from fastforks._core import linux_graph_defaults as lgd
from tools.graph_profile import _time  # noqa: PLC2701 - the shared protocol


def _tensors(out: object) -> dict[str, torch.Tensor]:
    if isinstance(out, torch.Tensor):
        return {"out": out.float()}
    items = dataclasses.asdict(out) if dataclasses.is_dataclass(out) else dict(vars(out))
    return {k: v.float() for k, v in items.items() if isinstance(v, torch.Tensor)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("ref")
    ap.add_argument("height", type=int)
    ap.add_argument("width", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    api = importlib.import_module(f"fastforks.{a.task}")
    size = type("S", (), {"height": a.height, "width": a.width})()
    rows, outs = {}, {}
    for graphs in (False, True):
        try:
            model = api.load(a.ref, mode="kernels", device="cuda", cuda_graphs=graphs)
        except Exception:  # noqa: BLE001 - cards without the option are admitted by the key alone
            model = api.load(a.ref, mode="kernels", device="cuda")
        args, kw = importlib.import_module(f"fastforks.{a.task}._api").bench_inputs(model, size)
        image = args[0]
        call = lgd.PoseBoxes(image, kw["boxes"]) if a.task == "pose" and "boxes" in kw else image
        if a.task == "tracking":
            call = lgd.VideoQueries(args[0], args[1])
            fn_args = args
        if a.task == "promptable_segmentation":
            seen = []
            real = lgd.allows
            lgd.allows = lambda m, c=None, _r=real: (seen.append(c), _r(m, c))[1]
            model(image, **kw)
            lgd.allows = real
            call = next(c for c in seen if c is not None)
        key = lgd._workload_key(model, call, model._device)  # noqa: SLF001
        fn = (lambda x, _m=model, _k=kw: _m(x, **_k)) if kw else model  # noqa: E731
        if a.task == "tracking":
            fn = lambda x, _m=model, _a=args: _m(*_a)  # noqa: E731
        if a.task == "retrieval" and os.getenv("ITEXT"):  # H = number of texts
            prompts = [f"a photo of {x}" for x in ("a dog", "a cat", "a red car", "an astronaut", "a mountain lake", "a plate of food", "a city street at night", "a person riding a bike", "a wooden chair", "a snowy forest", "a small boat", "a bowl of fruit", "a bridge", "a tall building", "a flower", "a train")][: a.height]  # fmt: skip
            call = lgd.TextBatch(len(prompts))
            key = lgd._workload_key(model, call, model._device)  # noqa: SLF001
            fn = lambda _x, _m=model, _p=prompts: _m.encode_text(_p)  # noqa: E731
        runtime = (
            str(torch.__version__),
            torch.cuda.get_device_name(0),
            torch.cuda.get_allocator_backend(),
            None,
            None,
            None,
            os.getenv("OMP_NUM_THREADS"),
            torch.get_num_threads(),
        )
        resources = (tuple(sorted(model.backend.kernels)), model.backend.weights)
        if graphs:
            mg.APPROVED[key] = ((*runtime, *resources),)
        t = time.perf_counter()
        fn(image)
        torch.cuda.synchronize()
        first = time.perf_counter() - t
        ms, alloc, reserved = _time(fn, image)
        outs[graphs] = _tensors(fn(image))
        rows[graphs] = {
            "ms": round(ms, 3),
            "first_s": round(first, 3),
            "peak_alloc_mb": alloc,
            "peak_reserved_mb": reserved,
            "admitted": lgd.allows(model, call),
        }
        del model
        torch.cuda.empty_cache()
    diff = {k: (float((outs[True][k] - v).abs().max()) if v.numel() else (0.0 if outs[True][k].shape == v.shape else float('inf'))) for k, v in outs[False].items()}
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    row = {
        "ref": a.ref,
        "size": f"{a.height}x{a.width}",
        "key": [str(k) for k in key],
        "runtime": list(runtime),
        "resources": [list(resources[0]), list(resources[1])],
        "eager": rows[False],
        "graph": rows[True],
        "max_abs_diff": diff,
        "gpu": torch.cuda.get_device_name(0),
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
