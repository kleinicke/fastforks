"""rf-detr copy removal, final A/B across code trees: one process per (tree, ref, mode); base saves outputs, new compares.

    python ab2.py REF H W MODE TAG OUTDIR      (TAG base: save outputs; else compare with the base outputs)

Eager (graphs refused) and graph (as shipped) sides, protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x
median of 5. Outputs: bench input, 8 COCO val images, and a batch of 2 COCO images; torch.equal per tensor field.
"""

import dataclasses
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import fastforks
from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import BenchSize, bench_inputs

ROUNDS, CALLS = 3, 5
_allows = lgd.allows


def _time(model, image):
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
    return round(statistics.median(rounds), 3), torch.cuda.max_memory_allocated() // mb, torch.cuda.max_memory_reserved() // mb


def _flat(r, pre=""):
    if isinstance(r, torch.Tensor):
        return {pre: r.detach().cpu()}
    if isinstance(r, (list, tuple)):
        out = {}
        for i, x in enumerate(r):
            out |= _flat(x, f"{pre}[{i}]")
        return out
    if isinstance(r, dict):
        d = r
    elif dataclasses.is_dataclass(r):
        d = {f.name: getattr(r, f.name) for f in dataclasses.fields(r)}
    elif hasattr(r, "__dict__"):
        d = vars(r)
    else:
        d = {k: getattr(r, k) for k in dir(r) if not k.startswith("_") and isinstance(getattr(r, k, None), torch.Tensor)}
    out = {}
    for k, v in d.items():
        if isinstance(v, (torch.Tensor, list, tuple, dict)) or dataclasses.is_dataclass(v):
            out |= _flat(v, f"{pre}.{k}")
    return out


def main():
    ref, h, w, mode, tag, outdir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], Path(sys.argv[6])
    torch.manual_seed(0)
    task = "pose" if "keypoint" in ref else "detection"
    load = __import__(f"fastforks.{task}", fromlist=["load"]).load
    model = load(ref, mode=mode, device="cuda")
    args, kw = bench_inputs(model, BenchSize(h, w))
    image = args[0]
    reals = []
    for f in sorted(Path("/home/florian/projects/data/coco/val2017").glob("*.jpg"))[:8]:
        im = Image.open(f).convert("RGB").resize((w, h), Image.BILINEAR)
        reals.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous().to(image.device))
    row = {"ref": ref, "size": f"{h}x{w}", "mode": mode, "tag": tag}
    saved = {}
    for side in ("eager", "graph"):
        lgd.allows = (lambda m, c=None: False) if side == "eager" else _allows
        torch.cuda.synchronize()
        t = time.perf_counter()
        model(image, *args[1:], **kw)
        torch.cuda.synchronize()
        first = round((time.perf_counter() - t) * 1e3, 1)
        ms, alloc, res = _time(lambda x: model(x, *args[1:], **kw), image)
        outs = {"bench": _flat(model(image, *args[1:], **kw))}
        for i, r in enumerate(reals):
            outs[f"coco{i}"] = _flat(model(r, *args[1:], **kw))
        try:
            outs["batch2"] = _flat(model(torch.stack(reals[:2]), *args[1:], **kw))
        except Exception as e:  # noqa: BLE001
            outs["batch2"] = {"error": repr(e)[:200]}
        saved[side] = outs
        row[side] = {"ms": ms, "first_ms": first, "peak_alloc_mb": alloc, "peak_reserved_mb": res,
                     "admitted": bool(_allows(model, image))}
    lgd.allows = _allows
    p = outdir / f"{ref}_{mode}_{h}x{w}.pt"
    if tag == "base":
        torch.save(saved, p)
    else:
        base = torch.load(p)
        for side in saved:
            same, n, worst = True, 0, 0.0
            for k, d in saved[side].items():
                b = base[side][k]
                if "error" in d or "error" in b:
                    same = same and d == b
                    row[side]["batch_error"] = d.get("error") or b.get("error")
                    continue
                for f, t in d.items():
                    n += 1
                    if f not in b or b[f].shape != t.shape or not torch.equal(b[f], t):
                        same = False
                        if f in b and b[f].shape == t.shape and t.is_floating_point() and t.numel():
                            worst = max(worst, float((b[f].float() - t.float()).abs().amax()))
                        else:
                            worst = float("inf")
            row[side] |= {"identical_to_base": same, "tensors": n, "maxdiff": worst}
    row |= {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip(),
            "tree": str(Path(fastforks.__file__).parent.parent), "date": time.strftime("%Y-%m-%d"),
            "protocol": "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5"}
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
