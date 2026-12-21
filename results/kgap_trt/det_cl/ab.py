"""rf-detr copy removal A/B, kernels mode, one ref per process: base vs variants, eager and graph (as shipped).

    python ab.py REF H W [--out rows.jsonl]

Historical (rows in ab.log / ab.jsonl): it toggled temporary module flags (`_VALUE_CONTIGUOUS`, `_FEATURES_CONTIGUOUS`)
that the shipped change removed; ab2.py (cross-tree) and ab3.py (helper on / off) replace it.

v1: deformable-attention value maps without the transpose copy (grid_sample reads the strided view).
v2: v1 + DINOv2 feature maps as channels-last views + channels-last projector (ConvX input made channels-last).
v3: v1 + DINOv2 views + channels-last projector, ConvX input passed as is.
Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. Parity vs base on the bench input and
8 COCO val images (boxes, scores, labels, masks), torch.equal.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import fastforks.shared.rfdetr.net.models.backbone.dinov2_with_windowed_attn as dino
import fastforks.shared.rfdetr.net.models.ops.modules.ms_deform_attn as msda
from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.detection import load
from fastforks.shared.rfdetr.net.models.backbone import projector

ROUNDS, CALLS = 3, 5
FIELDS = ("boxes", "scores", "labels", "masks")
_allows = lgd.allows
_convx = projector.ConvX.forward


def _convx_cl(self, x):  # noqa: ANN001, ANN202
    return self.act(self.bn(self.conv(x.contiguous(memory_format=torch.channels_last))))


def _convx_asis(self, x):  # noqa: ANN001, ANN202
    return self.act(self.bn(self.conv(x)))


def _set(variant: str) -> None:
    msda._VALUE_CONTIGUOUS = variant == "base"
    dino._FEATURES_CONTIGUOUS = variant in ("base", "v1")
    projector.ConvX.forward = {"v2": _convx_cl, "v3": _convx_asis}.get(variant, _convx)


def _time(model, image):  # noqa: ANN001, ANN202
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


def _outs(model, images):  # noqa: ANN001, ANN202
    res = []
    for im in images:
        r = model(im)
        res.append({k: torch.as_tensor(getattr(r, k)).cpu() for k in FIELDS if getattr(r, k, None) is not None})
    return res


def _same(a, b) -> bool:  # noqa: ANN001
    return all(x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x) for x, y in zip(a, b, strict=True))


def _maxdiff(a, b) -> float:  # noqa: ANN001
    m = 0.0
    for x, y in zip(a, b, strict=True):
        for k in x:
            if x[k].shape == y[k].shape and x[k].is_floating_point() and x[k].numel():
                m = max(m, float((x[k].float() - y[k].float()).abs().amax()))
            elif x[k].shape != y[k].shape:
                return float("inf")
    return m


def main() -> None:
    ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--out" else None
    torch.manual_seed(0)
    variants = ("base", "v1", "v2", "v3", "base")
    image = None
    reals = []
    rows, ref_outs = [], None
    for vi, variant in enumerate(variants):
        _set(variant)
        model = load(ref, mode="kernels", device="cuda")
        if variant != "base":
            for m in model._runner.net.modules():  # noqa: SLF001
                if isinstance(m, projector.MultiScaleProjector) and variant in ("v2", "v3"):
                    m.to(memory_format=torch.channels_last)
        if image is None:
            image = bench_inputs(model, BenchSize(h, w))[0][0]
            for f in sorted(Path("/home/florian/projects/data/coco/val2017").glob("*.jpg"))[:8]:
                im = Image.open(f).convert("RGB").resize((w, h), Image.BILINEAR)
                reals.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).contiguous().to(image.device))
        row = {"variant": variant, "run": vi}
        for side in ("eager", "graph"):
            lgd.allows = (lambda m, c=None: False) if side == "eager" else _allows
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(image)
            torch.cuda.synchronize()
            first = round((time.perf_counter() - t) * 1e3, 1)
            ms, alloc, res = _time(model, image)
            outs = _outs(model, [image, *reals])
            row[side] = {"ms": ms, "first_ms": first, "peak_alloc_mb": alloc, "peak_reserved_mb": res,
                         "admitted": bool(_allows(model, image))}
            if ref_outs is None:
                ref_outs = {}
            if variant == "base" and side not in ref_outs:
                ref_outs[side] = outs
            row[side]["same_as_base"] = _same(outs, ref_outs[side])
            row[side]["maxdiff_vs_base"] = _maxdiff(outs, ref_outs[side])
            row[side]["same_as_eager_base"] = _same(outs, ref_outs["eager"])
            row[side]["n_det"] = [len(o["scores"]) for o in outs]
        lgd.allows = _allows
        print(json.dumps(row), flush=True)
        rows.append(row)
        model.release_graphs()
        del model
        torch.cuda.empty_cache()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    meta = {"ref": ref, "size": f"{h}x{w}", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "commit": commit + "+det_cl flags", "date": time.strftime("%Y-%m-%d"),
            "protocol": "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5"}
    if out:
        with Path(out).open("a") as f:
            f.write(json.dumps(meta | {"rows": rows}) + "\n")


if __name__ == "__main__":
    main()
