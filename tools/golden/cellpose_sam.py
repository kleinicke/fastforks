"""Cellpose-SAM goldens from the authors' code (github.com/MouseLand/cellpose @ `COMMIT`, unpatched).

Reference: `models.CellposeModel(gpu=False, pretrained_model=<cpsam>, use_bfloat16=False).eval(image)` with the
default settings (flow_threshold 0.4, cellprob_threshold 0, min_size 15, niter 200, one 256 x 256 tile), CPU float32,
on the top-left 240 x 240 crop of cellpose's `rgb_2D.png` test image (stored as `input`). Its label map becomes
instances as the port defines them: per mask its box (pixel extent), its mean cell probability (sigmoid of upstream's
`cellprob` output) as score, label 0, best score first. Run with the cellpose dependencies on the path
(ref-venvs/cellpose: fastremap, fill_voids, natsort, roifile, segment_anything).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/cellpose_sam.py <cellpose clone> <cpsam file> <rgb_2D.png>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from _common import reference_tree, write
from PIL import Image

UPSTREAM = "https://github.com/MouseLand/cellpose"
COMMIT = "a54cb48849b7e225a81e8e43dcb042d42427f543"  # v4.2.1.1
CROP = 240


def instances(m: np.ndarray, cellprob: np.ndarray) -> dict[str, np.ndarray]:
    """The masks of the label map `m` as instances (boxes, scores, labels, masks), best mean cell probability first."""
    prob = 1 / (1 + np.exp(-cellprob.astype(np.float64)))
    ids = np.arange(1, m.max() + 1)
    boxes, scores = [], []
    for i in ids:
        y, x = np.nonzero(m == i)
        boxes.append([x.min(), y.min(), x.max() + 1, y.max() + 1])
        scores.append(prob[y, x].mean())
    order = np.argsort(-np.asarray(scores), kind="stable")
    return {
        "boxes": np.asarray(boxes, np.float32)[order],
        "scores": np.asarray(scores, np.float32)[order],
        "labels": np.zeros(len(ids), np.float32),
        "masks": (m[None] == ids[order, None, None]).astype(np.float32),
    }


def main() -> None:
    clone, weights, image = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    sys.path.insert(0, str(reference_tree(clone, COMMIT)))
    from cellpose import models  # noqa: PLC0415 - upstream's package

    torch.backends.cuda.matmul.allow_tf32 = False  # cellpose turns TF32 on at import (no effect on CPU)
    rgb = np.asarray(Image.open(image).convert("RGB"))[:CROP, :CROP]
    net = models.CellposeModel(gpu=False, pretrained_model=weights, use_bfloat16=False)
    with torch.no_grad():
        m, flows, _ = net.eval(rgb)
    maps = {"input": rgb.astype(np.float32)} | instances(m, flows[2])
    write(
        "cellpose-sam@1",
        maps,
        family="cellpose_sam",
        upstream=f"{UPSTREAM}@{COMMIT}",
        patch=None,
        settings=(
            f"CPU float32, CellposeModel(gpu=False, use_bfloat16=False).eval defaults, cellpose testdata rgb_2D.png "
            f"top-left {CROP}x{CROP} crop, instances from the label map (score: mean sigmoid(cellprob)), "
            f"torch {torch.__version__}"
        ),
        task="detection",
    )
    print(f"cellpose-sam: {len(maps['scores'])} masks, scores {np.round(maps['scores'], 3)}")


if __name__ == "__main__":
    main()
