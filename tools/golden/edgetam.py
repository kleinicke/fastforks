"""EdgeTAM (image) goldens from the reference implementation.

Reference: upstream facebookresearch/EdgeTAM (`REF_COMMIT`), CPU float32, `build_sam2("configs/edgetam.yaml")` (default
post-processing settings) + `SAM2ImagePredictor.set_image` on the synthetic image, then `predict` with the fixed prompts
of `tests/synth.py` (a centre point with multimask output; a box + the point, single mask). Stored: the low-resolution
mask logits (clamped to +-32, as returned) and IoU predictions (`box_` prefix for the second prompt). The upstream
backbone asks timm for pretrained weights; they are replaced by the checkpoint right after, so timm is built untrained.

Run this with a Python that has the upstream dependencies (timm, hydra-core, iopath).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/edgetam.py EDGETAM_CHECKOUT [WEIGHTS]

`WEIGHTS` defaults to the checkout's own `checkpoints/edgetam.pt`.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from _common import image, reference_tree, write

from synth import prompts

UPSTREAM = "https://github.com/facebookresearch/EdgeTAM"
REF_COMMIT = "7711e012a30a2402c4eaab637bdb00a521302c91"


def predictor(repo: Path, weights: Path | None = None) -> object:
    """Upstream `build_sam2` + `SAM2ImagePredictor` of the pinned export of `repo` (CPU, eval, untrained timm trunk)."""
    tree = reference_tree(repo, REF_COMMIT)
    sys.path.insert(0, str(tree))
    import sam2.modeling.backbones.timm as backbone  # noqa: PLC0415  # reference checkout
    from sam2.build_sam import build_sam2  # noqa: PLC0415
    from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: PLC0415

    backbone.create_model = partial(_untrained, backbone.create_model)
    model = build_sam2("configs/edgetam.yaml", str(weights or tree / "checkpoints" / "edgetam.pt"), "cpu")
    return SAM2ImagePredictor(model)


def _untrained(create: object, name: str, **kwargs: object) -> torch.nn.Module:
    return create(name, **{**kwargs, "pretrained": False})  # ty: ignore[call-non-callable]


def main() -> None:
    pred = predictor(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None)  # noqa: PLR2004
    maps = {}
    with torch.inference_mode():
        pred.set_image(image())  # ty: ignore[unresolved-attribute]
        for prefix, p in prompts().items():
            _, iou, low = pred.predict(  # ty: ignore[unresolved-attribute]
                point_coords=np.array(p["input_points"], np.float64),
                point_labels=np.array(p["input_labels"]),
                box=np.array(p["input_boxes"], np.float64) if "input_boxes" in p else None,
                multimask_output=bool(p["multimask_output"]),
            )
            maps |= {f"{prefix}pred_masks": low, f"{prefix}iou_scores": iou}
    write(
        "edgetam@1",
        maps,
        family="edgetam",
        upstream=f"{UPSTREAM}@{REF_COMMIT}",
        patch=None,
        settings=(
            "CPU float32, build_sam2 (configs/edgetam.yaml) + SAM2ImagePredictor set_image + predict "
            f"(point; box + point), torch {torch.__version__}"
        ),
        task="promptable_segmentation",
    )
    print(f"  iou {maps['iou_scores']}, box iou {maps['box_iou_scores']}")


if __name__ == "__main__":
    main()
