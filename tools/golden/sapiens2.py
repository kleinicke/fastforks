"""Sapiens2 segmentation goldens from the authors' code (github.com/facebookresearch/sapiens2 @ `COMMIT`, unpatched).

Reference: the released config built with `sapiens.registry.MODELS` and the released safetensors, CPU float32, under
the test-time protocol of `sapiens/dense/tools/vis/vis_seg.py`: the BGR uint8 image through the config's
`test_pipeline` (SegResize to 1024 x 768, keep_ratio False, OpenCV) and `data_preprocessor`, one forward pass, the
logits resized bilinearly to the image size. Stored: those logits. Run with the dependencies on the path
(ref-venvs/sapiens2).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/sapiens2.py <sapiens2 clone> [0.4b 1b]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from _common import image, reference_tree, write
from safetensors.torch import load_file

from fastforks._core import registry

UPSTREAM = "https://github.com/facebookresearch/sapiens2"
COMMIT = "7e5bae88456ac418ff0e58e74106c9fe192055d4"
CONFIG = "sapiens/dense/configs/seg/shutterstock_goliath/sapiens2_{s}_seg_shutterstock_goliath-1024x768.py"


def main() -> None:
    tree = reference_tree(Path(sys.argv[1]), COMMIT)
    sys.path.insert(0, str(tree))
    import sapiens.dense.models  # noqa: F401, PLC0415 - registers the dense models
    from sapiens.engine.config import Config  # noqa: PLC0415
    from sapiens.engine.datasets import Compose  # noqa: PLC0415
    from sapiens.registry import MODELS  # noqa: PLC0415

    bgr = np.ascontiguousarray(image()[:, :, ::-1])  # vis_seg.py reads with cv2.imread (BGR)
    for s in sys.argv[2:] or ("0.4b", "1b"):
        ref = f"sapiens2-seg-{s}"
        card, variant = registry.resolve("segmentation", ref)
        (weights,) = registry.weights(card, variant)
        cfg = Config.fromfile(str(tree / CONFIG.format(s=s)))
        cfg.model["backbone"].pop("init_cfg", None)
        with torch.device("meta"):
            model = MODELS.build(cfg.model)
        model.load_state_dict(load_file(str(weights)), strict=False, assign=True)
        pre = MODELS.build(cfg.data_preprocessor)
        x = pre(Compose(cfg.test_pipeline)({"img": bgr}))["inputs"]
        with torch.inference_mode():
            logits = F.interpolate(model.eval()(x).float(), bgr.shape[:2], mode="bilinear")
        del model
        write(
            f"{ref}@1",
            {"logits": logits[0].numpy().astype(np.float32)},
            family="sapiens2",
            upstream=f"{UPSTREAM}@{COMMIT}",
            patch=None,
            settings="CPU float32, config test_pipeline + data_preprocessor (vis_seg.py protocol), "
            f"torch {torch.__version__}",
            task="segmentation",
        )


if __name__ == "__main__":
    main()
