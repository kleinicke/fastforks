"""Sapiens2 normal goldens from the authors' code (github.com/facebookresearch/sapiens2 @ `COMMIT`, unpatched).

Reference: the released config built with `sapiens.registry.MODELS` and the released safetensors, CPU float32, under
the test-time protocol of `sapiens/dense/tools/vis/vis_normal.py`: the BGR uint8 image through the config's
`test_pipeline` (NormalResizePadImage into 1024 x 768, aspect kept, centred zero padding, OpenCV) and
`data_preprocessor`, one forward pass, unit length (norm clamped at 1e-8), the padding (`padding_size`) cropped, the
normals resized bilinearly to the image size. Stored: those normals `[H, W, 3]` in the camera frame (x right, y down,
z forward: upstream's x right, y up, z to the viewer: y and z flipped). Run with the dependencies on the path
(ref-venvs/sapiens2).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/sapiens2_normal.py <sapiens2 clone> [0.4b 1b]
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
CONFIG = "sapiens/dense/configs/normal/metasim_render_people/sapiens2_{s}_normal_metasim_render_people-1024x768.py"
CAMERA = (1.0, -1.0, -1.0)  # fixed: upstream (x right, y up, z to the viewer) -> camera (x right, y down, z forward)


def main() -> None:
    tree = reference_tree(Path(sys.argv[1]), COMMIT)
    sys.path.insert(0, str(tree))
    import sapiens.dense.models  # noqa: F401, PLC0415 - registers the dense models
    from sapiens.engine.config import Config  # noqa: PLC0415
    from sapiens.engine.datasets import Compose  # noqa: PLC0415
    from sapiens.registry import MODELS  # noqa: PLC0415

    bgr = np.ascontiguousarray(image()[:, :, ::-1])  # vis_normal.py reads with cv2.imread (BGR)
    for s in sys.argv[2:] or ("0.4b", "1b"):
        ref = f"sapiens2-normal-{s}"
        card, variant = registry.resolve("depth", ref)
        (weights,) = registry.weights(card, variant)
        cfg = Config.fromfile(str(tree / CONFIG.format(s=s)))
        cfg.model["backbone"].pop("init_cfg", None)
        with torch.device("meta"):
            model = MODELS.build(cfg.model)
        model.load_state_dict(load_file(str(weights)), strict=False, assign=True)
        pre = MODELS.build(cfg.data_preprocessor)
        data = pre(Compose(cfg.test_pipeline)({"img": bgr}))
        x = data["inputs"]
        left, right, top, bottom = data["data_samples"]["meta"]["padding_size"]
        with torch.inference_mode():
            n = model.eval()(x).float()
        n = n / torch.norm(n, dim=1, keepdim=True).clamp(min=1e-8)
        n = n[:, :, top : x.shape[2] - bottom, left : x.shape[3] - right]
        n = F.interpolate(n, bgr.shape[:2], mode="bilinear", align_corners=False)[0]
        n = n * torch.tensor(CAMERA)[:, None, None]
        del model
        write(
            f"{ref}@1",
            {"normals": n.permute(1, 2, 0).numpy().astype(np.float32)},
            family="sapiens2_normal",
            upstream=f"{UPSTREAM}@{COMMIT}",
            patch=None,
            settings="CPU float32, config test_pipeline + data_preprocessor (vis_normal.py protocol), camera frame, "
            f"torch {torch.__version__}",
            task="depth",
        )


if __name__ == "__main__":
    main()
