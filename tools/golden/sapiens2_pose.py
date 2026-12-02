"""Sapiens2 pose goldens from the authors' code (github.com/facebookresearch/sapiens2 @ `COMMIT`, unpatched).

Reference: the released config built with `sapiens.registry.MODELS` and the released safetensors, CPU float32, under
the test-time protocol of `sapiens/pose/tools/vis/vis_pose.py` (`process_one_image`): per person box the BGR uint8
image through the config's `test_pipeline` (PoseGetBBoxCenterScale, UDP PoseTopdownAffine) and `data_preprocessor`,
one forward pass (flip test off: our default; `flip=True` adds the demo's mirrored pass), `UDPHeatmap.decode` and the
crop -> image mapping. Input: COCO val2017 `IMAGE` (two seated people, faces, hands and feet visible; CC BY-NC-SA, a
local test file, not shipped) with its two ground-truth person boxes; the astronaut of the other pose goldens leaves
most of the 308 face / hand / foot keypoints unsure (2 % (0.4b) / 21 % (1b) scored >= 0.3). Stored: the input image
(`input`, RGB), the boxes, the keypoints (input pixels), their scores and `scores` (the mean keypoint score per box;
the reference gives none), as float32.
Run with the dependencies on the path (ref-venvs/sapiens2).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/sapiens2_pose.py <sapiens2 clone> <coco val2017 dir> [0.4b 1b]
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from _common import reference_tree, write
from safetensors.torch import load_file

from fastforks._core import registry

UPSTREAM = "https://github.com/facebookresearch/sapiens2"
COMMIT = "7e5bae88456ac418ff0e58e74106c9fe192055d4"
CONFIG = (
    "sapiens/pose/configs/keypoints308/shutterstock_goliath_3po/"
    "sapiens2_{s}_keypoints308_shutterstock_goliath_3po-1024x768.py"
)
META = "sapiens/pose/configs/_base_/keypoints308.py"
IMAGE = "000000309964.jpg"  # 640 x 427
BOXES = np.array([[90.6, 94.2, 249.7, 416.1], [340.8, 95.4, 524.6, 421.9]], dtype=np.float32)  # GT xywh -> xyxy


class Reference:
    """The released model with its pipeline, preprocessor, codec and flip indices (vis_pose.py's `init_model`)."""

    def __init__(self, tree: Path, s: str, weights: Path) -> None:
        """Build variant `s` (`0.4b`, `1b`) on the CPU in float32."""
        if str(tree) not in sys.path:
            sys.path.insert(0, str(tree))
        import sapiens.pose.models  # noqa: F401, PLC0415 - registers the pose models
        from sapiens.engine.config import Config  # noqa: PLC0415
        from sapiens.engine.datasets import Compose  # noqa: PLC0415
        from sapiens.pose.datasets import UDPHeatmap, parse_pose_metainfo  # noqa: PLC0415
        from sapiens.registry import MODELS  # noqa: PLC0415

        cfg = Config.fromfile(str(tree / CONFIG.format(s=s)))
        cfg.model["backbone"].pop("init_cfg", None)
        with torch.device("meta"):
            self.model = MODELS.build(cfg.model)
        self.model.load_state_dict(load_file(str(weights)), strict=False, assign=True)
        self.model.eval()
        self.pre = MODELS.build(cfg.data_preprocessor)
        self.pipeline = Compose(cfg.test_pipeline)
        codec = dict(cfg.codec)
        codec.pop("type")
        self.codec = UDPHeatmap(**codec)
        self.flip = parse_pose_metainfo({"from_file": str(tree / META)})["flip_indices"]

    def crops(self, bgr: np.ndarray, boxes: np.ndarray) -> tuple[torch.Tensor, list[dict]]:
        """Preprocessed crops `[P, 3, 1024, 768]` and their metas."""
        xs, metas = [], []
        for box in boxes:
            data = self.pre(self.pipeline({"img": bgr, "bbox": box[None], "bbox_score": np.ones(1, np.float32)}))
            xs.append(data["inputs"])
            metas.append(data["data_samples"]["meta"])
        return torch.cat(xs), metas

    def __call__(self, bgr: np.ndarray, boxes: np.ndarray, *, flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(keypoints `[P, K, 2]` in input pixels, scores `[P, K]`) of the people in `boxes`."""
        x, metas = self.crops(bgr, boxes)
        with torch.inference_mode():
            pred = self.model(x)
            if flip:
                pred = (pred + self.model(x.flip(-1)).flip(-1)[:, self.flip]) / 2.0
        pred = pred.float().numpy()
        kps, scores = [], []
        for i, meta in enumerate(metas):
            kp, sc = self.codec.decode(pred[i])
            kp = kp / meta["input_size"] * meta["bbox_scale"] + meta["bbox_center"] - 0.5 * meta["bbox_scale"]
            kps.append(kp[0])
            scores.append(sc[0])
        return np.stack(kps).astype(np.float32), np.stack(scores).astype(np.float32)


def main() -> None:
    tree = reference_tree(Path(sys.argv[1]), COMMIT)
    bgr = cv2.imread(str(Path(sys.argv[2]) / IMAGE))  # vis_pose.py reads with cv2.imread (BGR)
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    for s in sys.argv[3:] or ("0.4b", "1b"):
        ref = f"sapiens2-pose-{s}"
        card, variant = registry.resolve("pose", ref)
        (weights,) = registry.weights(card, variant)
        model = Reference(tree, s, weights)
        kp, sc = model(bgr, BOXES)
        del model
        write(
            f"{ref}@1",
            {
                k: np.asarray(v, np.float32)
                for k, v in {"input": rgb, "boxes": BOXES, "keypoints": kp, "keypoint_scores": sc}.items()
            }
            | {"scores": sc.mean(1)},
            family="sapiens2_pose",
            upstream=f"{UPSTREAM}@{COMMIT}",
            patch=None,
            settings="CPU float32, config test_pipeline + data_preprocessor + UDPHeatmap decode, flip test off "
            f"(vis_pose.py protocol), torch {torch.__version__}",
            task="pose",
        )


if __name__ == "__main__":
    main()
