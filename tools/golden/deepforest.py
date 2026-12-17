"""DeepForest goldens from DeepForest's network and torchvision's own detector code.

Reference: DeepForest's `RetinaNetHub` is torchvision's `RetinaNet` over the `retinanet_resnet50_fpn` backbone
(`src/deepforest/models/retinanet.py` at `COMMIT`); installing the package pulls in lightning, pandas and more, so this
tool builds that exact network with torchvision's constructors instead: `resnet50(norm_layer=FrozenBatchNorm2d)`
(what `retinanet_resnet50_fpn` builds once a backbone weights argument is given; none is downloaded here), the
`_resnet_fpn_extractor` with `returned_layers=[2, 3, 4]` and `LastLevelP6P7(256, 256)`, `RetinaNet(num_classes=1,
nms_thresh=0.05, score_thresh=0.1, detections_per_img=300, topk_candidates=1000)` (the package's `config.yaml`). The
checkpoint's `model.` prefix is stripped, as `RetinaNetHub._strip_legacy_prefix` does, and loaded strictly. The
detector is called as `predict_step` does: `model([image])` in eval mode on the image divided by 255 (a float32
channels-first tensor: `SingleImage` with a patch as large as the image), torchvision's
`GeneralizedRCNNTransform` doing the resize, normalisation and padding. CPU float32 on DeepForest's own test images
(`src/deepforest/data/OSBS_029.png` for the trees, `AWPE Pigeon Lake 2020 DJI_0005.JPG` for the birds; NEON imagery
and a drone survey, from the repository at `COMMIT`). Detections with a score of at least the midpoint of the widest
gap between consecutive scores whose midpoint is in `GAP_RANGE` are kept (the ref's `options` in golden.toml, which
the test loads with), so fp16 GPU runs keep the same set. Stored: the input image (`input`, RGB), boxes (input
pixels), scores and labels, as float32.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/deepforest.py [deepforest-tree ...]
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from typing import Any

import numpy as np
import torch
from _common import goldens, write
from PIL import Image

from fastforks._core import registry
from fastforks._core.checkpoint import load_state_dict

FAMILY = "deepforest"
UPSTREAM = "https://github.com/weecology/DeepForest"
COMMIT = "9c063ecd712b43cd78f56f1e96528fc2a9db14b4"
IMAGES = {  # variant -> (file of src/deepforest/data at COMMIT, git blob size, sha256, score-threshold range)
    "deepforest-tree": ("OSBS_029.png", 412520, "", (0.15, 0.7)),
    "deepforest-bird": ("AWPE Pigeon Lake 2020 DJI_0005.JPG", 588566, "", (0.15, 0.7)),
}
CONFIG = {"nms_thresh": 0.05, "score_thresh": 0.1, "detections_per_img": 300, "topk_candidates": 1000}  # config.yaml


def fetch(name: str) -> bytes:
    """A file of DeepForest's data folder at `COMMIT` (through the GitHub API)."""
    path = f"src/deepforest/data/{name}".replace(" ", "%20")
    cmd = [
        "gh",
        "api",
        f"repos/weecology/DeepForest/contents/{path}?ref={COMMIT}",
        "-H",
        "Accept: application/vnd.github.raw",
    ]
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def reference(card: Any, variant: Any) -> torch.nn.Module:  # noqa: ANN401 - registry records
    """The reference detector (CPU, float32, eval) with the variant's checkpoint loaded strictly."""
    from torchvision.models import resnet50  # noqa: PLC0415
    from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor  # noqa: PLC0415
    from torchvision.models.detection.retinanet import RetinaNet  # noqa: PLC0415
    from torchvision.ops import FrozenBatchNorm2d  # noqa: PLC0415
    from torchvision.ops.feature_pyramid_network import LastLevelP6P7  # noqa: PLC0415

    backbone = _resnet_fpn_extractor(
        resnet50(weights=None, norm_layer=FrozenBatchNorm2d),
        5,
        returned_layers=[2, 3, 4],
        extra_blocks=LastLevelP6P7(256, 256),
    )
    model = RetinaNet(backbone, num_classes=1, **CONFIG).eval()
    (ckpt,) = registry.weights(card, variant)
    state = load_state_dict(ckpt, strip="model.")
    model.load_state_dict(state, strict=True)
    return model


def detect(model: torch.nn.Module, rgb: np.ndarray) -> tuple[torch.Tensor, ...]:
    """Boxes (input pixels), scores and labels of `predict_step` on an RGB uint8 image."""
    x = torch.from_numpy(rgb.astype("float32") / 255.0).permute(2, 0, 1)
    with torch.inference_mode():
        (det,) = model([x])
    return det["boxes"], det["scores"], det["labels"]


def main() -> None:
    for card, variant in registry.cards("detection").values():
        if card.family != FAMILY or (sys.argv[1:] and variant.id not in sys.argv[1:]):
            continue
        name, size, _, gap = IMAGES[variant.id]
        raw = fetch(name)
        if len(raw) != size:
            msg = f"{name}: {len(raw)} bytes, expected {size}"
            raise SystemExit(msg)
        import io  # noqa: PLC0415

        img = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        boxes, scores, labels = (t.numpy() for t in detect(reference(card, variant), img))
        s = np.sort(scores)[::-1]
        mid = (s[:-1] + s[1:]) / 2
        i = int(np.argmax(np.where((mid >= gap[0]) & (mid <= gap[1]), s[:-1] - s[1:], -1)))
        threshold = round(float(mid[i]), 3)
        keep = scores >= threshold
        ref = f"{variant.id}@{variant.revision}"
        maps = {"input": img, "boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}
        write(
            ref,
            {k: np.asarray(v, np.float32) for k, v in maps.items()},
            family=FAMILY,
            upstream=f"{UPSTREAM}@{COMMIT}",
            patch=None,
            settings=f"CPU float32, torchvision RetinaNet as RetinaNetHub (config.yaml: NMS {CONFIG['nms_thresh']}, "
            f"detections {CONFIG['detections_per_img']}), DeepForest data/{name} "
            f"(sha256 {hashlib.sha256(raw).hexdigest()[:12]}) "
            f"as RGB / 255, score threshold {threshold}, torch {torch.__version__}",
            task="detection",
        )
        store = goldens.load(FAMILY, "detection")
        store["refs"][ref]["options"] = [["score_threshold", threshold]]  # the test loads with these
        goldens.dump(FAMILY, store, "detection")
        print(f"  {ref}: {int(keep.sum())} kept of {len(scores)}, gap {s[i]:.3f} / {s[i + 1]:.3f}")


if __name__ == "__main__":
    main()
