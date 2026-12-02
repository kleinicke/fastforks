"""RT-DETRv4 goldens (the `rtdetrv4-*-coco` variants of the D-FINE family) from the official RT-DETRv4 code.

Reference: RT-DETRs/RT-DETRv4 at `COMMIT` (`configs/rtv4/rtv4_hgnetv2_<size>_coco.yml`, the authors'
checkpoints' EMA weights, `model.deploy()`), CPU float32, on scikit-image's `coffee.png` (`IMAGE_SHA256`) resized to
640 x 640 with PIL bilinear, values in [0, 1] (the official deploy input), and the RT-DETR postprocess (the 300 best of
the 300 x 80 sigmoid scores, boxes centre / size -> corners times the image size). Detections with a score of at least
the variant's `THRESHOLDS` entry (mid-gap) are kept, sorted by score; stored as in tools/golden/dfine.py.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/rtdetrv4.py RTV4_SRC WEIGHTS_DIR COFFEE_PNG SIZE  # s m l x

One size per process (the config registry keeps the first model's settings). RTV4_SRC is a checkout of the
RT-DETRv4 repository at `COMMIT` (its imports need tensorboard, faster-coco-eval and calflops);
WEIGHTS_DIR holds `rtv4_hgnetv2_<size>_coco.pth` (the card's weight files).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from _common import goldens, write
from PIL import Image

UPSTREAM = "https://github.com/RT-DETRs/RT-DETRv4"
COMMIT = "55fefaaed7efe2a5f72d0a18fd4e05965e35c292"
IMAGE_SHA256 = "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7"  # skimage 0.26 data/coffee.png
THRESHOLDS = {"s": 0.52, "m": 0.67, "l": 0.36, "x": 0.37}  # per variant: mid-gap of the scores around the cut


def main() -> None:
    src, weights, png = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if hashlib.sha256(png.read_bytes()).hexdigest() != IMAGE_SHA256:
        msg = f"{png} is not scikit-image's coffee.png"
        raise SystemExit(msg)
    sys.path.insert(0, str(src))
    from engine.core import YAMLConfig  # noqa: PLC0415

    img = Image.open(png).convert("RGB")
    x = torch.from_numpy(np.asarray(img.resize((640, 640), Image.Resampling.BILINEAR)).copy()).permute(2, 0, 1)[None]
    for key in sys.argv[4:5]:  # one size per process: the config registry keeps the first model's settings
        ref = f"rtdetrv4-{key}-coco"
        cfg = YAMLConfig(str(src / f"configs/rtv4/rtv4_hgnetv2_{key}_coco.yml"))
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        model = cfg.model
        model.load_state_dict(torch.load(weights / f"rtv4_hgnetv2_{key}_coco.pth", map_location="cpu")["ema"]["module"])
        model = model.deploy().eval()
        with torch.inference_mode():
            out = model(x.float() / 255)
        scores, idx = out["pred_logits"].sigmoid()[0].flatten().topk(300)
        labels, query = idx % 80, idx // 80
        cx, cy, bw, bh = out["pred_boxes"][0][query].unbind(-1)
        boxes = torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * torch.tensor(
            [img.width, img.height, img.width, img.height]
        )
        threshold = THRESHOLDS[key]
        keep = scores >= threshold
        maps = {
            "input": np.asarray(img),
            "boxes": boxes[keep].numpy(),
            "scores": scores[keep].numpy(),
            "labels": labels[keep].numpy(),
        }
        write(
            f"{ref}@1",
            {k: v.astype(np.float32) for k, v in maps.items()},
            family="dfine",
            upstream=f"{UPSTREAM}@{COMMIT}",
            patch=None,
            settings=f"CPU float32, RT-DETRv4 deploy model + RT-DETR postprocess, 640x640 PIL bilinear, skimage coffee.png, "  # noqa: E501
            f"score threshold {threshold}, torch {torch.__version__}",
            task="detection",
        )
        store = goldens.load("dfine", "detection")
        store["refs"][f"{ref}@1"]["options"] = [["score_threshold", threshold]]  # the test loads with these
        goldens.dump("dfine", store, "detection")
        near = np.sort(scores.numpy())[::-1]
        n = int(keep.sum())
        print(f"  {ref}: {n} kept, scores around the cut {np.round(near[max(0, n - 2) : n + 3], 3)}")


if __name__ == "__main__":
    main()
