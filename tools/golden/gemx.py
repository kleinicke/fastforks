"""GEM-X Body Pose golden: the library's own portable runner on the CPU in float32 (a port self-reference).

NVIDIA's code (`NVlabs/GEM-X`) is not run here: the golden pins this port's float32 output, so a change to the kernels
or to a half-precision path shows up as a deviation. The port was compared with NVIDIA's code and with `py-soma-x`
0.3.3 on a Mac (float32 within 2e-5 in the backbone features, 2e-6 in the head outputs, 3.6e-6 m in the SOMA joints
and vertices; `docs/plans/body-ports.md`).

Input: scikit-image's `camera.png` (CC0, Lav Varshney; `IMAGE_SHA256`), grey repeated to RGB, one person box `BOX`.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/gemx.py [--image camera.png]

Weights: `FASTFORKS_WEIGHTS_PATH` or the cache (the five files of `gem-x-body@1`).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from _common import write

import fastforks
from fastforks import pose

UPSTREAM = "https://github.com/NVlabs/GEM-X"
COMMIT = "4aef1452e5df171deff4f293c08e643eb450981e"
IMAGE_SHA256 = "b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a"  # skimage data/camera.png
BOX = np.array([[0.0, 62.0, 335.0, 510.0]], dtype=np.float32)
REF = "gem-x-body@1"
OUTPUTS = (
    "keypoints", "keypoint_scores", "scores", "keypoints_3d", "vertices", "translation", "focal", "scale_params",
    "shape_params", "joint_coords", "joint_rotations",
)  # fmt: skip


def main() -> None:
    """Run the portable runner on the golden input and write the golden."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, required=True, help="scikit-image's data/camera.png")
    args = parser.parse_args()
    if hashlib.sha256(args.image.read_bytes()).hexdigest() != IMAGE_SHA256:
        msg = f"{args.image} is not scikit-image's camera.png"
        raise SystemExit(msg)
    from PIL import Image  # noqa: PLC0415

    image = np.ascontiguousarray(np.asarray(Image.open(args.image).convert("RGB")))
    model = pose.load(REF, mode="portable", device="cpu", dtype="float32")
    result = model(image, boxes=BOX)
    maps = {"input": image, "boxes": BOX} | {k: np.asarray(getattr(result, k), np.float32) for k in OUTPUTS}
    write(
        REF,
        maps,
        family="gemx",
        upstream=f"{UPSTREAM}@{COMMIT}",
        patch=None,
        settings=f"fastforks portable runner (self-reference), CPU float32, skimage camera.png, "
        f"1 box, torch {torch.__version__}, fastforks {fastforks.__version__}",
        task="pose",
    )


if __name__ == "__main__":
    main()
