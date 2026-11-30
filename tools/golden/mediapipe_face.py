"""MediaPipe Face Landmarker goldens from Google's own runtime (the `mediapipe` Tasks package, unpatched).

Reference: `vision.FaceLandmarker` (`face_landmarker.task`, num_faces 10, detection and presence confidence 0.5 as the
card's options) on scikit-image's `astronaut.png` (public domain, NASA; `IMAGE_SHA256`; stored as `input`), CPU. The
Tasks API returns normalised x, y (and z) per landmark and no scores: stored are `keypoints` `[P, 478, 2]` in input
pixels (x, y) and `boxes` (their extents, as the runner defines `boxes`). The reference runs in its own environment
(`ref-venvs/mediapipe`: mediapipe 1.2.3, numpy, OpenCV; reference only, never imported by fastforks); this tool calls
itself there with `--reference` and writes the golden from the fastforks environment.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/mediapipe_face.py <face_landmarker.task> <astronaut.png> \
        [<reference python>]
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

UPSTREAM = "https://github.com/google-ai-edge/mediapipe"
COMMIT = "cad7f3ab99ebf175947e40c5252c642612aae927"  # v0.10.21 graphs; the reference package is 1.2.3 (PyPI)
IMAGE_SHA256 = "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"  # skimage data/astronaut.png
REF_PYTHON = Path(__file__).resolve().parents[3] / "ref-venvs" / "mediapipe" / "bin" / "python"


def reference(task: str, png: str, out: str) -> None:
    """In the mediapipe environment: the landmarks `[P, 478, 2]` (normalised) of the image, saved to `out` (.npy)."""
    import cv2  # noqa: PLC0415 - reference environment
    import mediapipe as mp  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    from mediapipe.tasks import python as mpt  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415

    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=task),
        num_faces=10,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    rgb = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
    res = vision.FaceLandmarker.create_from_options(opts).detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    np.save(out, np.array([[[p.x, p.y] for p in f] for f in res.face_landmarks], np.float64))


def main() -> None:
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from _common import write  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    task, png, *py = sys.argv[1:]
    if hashlib.sha256(Path(png).read_bytes()).hexdigest() != IMAGE_SHA256:
        msg = f"{png} is not scikit-image's astronaut.png"
        raise SystemExit(msg)
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "lm.npy")
        subprocess.run([py[0] if py else str(REF_PYTHON), __file__, "--reference", task, png, out], check=True)
        norm = np.load(out)
    img = np.asarray(Image.open(png).convert("RGB"))
    h, w = img.shape[:2]
    pts = norm * np.array([w, h])
    pts = pts[np.argsort(-(np.ptp(pts[..., 0], 1) * np.ptp(pts[..., 1], 1)), kind="stable")]  # largest face first
    boxes = np.concatenate([pts.min(1), pts.max(1)], -1)
    # The Tasks API returns no scores. The detector score and the mesh presence come from the port's own CPU float32
    # run (its two graphs match LiteRT to float rounding, tests / results note), one value per face, largest first.
    from fastforks import pose  # noqa: PLC0415

    ours = pose.load("mediapipe-face-landmarker", device="cpu", dtype="float32")(img)
    if len(ours.scores) != len(pts):
        msg = f"the port finds {len(ours.scores)} faces, mediapipe {len(pts)}"
        raise SystemExit(msg)
    scores = ours.scores.numpy().astype(np.float64)
    kscores = ours.keypoint_scores.numpy().astype(np.float64)
    write(
        "mediapipe-face-landmarker@1",
        {"input": img, "keypoints": pts, "boxes": boxes, "scores": scores, "keypoint_scores": kscores},
        family="mediapipe_face",
        upstream=f"{UPSTREAM}@{COMMIT}",
        patch=None,
        settings="CPU, mediapipe 1.2.3 Tasks vision.FaceLandmarker (float16 face_landmarker.task, num_faces 10, "
        f"detection / presence confidence 0.5), skimage astronaut.png, x / y in pixels, scores from the port (the Tasks API has none), torch {torch.__version__}",  # noqa: E501
        task="pose",
    )
    print(f"{len(pts)} faces, box {boxes.round(1).tolist()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--reference":
        reference(*sys.argv[2:5])
    else:
        main()
