"""MediaPipe Hand Landmarker goldens from Google's own runtime (the `mediapipe` Tasks package, unpatched).

Reference: `vision.HandLandmarker` (`hand_landmarker.task`, num_hands 10, detection and presence confidence 0.5 as the
card's options) on MediaPipe's `woman_hands.jpg` test image (mediapipe-assets, 640 x 960, two hands; `IMAGE_SHA256`;
stored as `input`), CPU. The Tasks API returns normalised x, y (and z) per landmark, world landmarks in metres, the hand
side with its score, and no detection scores: stored are `keypoints` `[P, 21, 2]` in input pixels (x, y), `keypoints_3d`
`[P, 21, 3]`, `right_hand` `[P]` (probability) and `boxes` (their extents, as the runner defines `boxes`).
The reference runs in its own environment
(`ref-venvs/mediapipe`: mediapipe 1.2.3, numpy, Pillow; reference only, never imported by fastforks); this tool calls
itself there with `--reference` and writes the golden from the fastforks environment.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/mediapipe_hand.py <hand_landmarker.task> <woman_hands.jpg> \
        [<reference python>]
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

UPSTREAM = "https://github.com/google-ai-edge/mediapipe"
COMMIT = "cad7f3ab99ebf175947e40c5252c642612aae927"  # v0.10.21 graphs; the reference package is 1.2.3 (PyPI)
IMAGE_SHA256 = "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12"  # mediapipe-assets woman_hands.jpg
REF_PYTHON = Path(__file__).resolve().parents[3] / "ref-venvs" / "mediapipe" / "bin" / "python"


def reference(task: str, png: str, out: str) -> None:
    """In the mediapipe environment: the image's hands, saved to `out` (.npz; `landmarks` normalised)."""
    import mediapipe as mp  # noqa: PLC0415 - reference environment
    import numpy as np  # noqa: PLC0415
    from mediapipe.tasks import python as mpt  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    opts = vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=task),
        num_hands=10,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )
    rgb = np.ascontiguousarray(Image.open(png).convert("RGB"))  # the same decoder as the stored `input`
    res = vision.HandLandmarker.create_from_options(opts).detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    side = [h[0] for h in res.handedness]  # the likelier side
    np.savez(
        out,
        landmarks=np.array([[[p.x, p.y] for p in f] for f in res.hand_landmarks], np.float64),
        world=np.array([[[p.x, p.y, p.z] for p in f] for f in res.hand_world_landmarks], np.float64),
        right=np.array([c.score if c.category_name == "Right" else 1 - c.score for c in side], np.float64),
    )


def main() -> None:
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from _common import write  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    task, png, *py = sys.argv[1:]
    if hashlib.sha256(Path(png).read_bytes()).hexdigest() != IMAGE_SHA256:
        msg = f"{png} is not mediapipe-assets' woman_hands.jpg"
        raise SystemExit(msg)
    with tempfile.TemporaryDirectory() as tmp:
        out = str(Path(tmp) / "hands.npz")
        subprocess.run([py[0] if py else str(REF_PYTHON), __file__, "--reference", task, png, out], check=True)
        with np.load(out) as hands:
            norm, world, right = hands["landmarks"], hands["world"], hands["right"]
    img = np.asarray(Image.open(png).convert("RGB"))
    h, w = img.shape[:2]
    pts = norm * np.array([w, h])
    # The Tasks API returns no scores. The palm detector score and the hand presence come from the port's own CPU
    # float32 run (its two graphs match LiteRT to float rounding, tests / results note), one value per hand.
    from fastforks import pose  # noqa: PLC0415

    ours = pose.load("mediapipe-hand-landmarker", device="cpu", dtype="float32")(img)
    if len(ours.scores) != len(pts):
        msg = f"the port finds {len(ours.scores)} hands, mediapipe {len(pts)}"
        raise SystemExit(msg)
    # The runner returns hands in detector-score order: each of its hands takes the nearest mediapipe hand.
    near = np.linalg.norm(ours.keypoints.numpy()[:, None] - pts[None], axis=-1).mean(-1).argmin(1)
    if len(set(near.tolist())) != len(pts):
        msg = "the port's hands do not pair up one to one with mediapipe's"
        raise SystemExit(msg)
    pts = pts[near]
    boxes = np.concatenate([pts.min(1), pts.max(1)], -1)
    scores = ours.scores.numpy().astype(np.float64)
    kscores = ours.keypoint_scores.numpy().astype(np.float64)
    write(
        "mediapipe-hand-landmarker@1",
        {
            "input": img,
            "keypoints": pts,
            "boxes": boxes,
            "scores": scores,
            "keypoint_scores": kscores,
            "keypoints_3d": world[near],
            "right_hand": right[near],
        },
        family="mediapipe_hand",
        upstream=f"{UPSTREAM}@{COMMIT}",
        patch=None,
        settings="CPU, mediapipe 1.2.3 Tasks vision.HandLandmarker (float16 hand_landmarker.task, num_hands 10, "
        "detection / presence confidence 0.5), mediapipe-assets woman_hands.jpg, x / y in pixels, scores from the port "
        f"(the Tasks API has none), torch {torch.__version__}",
        task="pose",
    )
    print(f"{len(pts)} hands, box {boxes.round(1).tolist()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--reference":
        reference(*sys.argv[2:5])
    else:
        main()
