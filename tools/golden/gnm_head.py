"""Goldens of `gnm_head` and `gnm_landmarks` from Google's own code (`gnm.prediction`, unpatched; TFLite on LiteRT).

Reference: `landmarks.LandmarkModel` and `gmr.GMRModel` with `gnm.shape`'s numpy head model on scikit-image's
`astronaut.png` (public domain, NASA; `IMAGE_SHA256`; stored as `input`) with one face box, CPU. The keypoints of
`gnm-head` are the label set's vertices, projected with upstream's default camera. The reference runs in its own
environment (`ref-venvs/gnm`: LiteRT, OpenCV; never imported by fastforks); this tool calls itself there with
`--reference` and writes the goldens from the fastforks environment.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/gnm_head.py <GNM checkout> <directory of the models> <astronaut.png>

The directory of the models holds Google's `glr_head_small/`, `glr_head_large/`, `gmr_head/` and `gnm_head.npz`.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

UPSTREAM = "https://github.com/google/GNM"
COMMIT = "69a73d4e70c0daacdb2af9e71cc8e52260868781"
IMAGE_SHA256 = "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5"  # skimage data/astronaut.png
REF_PYTHON = Path(__file__).resolve().parents[3] / "ref-venvs" / "gnm" / "bin" / "python"
LABELS = Path(__file__).resolve().parents[2] / "src/fastforks/_core/labels/gnm-729.txt"
BOX = (171.3, 61.7, 274.9, 200.6)  # no side that puts thousands of crop pixels exactly on a rounding tie
LANDMARKS = {"glr_head_small": "gnm-landmarks-s", "glr_head_large": "gnm-landmarks-l"}


def reference(tree: str, models: str, png: str, out: str) -> None:
    """In the reference environment: the outputs of the three models on the image, saved to `out`/<variant>.npz."""
    sys.path.insert(0, tree)
    import cv2  # noqa: PLC0415 - reference environment
    import numpy as np  # noqa: PLC0415
    from gnm.prediction.predictors import gmr, landmarks  # noqa: PLC0415
    from gnm.prediction.predictors.core import camera, rectangle  # noqa: PLC0415
    from gnm.shape import gnm_numpy  # noqa: PLC0415

    img = cv2.cvtColor(cv2.imread(png), cv2.COLOR_BGR2RGB)
    box = np.array(BOX, np.float32)
    rect = rectangle.Rectangle(top_left=box[:2], size=box[2:] - box[:2])
    common = {"input": img, "boxes": box[None]}
    for folder, name in LANDMARKS.items():
        model = landmarks.LandmarkModel.from_custom_dir(f"{models}/{folder}")
        roi = model.roi_from_box(rect)
        crop = roi.extract_image(img, border_mode=model.border_mode)
        raw = model._run_raw_batch(crop[None], {})  # noqa: SLF001 - the public result has no variances
        sigma = np.sqrt(raw["landmarks_variances"][0].reshape(729, -1)[:, 0]) / crop.shape[0]
        np.savez(
            f"{out}/{name}.npz",
            keypoints=roi.map_roi_points_to_source(raw["landmarks_pixel"][0])[None],
            keypoint_scores=1 / (1 + sigma[None]),
            scores=1 / (1 + sigma.mean(keepdims=True)),
            **common,
        )
    model = gmr.GMRModel.from_custom_dir(f"{models}/gmr_head", signature="inference_with_camera_to_image")
    roi = model.roi_from_box(rect)
    whole = camera.PinholeIntrinsics.from_image_sizes([(img.shape[1], img.shape[0])])
    p = model.predict_from_rois([img], [roi], camera_to_image=whole.crop([roi]))
    head = gnm_numpy.GNM.from_custom_file(f"{models}/gnm_head.npz")
    pose = {"identity": p.identity[0], "expression": p.expression[0], "rotations": p.rotations[0]}
    vertices = head(**pose, translation=np.zeros(3, np.float32))
    joints = head.get_posed_joint_transforms(
        identity=p.identity[0], rotations=p.rotations[0], translation=np.zeros(3, np.float32)
    )
    index = [int(n.rpartition("-")[2]) for n in LABELS.read_text().split()]
    k = np.asarray(whole.camera_to_image)[0]
    seen = (vertices[index] + p.translation[0]) @ k.T
    np.savez(
        f"{out}/gnm-head.npz",
        keypoints=(seen[:, :2] / seen[:, 2:])[None],
        keypoint_scores=np.ones((1, len(index))),
        scores=np.ones(1),
        keypoints_3d=vertices[index][None],
        vertices=vertices[None],
        translation=p.translation,
        focal=k[:1, 0],
        shape_params=p.identity,
        expression_params=p.expression,
        joint_coords=np.asarray(joints)[None, :, :3, 3],
        local_rotations=np.stack([cv2.Rodrigues(r)[0] for r in p.rotations[0]])[None],
        **common,
    )


def main() -> None:
    import tempfile  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    from _common import reference_tree, write  # noqa: PLC0415

    repo, models, png = sys.argv[1:]
    if hashlib.sha256(Path(png).read_bytes()).hexdigest() != IMAGE_SHA256:
        msg = f"{png} is not scikit-image's astronaut.png"
        raise SystemExit(msg)
    with tempfile.TemporaryDirectory() as tmp:
        tree = str(reference_tree(Path(repo), COMMIT))
        subprocess.run([str(REF_PYTHON), __file__, "--reference", tree, models, png, tmp], check=True)
        for name in (*LANDMARKS.values(), "gnm-head"):
            write(
                f"{name}@1",
                dict(np.load(f"{tmp}/{name}.npz")),
                family="gnm_head" if name == "gnm-head" else "gnm_landmarks",
                upstream=f"{UPSTREAM}@{COMMIT}",
                patch=None,
                settings="CPU, Google's TFLite files on LiteRT (float32), skimage astronaut.png, 1 box",
                task="pose",
            )


if __name__ == "__main__":
    if sys.argv[1] == "--reference":
        reference(*sys.argv[2:6])
    else:
        main()
