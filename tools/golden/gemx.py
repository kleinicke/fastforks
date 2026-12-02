"""GEM-X Body Pose golden from NVIDIA's code, run on a Mac (network on MPS float32, SOMA on the CPU).

Reference: `NVlabs/GEM-X` at `COMMIT` (crops, camera, network, camera decode and projection), its SOMA body model in
`py-soma-x` 0.3.3 with `warp-lang`, the checkpoint `nvidia/GEM-X` and the assets of `nvidia/SOMA-X`, and OpenCV 4.10
for upstream's crops. The model is NVIDIA's; this file only loads the checkpoint with `weights_only=True` and runs
SOMA and the camera on the CPU, the network on MPS (instead of `.cuda()`).

Input: scikit-image's `camera.png` (CC0, Lav Varshney; `IMAGE_SHA256`), grey repeated to RGB, one person box `BOX`,
squared with upstream's `square_crops`. Stored scores are 1: the network predicts none.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/gemx.py --upstream GEMX_CHECKOUT --weights DIR [--image camera.png]

`DIR` holds `gem-x/body_s240000.ckpt` and `soma-x/` (the SOMA-X assets). Needs upstream's own dependencies next to
torch (py-soma-x 0.3.3, warp-lang, usd-core, trimesh, einops, transformers).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from _common import reference_tree, write

UPSTREAM = "https://github.com/NVlabs/GEM-X"
COMMIT = "4aef1452e5df171deff4f293c08e643eb450981e"
IMAGE_SHA256 = "b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a"  # skimage data/camera.png
BOX = np.array([[0.0, 62.0, 335.0, 510.0]], dtype=np.float32)
DEVICE = "mps"


def main() -> None:  # noqa: PLR0915 - one linear recipe
    """Run upstream on the golden input and write the golden."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()

    import cv2  # noqa: PLC0415

    if not cv2.__version__.startswith("4.10"):
        msg = f"OpenCV {cv2.__version__}, the golden pins 4.10"
        raise SystemExit(msg)
    png = args.image
    if png is None:
        import skimage  # noqa: PLC0415

        png = Path(skimage.data.__file__).parent / "camera.png"
    if hashlib.sha256(png.read_bytes()).hexdigest() != IMAGE_SHA256:
        msg = f"{png} is not scikit-image's camera.png"
        raise SystemExit(msg)
    image = np.ascontiguousarray(cv2.cvtColor(cv2.imread(str(png), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))

    sys.path.insert(0, str(reference_tree(args.upstream, COMMIT)))
    from gem.common.detectors.tracks import square_crops  # noqa: PLC0415
    from gem.pose.api import body_config, build_pose_model, convert_pose_state_dict  # noqa: PLC0415
    from gem.pose.data.crop import prepare_pose_batch  # noqa: PLC0415
    from gem.pose.geometry.body import BodyGeometry  # noqa: PLC0415
    from gem.pose.predictor import PoseInferenceConfig, PosePredictor  # noqa: PLC0415

    release = body_config()
    state = torch.load(args.weights / "gem-x" / "body_s240000.ckpt", map_location="cpu", weights_only=True, mmap=True)
    state = convert_pose_state_dict(state.get("state_dict", state), task="body")
    with torch.device("meta"):
        model = build_pose_model(release)
    if any(".encoder.model.layer." in n for n in model.state_dict()):  # transformers 5 nests the layers
        state = {n.replace("backbone.encoder.layer.", "backbone.encoder.model.layer."): v for n, v in state.items()}
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model = model.to(DEVICE).eval()

    geometry = BodyGeometry(
        args.weights / "soma-x",
        device="cpu",
        scale_parameterization=release.head.get("scale_parameterization", "packed"),
    )
    camera = {k: v for k, v in (release.conditioning or {}).items() if k in ("camera_mode", "focal_length")}
    camera |= {k: v for k, v in (release.conditioning or {}).items() if k == "focal_length_mode"}
    predictor = PosePredictor(model, geometry, PoseInferenceConfig(**(camera | release.inference)))

    squares = square_crops(BOX)
    batch = prepare_pose_batch(image, squares, image_size=predictor.config.image_size)
    with torch.inference_mode():
        head = model({k: v.to(DEVICE) for k, v in batch.items()})
        parameters = {k: v.cpu() for k, v in head.parameters.items()}
        head = dataclasses.replace(head, pred_cam=head.pred_cam.cpu(), parameters=parameters)
        p = predictor._decode_prediction(head, batch)  # noqa: SLF001 - upstream's decode, on the CPU

    count = len(BOX)
    translation = p.camera_translation
    rotations = torch.cat(
        (parameters["global_orient"].reshape(count, 1, 3, 3), parameters["body_pose"].reshape(count, -1, 3, 3)), 1
    )
    maps = {
        "keypoints": p.keypoints_2d,
        "keypoints_3d": p.joints_camera - translation[:, None],
        "vertices": p.vertices_camera - translation[:, None],
        "translation": translation,
        "focal": p.intrinsics[:, 0, 0],
        "local_rotations": rotations,
        "shape_params": parameters["identity_coeffs"],
        "scale_params": parameters["scale_params"],
    }
    maps = {k: v.numpy() for k, v in maps.items()}
    maps |= {"input": image, "boxes": BOX, "scores": np.ones(count)}
    maps["keypoint_scores"] = np.ones((count, maps["keypoints"].shape[1]))
    write(
        "gem-x-body@1",
        {k: np.asarray(v, np.float32) for k, v in maps.items()},
        family="gemx",
        upstream=f"{UPSTREAM}@{COMMIT}",
        patch=None,
        settings=f"network MPS float32, SOMA (py-soma-x 0.3.3) and camera on the CPU, OpenCV {cv2.__version__}, "
        f"skimage camera.png, 1 box, torch {torch.__version__}",
        task="pose",
    )


if __name__ == "__main__":
    main()
