"""NLF-L crop model golden from upstream's code, network in float32 on the CPU.

Reference: `isarandi/nlf` at `COMMIT` (EfficientNetV2-L with its centred-stride padding, the localizer field, and the
multi-person model's crop pipeline: linear-light fp16 pyramid warp, decode, absolute reconstruction) with the released
`nlf_l_crop_0.3.2.patch4.pt` and the constants of `nlf_data_files.zip`. This file only loads the checkpoint with
`weights_only=True`, replaces upstream's training-only imports with empty stand-ins, and runs the backbone in float32.
The released export leaves `pad_white_pixels` off. Queried points: the 24 SMPL joints (`canonical_joints/smpl.npy`).

Input: scikit-image's `camera.png` (CC0, Lav Varshney; `IMAGE_SHA256`), grey repeated to RGB, one person box `BOX`,
upstream's default 55 degree field of view, one augmentation.

    FASTFORKS_GOLDEN_PATH=... python -I tools/golden/nlf.py --upstream NLF_CHECKOUT --weights FILE --constants DIR \
        --image camera.png

`DIR` holds `canonical_nodes3.npy`, `canonical_eigval3.npy` and `canonical_joints/smpl.npy`. Needs torch and
torchvision.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import reference_tree, write

UPSTREAM = "https://github.com/isarandi/nlf"
COMMIT = "29046738a8101c15dc366ab45945b45e40debf17"
IMAGE_SHA256 = "b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a"  # skimage data/camera.png
BOX = np.array([[0.0, 62.0, 335.0, 510.0]], dtype=np.float32)  # (x0, y0, x1, y1)
FLAGS = {  # config/nlf_l.yaml, and nlf/pt/init.py's defaults
    "proc_side": 384,
    "stride_train": 32,
    "stride_test": 32,
    "centered_stride": True,
    "backbone_link_dim": 512,
    "field_hidden_size": 384,
    "field_hidden_layers": 1,
    "field_posenc_dim": 1024,
    "depth": 8,
    "box_size_m": 2.2,
    "uncert_bias": 0.0,
    "uncert_bias2": 0.001,
    "fix_uncert_factor": False,
    "weak_perspective": False,
    "mix_3d_inside_fov": 0.5,
}


def stand_ins(constants: Path) -> None:
    """Register empty modules for the packages upstream imports but inference never calls."""

    def module(name: str, **attributes: object) -> types.ModuleType:
        m = types.ModuleType(name)
        m.__dict__.update(attributes)
        sys.modules[name] = m
        return m

    module("simplepyutils", FLAGS=types.SimpleNamespace(**FLAGS))
    layers = module("florch.layers", BatchRenorm2d=type("BatchRenorm2d", (nn.Module,), {}))
    module("florch", layers=layers)
    body = module("smplfitter.pt", BodyModel=object, BodyFitter=object)
    module("smplfitter", pt=body)
    module("nlf.paths", PROJDIR=str(constants), DATA_ROOT=str(constants))


def reference(upstream: Path, weights_file: Path, constants: Path) -> tuple[nn.Module, type, torch.Tensor]:
    """Upstream's crop model (CPU, float32), the `_estimate_poses_batched` host class and the 24 SMPL joints."""
    stand_ins(constants.resolve())
    sys.path.insert(0, str(reference_tree(upstream, COMMIT)))
    from nlf.pt.backbones import efficientnet  # noqa: PLC0415
    from nlf.pt.models import field, nlf_model  # noqa: PLC0415
    from nlf.pt.multiperson import multiperson_model as multi  # noqa: PLC0415
    from nlf.pt.multiperson import warping  # noqa: PLC0415

    def grid_sample(image: torch.Tensor, grid: torch.Tensor, **options: object) -> torch.Tensor:
        # float16 grid_sample on the CPU returns wrong values (torch 2.14.1, arm64): sample in float32
        return functional.grid_sample(image.float(), grid.float(), **options).to(image.dtype)

    warping.F = types.SimpleNamespace(grid_sample=grid_sample, avg_pool2d=functional.avg_pool2d)

    norm = functools.partial(nn.BatchNorm2d, eps=1e-3)

    class Crop(nn.Module):
        """`NLFModel` without its training state (canonical points and the pickled joint names)."""

        input_resolution = FLAGS["proc_side"]
        predict_multi_same_weights = nlf_model.NLFModel.predict_multi_same_weights

        def __init__(self) -> None:
            super().__init__()
            features = efficientnet.efficientnet_v2_l(norm_layer=norm, weights=None).features
            self.backbone = nn.Sequential(efficientnet.PreprocLayer(), features)
            self.heatmap_head = nlf_model.LocalizerHead(field.build_field(), norm, in_channels=1280)

        def get_features(self, crops: torch.Tensor) -> torch.Tensor:
            return nlf_model.NLFModel.get_features(self, crops.to(next(self.parameters()).dtype))

    state = torch.load(weights_file, map_location="cpu", weights_only=True, mmap=True)
    state = {k: v for k, v in state.items() if not k.startswith("canonical_")}
    crop = Crop()
    crop.load_state_dict(state, strict=True)
    crop.eval()

    class Multi:
        """The parts of `MultipersonNLF` the pose estimate uses (its constructor wants SMPL body models)."""

        crop_model = crop
        pad_white_pixels = False
        _estimate_poses_batched = multi.MultipersonNLF._estimate_poses_batched  # noqa: SLF001
        _predict_in_batches = multi.MultipersonNLF._predict_in_batches  # noqa: SLF001
        _predict_single_batch = multi.MultipersonNLF._predict_single_batch  # noqa: SLF001
        _get_crops = multi.MultipersonNLF._get_crops  # noqa: SLF001
        _get_new_rotation_and_scale = multi.MultipersonNLF._get_new_rotation_and_scale  # noqa: SLF001
        _predict_empty = multi.MultipersonNLF._predict_empty  # noqa: SLF001

    joints = torch.from_numpy(np.load(constants / "canonical_joints" / "smpl.npy", allow_pickle=False))
    return crop, Multi, joints


def field_weights(crop: nn.Module, joints: torch.Tensor) -> dict[str, torch.Tensor]:
    """The localizer field's output weights of the joints, on the device of `crop` (once per model, as upstream)."""
    with torch.inference_mode():
        weights = crop.heatmap_head.get_weights_for_canonical_points(joints.to(next(crop.parameters()).device).float())
        return {k: v.float() for k, v in weights.items()}  # upstream's float16 rounding, float32 arithmetic


def estimate(host: type, weights: dict[str, torch.Tensor], images: torch.Tensor, boxes: list[torch.Tensor]) -> dict:
    """Upstream's pose estimate of `images` `[N, 3, H, W]` uint8 and `boxes` (per image `[P, 5]` x, y, w, h, score)."""
    with torch.inference_mode():
        return host()._estimate_poses_batched(  # noqa: SLF001 - upstream's pipeline
            images,
            boxes,
            weights,
            None,
            None,
            None,
            None,
            55.0,
            64,
            1,
            1,
            25.0,
            False,  # noqa: FBT003
        )


def main() -> None:
    """Run upstream on the golden input and write the golden."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--constants", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    from PIL import Image  # noqa: PLC0415

    if hashlib.sha256(args.image.read_bytes()).hexdigest() != IMAGE_SHA256:
        msg = f"{args.image} is not scikit-image's camera.png"
        raise SystemExit(msg)
    image = np.asarray(Image.open(args.image).convert("RGB")).copy()

    crop, host, joints = reference(args.upstream, args.weights, args.constants)
    x0, y0, x1, y1 = BOX[0]
    boxes = [torch.tensor([[x0, y0, x1 - x0, y1 - y0, 1.0]], dtype=torch.float32)]
    images = torch.from_numpy(image).permute(2, 0, 1)[None]
    result = estimate(host, field_weights(crop, joints), images, boxes)

    poses = result["poses3d"][0].numpy().astype(np.float64) / 1000  # camera frame, metres
    uncertainty = result["uncertainties"][0].numpy().astype(np.float32)
    scores = np.exp(-uncertainty)
    translation = poses[:, 0]
    height, width = image.shape[:2]
    maps = {
        "input": image,
        "boxes": BOX,
        "keypoints": result["poses2d"][0].numpy(),
        "keypoints_3d": poses - translation[:, None],
        "translation": translation,
        "focal": np.full(len(BOX), max(height, width) / (2 * np.tan(np.radians(55.0) / 2))),
        "keypoint_uncertainties": uncertainty,
        "keypoint_scores": scores,
        "scores": scores.mean(1),
    }
    for name, value in maps.items():
        if name != "input":
            print(name, np.round(np.asarray(value, np.float64), 4).tolist())
    write(
        "nlf-l@1",
        {k: np.asarray(v, np.float32) for k, v in maps.items()},
        family="nlf",
        upstream=f"{UPSTREAM}@{COMMIT}",
        patch=None,
        settings="CPU, network float32 with upstream's float16-rounded localizer weights, "
        "the float16 crop sampled in float32, pad_white_pixels off, "
        f"24 SMPL joints, 55 degree field of view, skimage camera.png, 1 box, torch {torch.__version__}",
        task="pose",
    )


if __name__ == "__main__":
    main()
