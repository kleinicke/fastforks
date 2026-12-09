"""SAM 3D Body golden from Meta's code, run on a Mac (MPS float32, MHR on the CPU).

`SAM3D_GOLDEN_DEVICE=cpu` runs everything on the CPU.

Reference: `facebookresearch/sam-3d-body` at `COMMIT` with its backbone from `facebookresearch/dinov3` at
`DINOV3_COMMIT`, the gated checkpoint `facebook/sam-3d-body-dinov3`, and OpenCV 4.10 for upstream's crops (OpenCV 5
warps in float and gives crops up to 3 grey levels off). The model is Meta's; this file only replaces what a Mac
without the training stack lacks: `.cuda()` and the "cuda" device (MPS), the training-only imports, the torch.hub
fetch of DINOv3 (its builder from the checkout; `hubconf.py` imports tasks that need more packages), and MHR's
TorchScript on the CPU (float64 kinematics).

Input: scikit-image's `camera.png` (CC0, Lav Varshney; `IMAGE_SHA256`), grey repeated to RGB, one person box `BOX`.
Not stored: `pred_global_rots` (upstream keeps the rotations from before the hand results are merged, so they do not
belong to the returned mesh) and a confidence (the network predicts none: the library returns 1, stored as such).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/sam3dbody.py --upstream SAM3D_CHECKOUT --dinov3 DINOV3_CHECKOUT \
        --weights SNAPSHOT_DIR [--image camera.png]

Needs upstream's own dependencies (omegaconf, yacs, einops, roma) next to torch.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from _common import reference_tree, write
from torch import nn

UPSTREAM = "https://github.com/facebookresearch/sam-3d-body"
COMMIT = "b5c765a0d89d789985e186d396315e7590887b94"
DINOV3_COMMIT = "6876159a11b4df116f30f667f8c9888617df0751"
IMAGE_SHA256 = "b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a"  # skimage data/camera.png
BOX = np.array([[0.0, 62.0, 335.0, 510.0]], dtype=np.float32)
DEVICE = os.environ.get("SAM3D_GOLDEN_DEVICE", "mps")  # "cpu" on a machine without MPS (float32 either way)
OUTPUTS = {  # library output: upstream's key
    "keypoints": "pred_keypoints_2d",
    "keypoints_3d": "pred_keypoints_3d",
    "vertices": "pred_vertices",
    "translation": "pred_cam_t",
    "focal": "focal_length",
    "global_rot": "global_rot",
    "body_pose": "body_pose_params",
    "hand_pose": "hand_pose_params",
    "scale_params": "scale_params",
    "shape_params": "shape_params",
    "expression_params": "expr_params",
    "model_params": "mhr_model_params",
    "joint_coords": "pred_joint_coords",
}


class _Anything:
    def __init__(self, *_: object, **__: object) -> None:
        pass


class _LightningModule(nn.Module):
    def save_hyperparameters(self, *_: object, **__: object) -> None:
        pass

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


class _CpuMhr(nn.Module):
    """MHR on the CPU: its forward kinematics runs in float64, which MPS does not have."""

    def __init__(self, script: torch.nn.Module) -> None:
        super().__init__()
        self.inner = [script]

    def forward(self, *args: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.inner[0](*(a.cpu().float() for a in args))
        return tuple(o.float().to(args[0].device) for o in out)


def _stub(name: str, **attrs: object) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


def _shim(dinov3: Path) -> None:
    loggers = _stub("pytorch_lightning.loggers", TensorBoardLogger=_Anything, WandbLogger=_Anything)
    utilities = _stub("pytorch_lightning.utilities", rank_zero_only=lambda f: f)
    callbacks = types.SimpleNamespace(ModelCheckpoint=_Anything)
    _stub(
        "pytorch_lightning",
        LightningModule=_LightningModule,
        loggers=loggers,
        utilities=utilities,
        callbacks=callbacks,
    )
    _stub("wandb")
    _stub("braceexpand", braceexpand=None)
    here = Path(__file__).resolve().parent  # this directory's `dinov3.py` (a golden tool) would hide the package
    sys.path[:] = [str(dinov3), *(p for p in sys.path if Path(p).resolve() != here)]
    from dinov3.hub import backbones  # noqa: PLC0415

    def hub_load(repo: str, name: str, *_: object, source: str | None = None, **kwargs: object) -> nn.Module:
        assert repo == "facebookresearch/dinov3", (repo, source)  # noqa: S101
        return getattr(backbones, name)(**kwargs)

    load, jit_load = torch.load, torch.jit.load

    def safe_load(*args: object, **kwargs: object) -> object:
        return load(*args, **(kwargs | {"weights_only": True, "mmap": True}))  # 16 GB Mac: not twice in memory

    torch.hub.load = hub_load
    torch.load = safe_load
    torch.jit.load = lambda path, **_: _CpuMhr(jit_load(path, map_location="cpu"))
    torch.Tensor.cuda = lambda self, *_, **__: self.to(DEVICE)
    os.environ["MOMENTUM_ENABLED"] = "0"


def _to_mps(arch: types.ModuleType, estimator: types.ModuleType) -> None:
    recurse = arch.recursive_to

    def to(x: object, target: object) -> object:
        if not (isinstance(target, str) and target == "cuda"):
            return recurse(x, target)
        if isinstance(x, dict):
            return {k: to(v, target) for k, v in x.items()}
        if isinstance(x, list):
            return [to(v, target) for v in x]
        if isinstance(x, torch.Tensor):
            return x.to(DEVICE, torch.float32) if x.dtype == torch.float64 else x.to(DEVICE)
        return x

    arch.recursive_to = estimator.recursive_to = to


def main() -> None:
    """Run upstream on the golden input and write the golden."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--dinov3", type=Path, required=True)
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

    _shim(args.dinov3.resolve())
    sys.path.insert(0, str(reference_tree(args.upstream, COMMIT)))
    import sam_3d_body  # noqa: PLC0415
    from sam_3d_body.models.meta_arch import base_model  # noqa: PLC0415
    from sam_3d_body.models.meta_arch import sam3d_body as arch  # noqa: PLC0415

    base_model.BaseModel.convert_to_fp16 = lambda _: torch.float32
    _to_mps(arch, sys.modules["sam_3d_body.sam_3d_body_estimator"])
    model, cfg = sam_3d_body.load_sam_3d_body(
        str(args.weights / "model.ckpt"), device=DEVICE, mhr_path=str(args.weights / "assets" / "mhr_model.pt")
    )
    model.backbone_dtype = torch.float32
    model.backbone.float()
    assert type(model.backbone.encoder).__module__.startswith("dinov3."), type(model.backbone.encoder)  # noqa: S101
    estimator = sam_3d_body.SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    (person,) = estimator.process_one_image(image, bboxes=BOX)  # an array is RGB

    maps = {"input": image, "boxes": BOX}
    maps |= {ours: np.asarray(person[theirs])[None] for ours, theirs in OUTPUTS.items()}
    maps["focal"] = maps["focal"].reshape(1)
    maps["hand_boxes"] = np.stack([np.asarray(person[k]) for k in ("lhand_bbox", "rhand_bbox")])[None]
    maps["keypoint_scores"] = np.ones((1, maps["keypoints"].shape[1]))
    maps["scores"] = np.ones(1)
    write(
        "sam-3d-body-dinov3-h@1",
        {k: np.asarray(v, np.float32) for k, v in maps.items()},
        family="sam3dbody",
        upstream=f"{UPSTREAM}@{COMMIT}",
        patch=None,
        settings=f"{DEVICE.upper()} float32 (MHR TorchScript on the CPU), "
        f"DINOv3 code facebookresearch/dinov3@{DINOV3_COMMIT[:12]}, "
        f"OpenCV {cv2.__version__}, skimage camera.png, 1 box, torch {torch.__version__}; Mac shims in the tool",
        task="pose",
    )


if __name__ == "__main__":
    main()
