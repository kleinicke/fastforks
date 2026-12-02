"""Nodes that prepare photos for Gaussian-splat training: a blur filter and a COLMAP model -> training dataset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as tf
from PIL import Image

from fastforks.matching.colmap import read_colmap_model
from fastforks.matching.sfm import IMAGE_SUFFIXES
from fastforks.multiview._scene import _OPENGL, _num, _quaternion, _write
from fastforks.stereo.geometry.cameras import Pinhole
from fastforks.stereo.geometry.ply import write_ply

from . import convert
from .nodes import _Node, node_errors
from .nodes_geometry import _folder

if TYPE_CHECKING:
    from fastforks.matching.colmap import ColmapModel

_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).reshape(1, 1, 3, 3)
_SCORE_SIDE = 1024  # photos are scored at this long side, so the scores do not depend on the resolution


def _photos(folder: Path) -> list[Path]:
    """The image files of `folder` (recursive, sorted), as the structure-from-motion node reads them."""
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())


def sharpness(image: Image.Image) -> float:
    """Variance of the Laplacian of the gray image at a long side of 1024 px (higher is sharper)."""
    image = image.convert("L")
    if (scale := _SCORE_SIDE / max(image.size)) < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    gray = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255)[None, None]
    return float(tf.conv2d(gray, _LAPLACIAN).var())


def undistort(image: Image.Image, camera: Any) -> tuple[Image.Image, Pinhole]:  # noqa: ANN401 - any `Camera`
    """The image as seen by an ideal pinhole camera with the same focal lengths and the centred principal point.

    A camera that already is a pinhole keeps its image. Border pixels outside the source image are black.
    """
    if isinstance(camera, Pinhole):
        return image, camera
    new = Pinhole(camera.width, camera.height, camera.fx, camera.fy, (camera.width - 1) / 2, (camera.height - 1) / 2)
    v, u = torch.meshgrid(
        torch.arange(new.height, dtype=torch.float64), torch.arange(new.width, dtype=torch.float64), indexing="ij"
    )
    rays = torch.stack([(u - new.cx) / new.fx, (v - new.cy) / new.fy, torch.ones_like(u)], -1)
    pixels, valid = camera.project(rays)
    grid = torch.stack([pixels[..., 0] / (camera.width - 1), pixels[..., 1] / (camera.height - 1)], -1) * 2 - 1
    grid = torch.where(valid[..., None], grid, torch.full_like(grid, 2.0)).float()  # 2: outside the image -> black
    src = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32).copy()).permute(2, 0, 1)[None]
    out = tf.grid_sample(src, grid[None], mode="bilinear", padding_mode="zeros", align_corners=True)
    return Image.fromarray(out[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()), new


def build_dataset(model: ColmapModel, source: Path, dest: Path, factors: tuple[int, ...]) -> dict[str, Any]:
    """Write the training dataset of `model`'s photos (read from `source`) into `dest`.

    `dest/images` holds the undistorted photos (PINHOLE), `images_<f>` each factor's downscaled copies, `sparse/0`
    the COLMAP text model (PINHOLE cameras, the points of the model) and `transforms.json` the nerfstudio scene.
    """
    cameras: dict[int, Pinhole] = {}
    frames, lines = [], []
    for iid, img in sorted(model.images.items()):
        src = source / img.name
        if not src.is_file():
            msg = f"the model's image {img.name} is not in {source}: pass the folder the SfM node read"
            raise ValueError(msg)
        with Image.open(src) as opened:
            image = opened.convert("RGB")
        cam = model.cameras[img.camera_id]
        if image.size != (cam.width, cam.height):
            msg = f"{img.name} is {image.size[0]}x{image.size[1]} but the model's camera is {cam.width}x{cam.height}"
            raise ValueError(msg)
        flat, new = undistort(image, cam)
        cameras.setdefault(img.camera_id, new)
        for name, factor in [("images", 1), *((f"images_{f}", f) for f in factors)]:
            target = dest / name / img.name
            target.parent.mkdir(parents=True, exist_ok=True)
            small = (
                flat
                if factor == 1
                else flat.resize((round(flat.width / factor), round(flat.height / factor)), Image.Resampling.LANCZOS)
            )
            small.save(target, quality=95)
        w2c = img.world_to_cam
        c2w = np.linalg.inv(w2c)
        pose = (*_quaternion(w2c[:3, :3]), *w2c[:3, 3])
        lines.append(f"{iid} {_num(pose)} {img.camera_id} {img.name}\n")
        frames.append({
            "file_path": f"images/{img.name}", "transform_matrix": (c2w @ _OPENGL).tolist(), "fl_x": new.fx,
            "fl_y": new.fy, "cx": new.cx + 0.5, "cy": new.cy + 0.5, "w": new.width, "h": new.height,
        })  # fmt: skip
    sparse = dest / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    params = [
        f"{cid} PINHOLE {c.width} {c.height} {_num((c.fx, c.fy, c.cx + 0.5, c.cy + 0.5))}\n"
        for cid, c in cameras.items()
    ]
    _write(sparse / "cameras.txt", "CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]", params)
    _write(sparse / "images.txt", "IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n#   POINTS2D[]", lines, "\n")
    points = [
        f"{pid} {_num(p)} {c[0]} {c[1]} {c[2]} {e:.17g}\n"
        for pid, p, c, e in zip(model.point_ids, model.points, model.colors, model.errors, strict=True)
    ]
    _write(sparse / "points3D.txt", "POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]", points)
    write_ply(dest / "sparse_pc.ply", model.points, model.colors, frame="world", units="scene units")
    scene = {"camera_model": "PINHOLE", "frames": frames, "ply_file_path": "sparse_pc.ply"}
    (dest / "transforms.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    return {"images": len(frames), "cameras": len(cameras), "points": len(points), "downscale": list(factors)}


class SharpFilter(_Node):
    """Keeps the sharpest photos of a folder (variance of the Laplacian) in a new folder."""

    DESCRIPTION = (
        "Scores every photo of a folder (path relative to ComfyUI's input folder) by the variance of its Laplacian, a"
        " standard blur measure, and copies the sharp ones into a new folder of ComfyUI's output folder: the best"
        " keep_fraction of the photos, without those under min_score. Blurry frames break structure from motion and"
        " Gaussian-splat training. Scores are comparable within one folder, not between cameras."
    )
    NO_MODEL = "it scores the photos with the variance of the Laplacian"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("sharp_folder", "scores")
    OUTPUT_TOOLTIPS = (
        "The folder with the kept photos (same names): wire it into Structure from motion.",
        "JSON {photo: score}, and the kept and dropped photo names.",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "images_folder": (
                    "STRING",
                    {"default": "sfm_photos", "tooltip": "Folder of the photos (input folder)."},
                ),
                "keep_fraction": (
                    "FLOAT",
                    {"default": 0.8, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "Share of the photos to keep."},
                ),
                "min_score": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.0001,
                        "tooltip": "Drop photos below this score (0: off).",
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "fastforks/sharp", "tooltip": "The new folder under output."},
                ),
            }
        }

    def run(
        self, *, images_folder: str, keep_fraction: float, min_score: float, filename_prefix: str
    ) -> tuple[str, str]:
        """Score, select and copy."""
        src = convert.resolve_path(images_folder, "images_folder", kind="folder")
        prefix = convert.output_prefix(filename_prefix, "fastforks/sharp")
        photos = _photos(src)
        if len(photos) < 2:  # noqa: PLR2004 - structure from motion needs two
            msg = f"{src}: needs at least 2 photos, found {len(photos)}"
            raise ValueError(msg)
        with node_errors():
            scores = {}
            for p in photos:
                with Image.open(p) as im:
                    scores[p.relative_to(src).as_posix()] = sharpness(im)
        ranked = sorted(scores, key=lambda n: -scores[n])
        kept = {n for n in ranked[: max(2, round(len(ranked) * keep_fraction))] if scores[n] >= min_score}
        if len(kept) < 2:  # noqa: PLR2004
            msg = (
                f"min_score {min_score} keeps {len(kept)} of {len(photos)} photos (best score {scores[ranked[0]]:.5f})"
            )
            raise ValueError(msg)
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name)
        for name in sorted(kept):
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / name, out / name)
        info = {"scores": scores, "kept": sorted(kept), "dropped": sorted(set(scores) - kept)}
        return str(out), convert.to_json(info)


class GaussianSplatDataset(_Node):
    """An SfM model and its photos -> a Gaussian-splat training dataset (undistorted, nerfstudio + COLMAP)."""

    DESCRIPTION = (
        "Turns the result of Structure from motion (model_path) and the photos it read (images_folder) into a folder"
        " that Gaussian-splat trainers (gsplat, nerfstudio splatfacto, 3DGS) read: undistorted PINHOLE photos in"
        " images/, smaller copies in images_2, images_4, ..., a COLMAP text model in sparse/0 and a nerfstudio"
        " transforms.json with sparse_pc.ply. Photos with a distorted camera are resampled to an ideal pinhole."
    )
    NO_MODEL = "it undistorts the photos and writes the COLMAP and nerfstudio files"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("dataset_folder", "stats")
    OUTPUT_TOOLTIPS = ("The dataset folder (under ComfyUI's output folder): the training data path.", "JSON counts.")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "model_path": (
                    "STRING",
                    {"default": "", "forceInput": True, "tooltip": "model_path of Structure from motion."},
                ),
                "images_folder": ("STRING", {"default": "sfm_photos", "tooltip": "The photos the SfM node read."}),
                "downscale": (
                    "STRING",
                    {"default": "2,4,8", "tooltip": "Factors of the smaller copies (images_2, ...); empty: none."},
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "fastforks/splat_data", "tooltip": "The new folder under output."},
                ),
            }
        }

    def run(self, *, model_path: str, images_folder: str, downscale: str, filename_prefix: str) -> tuple[str, str]:
        """Write the dataset."""
        try:
            factors = tuple(int(t) for t in downscale.replace(" ", "").split(",") if t)
        except ValueError:
            msg = f"downscale must be integers like 2,4,8, got {downscale!r}"
            raise ValueError(msg) from None
        if any(f < 2 for f in factors):  # noqa: PLR2004
            msg = f"downscale factors must be at least 2, got {downscale!r}"
            raise ValueError(msg)
        src = convert.resolve_path(images_folder, "images_folder", kind="folder")
        prefix = convert.output_prefix(filename_prefix, "fastforks/splat_data")
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name)
        with node_errors():
            stats = build_dataset(
                read_colmap_model(convert.resolve_path(model_path, "model_path", kind="folder")), src, out, factors
            )
        return str(out), convert.to_json({**stats, "output": str(out)})


NODES = (
    ("SharpFilter", SharpFilter, "Filter blurry photos ({pack})"),
    ("GaussianSplatDataset", GaussianSplatDataset, "Prepare Gaussian splatting dataset ({pack})"),
)
