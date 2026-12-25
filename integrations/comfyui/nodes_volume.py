"""Nodes of the volume task: 3D segmentation (TotalSegmentator) of NIfTI / DICOM files, label post-processing."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

import fastforks
from fastforks import volume
from fastforks.stereo.geometry.mesh import Mesh

from . import convert
from .nodes import _mm, _Node, _out_device, common, load, node_errors
from .nodes_geometry import _folder
from .nodes_scene import _MODEL_3D_TIP, file_3d

_SLICES = ("middle", "most_labelled")


def _palette(top: int) -> np.ndarray:
    """`[top + 1, 3]` float colours in [0.2, 1], one per label value (the preview's and the combined mesh's)."""
    return np.random.default_rng(0).uniform(0.2, 1.0, (top + 1, 3)).astype(np.float32)


def combined(parts: dict[int, Mesh]) -> Mesh:
    """All label meshes in one, each coloured like its label in the preview."""
    palette = torch.from_numpy((_palette(max(parts)) * 255).round().astype(np.uint8))
    vertices, faces, colors, n = [], [], [], 0
    for label, mesh in parts.items():
        vertices.append(mesh.vertices)
        faces.append(mesh.faces + n)
        colors.append(palette[label].to(mesh.vertices.device).expand(len(mesh.vertices), 3))
        n += len(mesh.vertices)
    return Mesh(torch.cat(vertices), torch.cat(faces), torch.cat(colors))


def preview(vol: np.ndarray, labels: np.ndarray, which: str) -> torch.Tensor:
    """One axial slice `[3, H, W]` of a `[D, H, W]` volume (1-99 % window) with the labels as colours on top."""
    z = int(np.argmax((labels > 0).sum(axis=(1, 2)))) if which == "most_labelled" else vol.shape[0] // 2
    sl = vol[z].astype(np.float32)
    lo, hi = np.percentile(sl, (1, 99))
    gray = np.clip((sl - lo) / max(float(hi - lo), 1e-6), 0, 1)
    img = np.repeat(gray[None], 3, axis=0)
    lab = labels[z].astype(np.int64)
    palette = _palette(int(labels.max()))
    on = lab > 0
    img[:, on] = 0.5 * img[:, on] + 0.5 * palette[lab[on]].T
    return torch.from_numpy(np.ascontiguousarray(img))


class VolumeSegment(_Node):
    """Segments a CT / MR volume file into anatomical structures (TotalSegmentator), written as a NIfTI label file."""

    DESCRIPTION = (
        "Reads a NIfTI (.nii, .nii.gz) file or a DICOM series folder (a path relative to ComfyUI's input folder),"
        " labels every voxel and writes the labels as NIfTI on the input's grid into ComfyUI's output folder. Also"
        " gives the label names as JSON and one axial slice with the labels on top. Needs `nibabel` (DICOM: `pydicom`)."
    )
    RETURN_TYPES = ("STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("labels_path", "label_names", "preview")
    OUTPUT_TOOLTIPS = (
        "The labels (NIfTI, the input's grid): the path in ComfyUI's output folder.",
        "JSON {label value: class name} of the classes present in the result.",
        "One axial slice with the labels on top.",
    )
    TASK = "volume"
    DEFAULT = "totalsegmentator-v3-total"
    TAKES = frozenset({"volume"})
    OUTPUT_NODE = True

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The volume models that give labels (not the encoder and the interactive ones)."""
        return "labels" in fastforks.model_card(mid).contract().to_dict()["outputs"] and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "volume_path": (
                    "STRING",
                    {
                        "default": "ct.nii.gz",
                        "tooltip": "A .nii / .nii.gz file or a DICOM series folder in ComfyUI's input folder.",
                    },
                ),
                **common(cls),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "fastforks/labels",
                        "tooltip": "Output path inside ComfyUI's output folder (a counter is added).",
                    },
                ),
                "preview_slice": (list(_SLICES), {"default": "most_labelled"}),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        volume_path: str,
        model: str,
        backend: str,
        dtype: str,
        filename_prefix: str,
        preview_slice: str,
    ) -> tuple[str, str, torch.Tensor]:
        """Segment the volume and write the labels."""
        src = convert.resolve_path(volume_path, "volume_path", kind="file or folder")
        prefix = convert.output_prefix(filename_prefix, "fastforks/labels")
        m = load(model, backend, dtype)
        with node_errors():
            vol, meta = volume.read_dicom(src) if src.is_dir() else volume.read_nifti(src)
            result = m(vol, meta=meta)
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name, ".nii.gz")
        result.save(out)
        labels = result.labels.cpu().numpy()
        names = {str(k): v for k, v in result.class_names.items() if (labels == k).any()}
        shown = preview(vol, labels, preview_slice)
        return str(out), convert.to_json(names), convert.to_image([shown], _out_device())


def voxel_points(text: str, name: str) -> list[tuple[float, float, float]]:
    """`"z,y,x; z,y,x"` (voxels, `[D, H, W]` order) -> `[(z, y, x), ...]`; empty text gives `[]`."""
    form = f"{name}: write voxels as 'z,y,x; z,y,x' (e.g. '40,120,200; 42,118,190'), got {text!r}"
    rows = [p for p in text.replace("\n", ";").split(";") if p.strip()]
    try:
        out = [tuple(float(v) for v in p.split(",")) for p in rows]
    except ValueError as e:
        raise ValueError(form) from e
    if any(len(p) != 3 for p in out):  # noqa: PLR2004 - (z, y, x)
        raise ValueError(form)
    return out  # ty: ignore[invalid-return-type]


class VolumeInteractive(_Node):
    """Segments one object of a CT / MR volume file from clicked voxels (nnInteractive)."""

    DESCRIPTION = (
        "Reads a NIfTI (.nii, .nii.gz) file or a DICOM series folder (a path relative to ComfyUI's input folder) and"
        " segments the object around the positive points (voxels z,y,x; the negative points mark background): each"
        " point refines the same mask. The mask is written as NIfTI (0 / 1) on the input's grid into ComfyUI's output"
        " folder; also one axial slice with the mask on top. Needs `nibabel` (DICOM: `pydicom`)."
    )
    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("mask_path", "preview")
    OUTPUT_TOOLTIPS = (
        "The mask (NIfTI, the input's grid): the path in ComfyUI's output folder.",
        "One axial slice with the mask on top.",
    )
    TASK = "volume"
    DEFAULT = "nninteractive"
    TAKES = frozenset({"volume"})
    OUTPUT_NODE = True

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The promptable volume models (a mask output, no labels)."""
        outputs = fastforks.model_card(mid).contract().to_dict()["outputs"]
        return "mask" in outputs and "labels" not in outputs and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = "Voxels 'z,y,x; z,y,x' of the volume (slice, row, column; fractions are rounded)."
        return {
            "required": {
                "volume_path": (
                    "STRING",
                    {
                        "default": "ct.nii.gz",
                        "tooltip": "A .nii / .nii.gz file or a DICOM series folder in ComfyUI's input folder.",
                    },
                ),
                **common(cls),
                "points": ("STRING", {"default": "", "multiline": True, "tooltip": "Object. " + tip}),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "fastforks/mask",
                        "tooltip": "Output path inside ComfyUI's output folder (a counter is added).",
                    },
                ),
                "preview_slice": (list(_SLICES), {"default": "most_labelled"}),
            },
            "optional": {
                "negative_points": ("STRING", {"default": "", "multiline": True, "tooltip": "Background. " + tip}),
                "start_mask_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "A NIfTI mask (0: background) on the volume's grid that the points correct, e.g. an"
                        " earlier mask_path (input or output folder). Empty: start without a mask.",
                    },
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        volume_path: str,
        model: str,
        backend: str,
        dtype: str,
        points: str,
        filename_prefix: str,
        preview_slice: str,
        negative_points: str = "",
        start_mask_path: str = "",
    ) -> tuple[str, torch.Tensor]:
        """Segment the object, one prompt after the other."""
        src = convert.resolve_path(volume_path, "volume_path", kind="file or folder")
        start = convert.resolve_path(start_mask_path, "start_mask_path") if start_mask_path.strip() else None
        prefix = convert.output_prefix(filename_prefix, "fastforks/mask")
        positive = voxel_points(points, "points")
        negative = voxel_points(negative_points, "negative_points")
        if not positive:
            msg = "points: click at least one voxel of the object, e.g. '40,120,200'"
            raise ValueError(msg)
        m = load(model, backend, dtype)
        with node_errors():
            vol, meta = volume.read_dicom(src) if src.is_dir() else volume.read_nifti(src)
            session = m.session(vol, mask=None if start is None else volume.read_nifti(start)[0])  # ty: ignore[unresolved-attribute]
            for point, sign in [(p, True) for p in positive] + [(p, False) for p in negative]:
                mask = session.add_point(point, positive=sign)
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name, ".nii.gz")
        volume.write_nifti(out, mask.mask.to(torch.uint8), meta)  # ty: ignore[possibly-unresolved-reference]
        shown = preview(vol, mask.mask.cpu().numpy().astype(np.uint8), preview_slice)  # ty: ignore[possibly-unresolved-reference]
        return str(out), convert.to_image([shown], _out_device())


def center_crop(vol: np.ndarray, size: int) -> np.ndarray:
    """The `size`^3 centre of a `[D, H, W]` volume (sides already below `size` stay); `size` 0 keeps everything."""
    if not size:
        return vol
    lo = [max((n - size) // 2, 0) for n in vol.shape]
    return vol[tuple(slice(a, a + size) for a in lo)]


class VolumeFeatures(_Node):
    """Multi-scale features of a CT / MR volume (nnFoundation encoders), saved as safetensors, with a PCA preview."""

    DESCRIPTION = (
        "Reads a NIfTI (.nii, .nii.gz) file or a DICOM series folder (a path relative to ComfyUI's input folder),"
        " optionally crops its centre, and runs a pretrained 3D encoder (nnFoundation CNN / ViT; no resampling: give"
        " it the spacing it was trained on, about 1 mm). Writes every feature map (finest first, keys `features.0` ..)"
        " as one .safetensors file into ComfyUI's output folder, the shapes and strides as JSON, and axial slices of"
        " one level as a PCA colour map (similar tissue, similar colour). Needs `nibabel` (DICOM: `pydicom`)."
    )
    RETURN_TYPES = ("STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("features_path", "info", "preview")
    OUTPUT_TOOLTIPS = (
        "The .safetensors file with every feature map (`features.0` finest ..) in ComfyUI's output folder.",
        "JSON: model, input shape, and the stride and shape of every feature level.",
        "Axial slices of one level as a PCA colour map.",
    )
    TASK = "volume"
    DEFAULT = "nnfoundation-cnn"
    TAKES = frozenset({"volume"})
    OUTPUT_NODE = True

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The volume encoders (feature maps, no labels, no mask)."""
        return "features" in fastforks.model_card(mid).contract().to_dict()["outputs"] and cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "volume_path": (
                    "STRING",
                    {
                        "default": "ct.nii.gz",
                        "tooltip": "A .nii / .nii.gz file or a DICOM series folder in ComfyUI's input folder.",
                    },
                ),
                **common(cls),
                "crop_size": (
                    "INT",
                    {
                        "default": 192,
                        "min": 0,
                        "max": 1024,
                        "step": 8,
                        "tooltip": "Side in voxels of the centre cube that is encoded (0: the whole volume; the ViT"
                        " takes at most 192, the CNN's memory grows with the volume).",
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "fastforks/features",
                        "tooltip": "Output path inside ComfyUI's output folder (a counter is added).",
                    },
                ),
                "preview_level": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 5,
                        "tooltip": "Feature level shown (0: finest; clipped to the last).",
                    },
                ),
                "preview_slices": (
                    "INT",
                    {"default": 4, "min": 1, "max": 32, "tooltip": "Evenly spaced axial slices of the preview."},
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        volume_path: str,
        model: str,
        backend: str,
        dtype: str,
        crop_size: int,
        filename_prefix: str,
        preview_level: int,
        preview_slices: int,
    ) -> tuple[str, str, torch.Tensor]:
        """Encode the volume and write the feature maps."""
        from safetensors.torch import save_file  # noqa: PLC0415 - ComfyUI's own requirement

        src = convert.resolve_path(volume_path, "volume_path", kind="file or folder")
        prefix = convert.output_prefix(filename_prefix, "fastforks/features")
        m = load(model, backend, dtype)
        with node_errors():
            vol, _ = volume.read_dicom(src) if src.is_dir() else volume.read_nifti(src)
            vol = center_crop(vol, crop_size)
            result = m(vol)
        maps = [f.detach().cpu().contiguous() for f in result.features]
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name, ".safetensors")
        out.parent.mkdir(parents=True, exist_ok=True)
        save_file({f"features.{i}": f for i, f in enumerate(maps)}, str(out))
        info = {
            "model": result.model,
            "input_shape": list(vol.shape),
            "levels": [{"stride": s, "shape": list(f.shape)} for s, f in zip(result.strides, maps, strict=True)],
        }
        grid = maps[min(preview_level, len(maps) - 1)]
        picks = np.unique(np.linspace(0, grid.shape[1] - 1, preview_slices).round().astype(int))
        shown = convert.pca_images(grid, (vol.shape[1], vol.shape[2]))[torch.from_numpy(picks)]
        return str(out), convert.to_json(info), convert.to_image(list(shown), _out_device())


_MESHES = ("none", "stl", "ply", "obj", "glb")
_UNSAFE = re.compile(r"[^\w.-]")  # class names as file names


class VolumePost(_Node):
    """Cleans a NIfTI label file, measures every label (ml, centroid, mean HU) and meshes it (no model)."""

    DESCRIPTION = (
        "Post-processing of a NIfTI label file (e.g. the labels_path of Volume segmentation): drops islands below"
        " min_ml, keeps the largest part of each label, fills holes (written as a new label file), then gives per-label"
        " statistics as JSON (voxels, volume in ml, voxel bounding box, centroid in scanner RAS mm; with volume_path"
        " the mean and std intensity, e.g. HU) and optionally one closed mesh per label (scanner RAS mm; 3D Slicer"
        " uses LPS: x and y flipped) in a folder of ComfyUI's output folder. Needs `nibabel`. Not a medical device."
    )
    NO_MODEL = "it cleans, measures and meshes a label file"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "IMAGE", "FILE_3D")
    RETURN_NAMES = ("labels_path", "statistics", "meshes_folder", "preview", "model_3d")
    OUTPUT_TOOLTIPS = (
        "The cleaned labels (NIfTI, the input's grid), or the input path when nothing is cleaned.",
        "JSON {class name: {label, voxels, volume_ml, bbox, centroid, intensity, intensity_std, cut}}.",
        "",
        "",
        _MODEL_3D_TIP + " All labels in one file next to the folder, coloured as in the preview (stl: no colours).",
    )
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "labels_path": (
                    "STRING",
                    {
                        "default": "labels.nii.gz",
                        "tooltip": "A NIfTI label file (0 = background) in ComfyUI's input or output folder.",
                    },
                ),
                "min_ml": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1e5,
                        "step": 0.1,
                        "tooltip": "Parts of a label smaller than this many millilitres become background (0: keep).",
                    },
                ),
                "largest": ("BOOLEAN", {"default": False, "tooltip": "Keep only the largest part of each label."}),
                "fill_holes": ("BOOLEAN", {"default": False, "tooltip": "Background enclosed by a label joins it."}),
                "meshes": (list(_MESHES), {"default": "none", "tooltip": "One mesh file per label, or none."}),
                "smooth": (
                    "INT",
                    {"default": 10, "min": 0, "max": 100, "tooltip": "Taubin smoothing iterations of the meshes."},
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "fastforks/labels",
                        "tooltip": "Output path inside ComfyUI's output folder (a counter is added).",
                    },
                ),
                "preview_slice": (list(_SLICES), {"default": "most_labelled"}),
            },
            "optional": {
                "label_names": (
                    "STRING",
                    {"forceInput": True, "tooltip": "JSON {label: name} (Volume segmentation's label_names)."},
                ),
                "volume_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "The image the labels belong to (.nii / .nii.gz or DICOM folder, input folder):"
                        " mean intensity per label and the preview's background. Empty: none.",
                    },
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        labels_path: str,
        min_ml: float,
        largest: bool,
        fill_holes: bool,
        meshes: str,
        smooth: int,
        filename_prefix: str,
        preview_slice: str,
        label_names: str | None = None,
        volume_path: str = "",
    ) -> tuple[str, str, str, torch.Tensor, object]:
        """Clean, measure and mesh the labels."""
        src = convert.resolve_path(labels_path, "labels_path")
        names = {int(k): str(v) for k, v in json.loads(label_names).items()} if label_names else {}
        prefix = convert.output_prefix(filename_prefix, "fastforks/labels")
        out_dir = Path(_folder("output")) / prefix.parent
        device = _mm().get_torch_device()
        with node_errors():
            raw, meta = volume.read_nifti(src)
            labels = torch.from_numpy(np.rint(raw).astype(np.int16)).to(device)
            image = None
            if volume_path.strip():
                vsrc = convert.resolve_path(volume_path, "volume_path", kind="file or folder")
                image, _ = volume.read_dicom(vsrc) if vsrc.is_dir() else volume.read_nifti(vsrc)
            out = str(src)
            if min_ml or largest or fill_holes:
                labels = volume.clean(
                    labels, min_ml=min_ml or None, largest=largest, fill_holes=fill_holes, spacing=meta.spacing
                )
                out = str(convert.unique_path(out_dir, prefix.name, ".nii.gz"))
                volume.write_nifti(out, labels, meta)  # ty: ignore[invalid-argument-type]
            stats = volume.statistics(labels, None if image is None else torch.from_numpy(image), meta=meta)
            table = {names.get(s.label, name): dataclasses.asdict(s) for name, s in stats.items()}
            folder, model = "", None
            if meshes != "none":
                dest = convert.unique_path(out_dir, f"{prefix.name}_meshes")
                dest.mkdir()
                parts = {int(k): m for k, m in volume.meshes(labels, smooth=smooth, meta=meta).items()}
                for label, mesh in parts.items():
                    mesh.save(dest / f"{_UNSAFE.sub('_', names.get(label, str(label)))}.{meshes}")
                folder = str(dest)
                if parts:
                    whole = dest.parent / f"{dest.name}.{meshes}"
                    combined(parts).save(whole)
                    model = file_3d(str(whole))
        lab = labels.cpu().numpy()  # ty: ignore[unresolved-attribute]
        shown = preview(np.zeros(lab.shape, np.float32) if image is None else image, lab, preview_slice)  # ty: ignore[invalid-argument-type, unresolved-attribute]
        del labels
        _mm().soft_empty_cache()
        return out, convert.to_json(table), folder, convert.to_image([shown], _out_device()), model


NODES = (
    ("VolumeSegment", VolumeSegment, "Volume segmentation ({pack})"),
    ("VolumeInteractive", VolumeInteractive, "Volume click segmentation ({pack})"),
    ("VolumeFeatures", VolumeFeatures, "Volume features ({pack})"),
    ("VolumePost", VolumePost, "Volume post-processing ({pack})"),
)
