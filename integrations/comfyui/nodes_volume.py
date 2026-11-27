"""Node of the volume task: 3D medical segmentation (TotalSegmentator) on NIfTI / DICOM files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

import fastforks
from fastforks import volume

from . import convert
from .nodes import _Node, _out_device, common, load, node_errors
from .nodes_geometry import _folder

_SLICES = ("middle", "most_labelled")


def preview(vol: np.ndarray, labels: np.ndarray, which: str) -> torch.Tensor:
    """One axial slice `[3, H, W]` of a `[D, H, W]` volume (1-99 % window) with the labels as colours on top."""
    z = int(np.argmax((labels > 0).sum(axis=(1, 2)))) if which == "most_labelled" else vol.shape[0] // 2
    sl = vol[z].astype(np.float32)
    lo, hi = np.percentile(sl, (1, 99))
    gray = np.clip((sl - lo) / max(float(hi - lo), 1e-6), 0, 1)
    img = np.repeat(gray[None], 3, axis=0)
    lab = labels[z].astype(np.int64)
    rng = np.random.default_rng(0)
    palette = rng.uniform(0.2, 1.0, (int(labels.max()) + 1, 3)).astype(np.float32)  # same label, same colour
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
                "filename_prefix": ("STRING", {"default": "fastforks/labels"}),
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


NODES = (("VolumeSegment", VolumeSegment, "Volume segmentation ({pack})"),)
