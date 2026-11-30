"""Nodes that compare photos with known ones: localisation in a COLMAP model, change detection, curation, anomalies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from fastforks.features import anomaly
from fastforks.matching import Localizer, detect_changes
from fastforks.retrieval import curate

from . import convert
from .nodes import (
    _DTYPE_TIP,
    DTYPES,
    _mm,
    _Node,
    _out_device,
    labels,
    load,
    model_id,
    model_input,
    node_errors,
    unlisted,
)
from .nodes_geometry import _folder
from .nodes_pipelines import _backend_tip, _Pipeline
from .nodes_sfm import BACKENDS, NO_RETRIEVAL, Matcher, Retrieval, _backend_error, _helper

NO_FEATURES = "none"  # Change detection: the photometric difference only
_RGB_CHANGE = (1.0, 0.2, 0.2)  # tint of the changed pixels in the preview


def _check(cls: type[_Node], backend: str | None, values: dict[str, str | None]) -> bool | str:
    """A backend without `mlx`, then each dropdown value listed (its "none" / "auto" entry aside)."""
    if backend is not None and (msg := _backend_error(backend, cls.NAME)):  # ty: ignore[unresolved-attribute]
        return msg
    drops = cls.dropdowns()
    for name, value in values.items():
        if value is None or value in {NO_FEATURES, NO_RETRIEVAL}:
            continue
        if model_id(value) not in {model_id(e) for e in labels(drops[name].ids())}:
            return unlisted(value, drops[name])
    return True


class Localize(_Node):
    """The pose of new photos in a COLMAP model (e.g. the output of the Structure from motion node)."""

    DESCRIPTION = (
        "Finds where each photo was taken in a COLMAP model (a sparse/0 folder with cameras, images and points3D, e.g."
        " the model_path of Structure from motion): retrieval picks the most similar model photos, the matcher matches"
        " the photo with them, the matches that hit 3D points give the pose (P3P RANSAC). Output: JSON per photo with"
        " ok, the world-to-camera rotation R and translation t, the camera centre (model units) and the inliers."
    )
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("poses",)
    OUTPUT_TOOLTIPS = ("JSON, one entry per photo; use a pose only where ok is true.",)
    NAME = "Localize"

    @classmethod
    def dropdowns(cls) -> dict[str, type[_Node]]:
        """The `matcher` and `retrieval` dropdowns (those of Structure from motion)."""
        return {
            "matcher": _helper(Matcher, commercial_only=cls.COMMERCIAL_ONLY),
            "retrieval": _helper(Retrieval, commercial_only=cls.COMMERCIAL_ONLY),
        }

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        drops = cls.dropdowns()
        matchers, m_opts = model_input(drops["matcher"])
        retrievals, r_opts = model_input(drops["retrieval"])
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The photos to localise (one or a batch, each on its own)."}),
                "model_path": (
                    "STRING",
                    {
                        "default": "fastforks/sfm_00001/sparse/0",
                        "tooltip": "The COLMAP model folder (cameras / images / points3D .bin or .txt), relative to"
                        " ComfyUI's input or output folder; link Structure from motion's model_path.",
                    },
                ),
                "images_folder": (
                    "STRING",
                    {
                        "default": "sfm_photos",
                        "tooltip": "The folder of the model's photos (as the model names them), relative to the input"
                        " or output folder; empty: images/ next to the model folder.",
                    },
                ),
                "matcher": (matchers, {**m_opts, "tooltip": "Matches each photo with the picked model photos."}),
                "retrieval": (
                    [*retrievals, NO_RETRIEVAL],
                    {**r_opts, "tooltip": "Picks the model photos to match; none matches all (slow for big models)."},
                ),
                "backend": (BACKENDS, {"default": "auto", "tooltip": _backend_tip(cls.NAME)}),
                "dtype": (DTYPES, {"default": "auto", "tooltip": _DTYPE_TIP}),
                "references": (
                    "INT",
                    {"default": 10, "min": 1, "max": 1000, "tooltip": "Model photos matched with each photo."},
                ),
                "ransac_px": (
                    "FLOAT",
                    {
                        "default": 8.0,
                        "min": 0.1,
                        "max": 100.0,
                        "step": 0.1,
                        "tooltip": "Inlier threshold of the pose RANSAC, in pixels of the photo (reprojection error).",
                    },
                ),
                "focal_px": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100000.0,
                        "step": 1.0,
                        "tooltip": "Focal length of the photos in pixels (principal point at the centre). 0:"
                        " searched (the model's camera of the same aspect ratio or 1.2 x the long side, times"
                        " 0.46 to 2.2), so centre crops and zooms need none; turned photos are turned back.",
                    },
                ),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, matcher: str | None = None, retrieval: str | None = None, backend: str | None = None
    ) -> bool | str:
        """Backend without `mlx`; listed matcher and retrieval entries."""
        return _check(cls, backend, {"matcher": matcher, "retrieval": retrieval})

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        images: torch.Tensor,
        model_path: str,
        images_folder: str,
        matcher: str,
        retrieval: str,
        backend: str,
        dtype: str,
        references: int,
        ransac_px: float,
        focal_px: float,
    ) -> tuple[str]:
        """Localise every photo of the batch."""
        if msg := _backend_error(backend, self.NAME):
            raise ValueError(msg)
        model = convert.resolve_path(model_path, "model_path", kind="folder")
        photos = convert.resolve_path(images_folder, "images_folder", kind="folder") if images_folder.strip() else None
        match = load(matcher, backend, dtype)
        vpr = None if retrieval == NO_RETRIEVAL else load(retrieval, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            loc = Localizer(model, photos, matcher=match, retrieval=vpr, mode=backend)  # ty: ignore[invalid-argument-type]
        poses = []
        for i in range(images.shape[0]):
            _mm().throw_exception_if_processing_interrupted()
            h, w = images.shape[1], images.shape[2]
            k = None
            if focal_px:
                k = torch.tensor([[focal_px, 0.0, (w - 1) / 2], [0.0, focal_px, (h - 1) / 2], [0.0, 0.0, 1.0]])
            with node_errors():
                pose = loc(convert.frame(images, i, torch.device("cpu")), K=k, k=references, threshold=ransac_px)
            poses.append(pose.to_dict())
        return (convert.to_json(poses),)


class ChangeMatcher(_Node):
    """The `matcher` dropdown of Change detection: the models that match an image pair."""

    TASK = "matching"
    DEFAULT = "aliked-lightglue"  # the library's homography default (Apache-2.0 / BSD-3)
    TAKES = frozenset({"image1", "image2"})

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that run on an image pair."""
        return cls.runs(mid)


class ChangeFeatures(_Node):
    """The `features` dropdown of Change detection: the features models whose patch features are compared."""

    TASK = "features"
    DEFAULT = "dinov2-vits14"  # the library's default (Apache-2.0)


class ChangeDetection(_Node):
    """What changed between two photos of the same place: a mask, a score map and boxes in the first photo."""

    DESCRIPTION = (
        "Compares two photos of the same place: aligns the second onto the first (a homography for the same"
        " standpoint or a flat scene, a dense matcher's warp for a moved camera), scores every pixel by the patch"
        " feature distance and the colour difference, thresholds the scores (Otsu) and boxes the changed regions."
        " Outputs are in the first photo's pixels. With warp, the edges of near objects that one photo hides can show"
        " as changes."
    )
    RETURN_TYPES = ("MASK", "MASK", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("mask", "score", "preview", "aligned", "changes")
    OUTPUT_TOOLTIPS = (
        "1 where the photos differ (only the boxed regions).",
        "Change score in [0, 1] (0 where the second photo does not cover the first).",
        "The first photo with the changes tinted red and boxed.",
        "The second photo warped onto the first (black where it does not cover it).",
        "JSON: threshold, alignment, boxes in pixels of the first photo.",
    )
    NAME = "Change detection"
    ALIGN = ("homography", "warp", "none")

    @classmethod
    def dropdowns(cls) -> dict[str, type[_Node]]:
        """The `matcher` and `features` dropdowns."""
        return {
            "matcher": _helper(ChangeMatcher, commercial_only=cls.COMMERCIAL_ONLY),
            "features": _helper(ChangeFeatures, commercial_only=cls.COMMERCIAL_ONLY),
        }

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        drops = cls.dropdowns()
        matchers, m_opts = model_input(drops["matcher"])
        feats, f_opts = model_input(drops["features"])
        return {
            "required": {
                "before": ("IMAGE", {"tooltip": "The reference photo (one image); all outputs are in its pixels."}),
                "after": ("IMAGE", {"tooltip": "The later photo of the same place (one image, any size)."}),
                "align": (
                    list(cls.ALIGN),
                    {
                        "default": "homography",
                        "tooltip": "homography: same standpoint (tripod, fixed camera) or a flat scene. warp: a moved"
                        " camera, small parallax (needs a dense matcher: RoMa, LoMa, ...). none: already aligned.",
                    },
                ),
                "matcher": (
                    matchers,
                    {
                        **m_opts,
                        "tooltip": "Aligns the photos. homography: any matcher (ALIKED + LightGlue: fast). warp: a"
                        " dense one (romav1, romav2, loftr-outdoor). Not used for none.",
                    },
                ),
                "features": (
                    [*feats, NO_FEATURES],
                    {
                        **f_opts,
                        "tooltip": "Its patch features make the score robust to light changes; none: colour"
                        " difference only.",
                    },
                ),
                "backend": (BACKENDS, {"default": "auto", "tooltip": _backend_tip(cls.NAME)}),
                "dtype": (DTYPES, {"default": "auto", "tooltip": _DTYPE_TIP}),
                "threshold": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Score above which a pixel counts as changed (0 to 1); 0: Otsu's threshold, at"
                        " least 0.25.",
                    },
                ),
                "min_area": (
                    "FLOAT",
                    {
                        "default": 0.001,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.0001,
                        "tooltip": "Smallest changed region kept, as a share of the image area (0.001 = 0.1 %).",
                    },
                ),
                "max_size": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 64,
                        "max": 16384,
                        "tooltip": "Longest side the photos are compared at, in pixels; outputs are at full size.",
                    },
                ),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, matcher: str | None = None, features: str | None = None, backend: str | None = None
    ) -> bool | str:
        """Backend without `mlx`; listed matcher and features entries (`none` allowed)."""
        return _check(cls, backend, {"matcher": matcher, "features": features})

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        before: torch.Tensor,
        after: torch.Tensor,
        align: str,
        matcher: str,
        features: str,
        backend: str,
        dtype: str,
        threshold: float,
        min_area: float,
        max_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        """Compare the two photos."""
        for name, t in (("before", before), ("after", after)):
            if t.shape[0] != 1:
                msg = f"{name}: {t.shape[0]} images; the node takes one photo per input (pick it with Image From Batch)"
                raise ValueError(msg)
        if msg := _backend_error(backend, self.NAME):
            raise ValueError(msg)
        match = None if align == "none" else load(matcher, backend, dtype)
        feats = None if features == NO_FEATURES else load(features, backend, dtype)
        used = [m for m in (match, feats) if m is not None]
        dev = used[0].device if used else torch.device("cpu")
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            ch = detect_changes(
                convert.frame(before, 0, dev),
                convert.frame(after, 0, dev),
                align=align,  # ty: ignore[invalid-argument-type]
                matcher=match,  # ty: ignore[invalid-argument-type]
                features=feats,
                threshold=threshold or None,
                min_area=min_area,
                max_size=max_size,
                mode=backend,  # ty: ignore[invalid-argument-type]
                device=dev,
            )
        image = convert.frame(before, 0, dev).float()
        tint = torch.tensor(_RGB_CHANGE, device=dev)[:, None, None]
        preview = torch.where(ch.mask[None], 0.5 * image + 0.5 * tint, image)
        b = ch.boxes.cpu()
        quads = torch.stack([b[:, [0, 2, 2, 0]], b[:, [1, 1, 3, 3]]], dim=-1)  # [K, 4, 2] corners
        preview = convert.draw_quads(preview, quads, width=max(2, round(max(image.shape[-2:]) / 400)))
        out = _out_device()
        return (
            convert.to_mask([ch.mask], out),
            convert.to_mask([ch.score], out),
            convert.to_image([preview], out),
            convert.to_image([ch.aligned], out),
            convert.to_json(ch.to_dict()),
        )


class Curate(_Pipeline):
    """Near-duplicates and outliers of a folder of images; writes lists into a new output folder, never deletes."""

    DESCRIPTION = (
        "Finds near-duplicates (resized, recompressed or re-exposed copies) and outliers (images unlike the rest) in"
        " a folder of images, from one embedding per image (DINOv2 by default). Writes curation.json, keep.txt,"
        " duplicates.txt and outliers.txt (and with copy_kept the kept images) into a new folder under ComfyUI's"
        " output folder. Never deletes, moves or changes the input files."
    )
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report", "folder")
    OUTPUT_TOOLTIPS = ("JSON: counts, duplicate groups (the one to keep first) and outliers by path.", "Output folder.")
    OUTPUT_NODE = True
    TASK = "features"
    DEFAULT = "dinov2-vits14"  # the library's default (Apache-2.0): tells copies from neighbouring frames
    NAME = "Curate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                **cls._common(),
                "images_folder": (
                    "STRING",
                    {
                        "default": "photos",
                        "tooltip": "Folder of the images (all files below it), relative to ComfyUI's input folder.",
                    },
                ),
                "duplicate": (
                    "FLOAT",
                    {
                        "default": 0.985,
                        "min": 0.5,
                        "max": 1.0,
                        "step": 0.001,
                        "tooltip": "Cosine similarity (0 to 1) from which two images are near-duplicates. 0.985"
                        " (DINOv2) links copies but not neighbouring video frames; 0.95 to 0.97 also groups those.",
                    },
                ),
                "neighbours": (
                    "INT",
                    {"default": 10, "min": 1, "max": 1000, "tooltip": "Nearest images an image is compared with."},
                ),
                "outlier_z": (
                    "FLOAT",
                    {
                        "default": 3.0,
                        "min": 0.1,
                        "max": 100.0,
                        "step": 0.1,
                        "tooltip": "An outlier lies this many robust deviations below the median similarity to its"
                        " neighbours; higher: fewer outliers.",
                    },
                ),
                "copy_kept": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Also copy the kept images (one per group) into the output folder."},
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "fastforks/curation", "tooltip": "The new folder under ComfyUI's output folder."},
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        model: str,
        backend: str,
        dtype: str,
        images_folder: str,
        duplicate: float,
        neighbours: int,
        outlier_z: float,
        copy_kept: bool,
        filename_prefix: str,
    ) -> tuple[str, str]:
        """Curate the folder into a new output folder."""
        src = convert.resolve_path(images_folder, "images_folder", kind="folder")
        net = self._load(model, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            cur = curate(
                src,
                model=net,
                duplicate=duplicate,
                k=neighbours,
                outlier_z=outlier_z,
                mode=backend,  # ty: ignore[invalid-argument-type]
                device=net.device,
            )
        prefix = convert.output_prefix(filename_prefix, "fastforks/curation")
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name)
        cur.save(out, copy=copy_kept)
        return convert.to_json(cur.to_dict() | {"output": str(out)}), str(out)


class AnomalyInspector(_Pipeline):
    """Where new photos differ from a few normal ones: a patch-feature memory bank, no training."""

    DESCRIPTION = (
        "Finds defects and unusual regions without training: remembers the patch features of the normal reference"
        " images (DINOv2 by default), then scores every patch of each inspected image by its distance to the closest"
        " normal patch (PatchCore style). Outputs a heat map (0.5 = the threshold), the pixels above the threshold,"
        " a preview and the image scores. Use references of the same object / scene and view as the inspected"
        " photos; with two or more references the default threshold is the highest score of a reference against the"
        " others. The scores are relative to the references: a new kind of normal looks anomalous."
    )
    RETURN_TYPES = ("MASK", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("heatmap", "mask", "preview", "scores")
    OUTPUT_TOOLTIPS = (
        "Anomaly heat map in [0, 1]; 0.5 is the threshold, 1 twice it.",
        "1 where the heat map is above the threshold.",
        "The inspected photo with the heat map blended in red.",
        "JSON: threshold and per photo the image score and whether it is above the threshold.",
    )
    TASK = "features"
    DEFAULT = "dinov2-vits14"  # the library's default (Apache-2.0)
    NAME = "Anomaly inspector"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "references": ("IMAGE", {"tooltip": "Normal (defect-free) photos, one or more, all of one size."}),
                "images": (
                    "IMAGE",
                    {"tooltip": "The photos to inspect (a batch); same view and scale as the references."},
                ),
                **cls._common(),
                "size": (
                    "INT",
                    {
                        "default": 448,
                        "min": 56,
                        "max": 2048,
                        "step": 14,
                        "tooltip": "Shorter side the photos are resized to for the features, in pixels. More: finer"
                        " heat map and smaller defects, slower.",
                    },
                ),
                "coreset": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.01,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Share of the reference patches kept (greedy k-center selection). 1: all; lower:"
                        " faster for many references, slightly less accurate.",
                    },
                ),
                "threshold": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.01,
                        "tooltip": "Patch distance (0 to 2) above which a pixel is anomalous. 0: the highest score of a"
                        " reference against the other references (needs two or more references).",
                    },
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        references: torch.Tensor,
        images: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        size: int,
        coreset: float,
        threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        """Fit the bank on the references and inspect every image."""
        net = self._load(model, backend, dtype)
        dev = net.device
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            bank = anomaly.fit(
                [convert.frame(references, i, dev) for i in range(references.shape[0])],
                model=net,
                size=size,
                coreset=coreset if coreset < 1 else None,
                mode=backend,  # ty: ignore[invalid-argument-type]
                device=dev,
            )
        thr = threshold or bank.threshold
        if thr is None:
            msg = "one reference image gives no automatic threshold: set threshold (try 0.5)"
            raise ValueError(msg)
        if thr <= 0:
            msg = (
                "the references are identical, so the automatic threshold is 0: use varied references or set threshold"
            )
            raise ValueError(msg)
        heats, masks, previews, scores = [], [], [], []
        for i in range(images.shape[0]):
            _mm().throw_exception_if_processing_interrupted()
            image = convert.frame(images, i, dev).float()
            with node_errors():
                r = bank.score(image)
            heat = (r.heatmap / (2 * thr)).clamp(0, 1)
            heats.append(heat)
            masks.append(r.heatmap > thr)
            previews.append(
                image * (1 - 0.6 * heat[None]) + 0.6 * heat[None] * torch.tensor(_RGB_CHANGE, device=dev)[:, None, None]
            )
            scores.append({"score": round(r.score, 4), "anomalous": bool(r.score > thr)})
        out = _out_device()
        report = {"model": bank.model, "references": bank.shots, "threshold": round(float(thr), 4), "images": scores}
        return (
            convert.to_mask(heats, out),
            convert.to_mask(masks, out),
            convert.to_image(previews, out),
            convert.to_json(report),
        )


NODES = (
    ("Localize", Localize, "Localize photos in an SfM model ({pack})"),
    ("ChangeDetection", ChangeDetection, "Change detection ({pack})"),
    ("Curate", Curate, "Curate image folder ({pack})"),
    ("AnomalyInspector", AnomalyInspector, "Anomaly inspector ({pack})"),
)
