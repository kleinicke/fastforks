"""Node of the structure-from-motion pipeline: an image folder -> COLMAP database and sparse model."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import torch

from fastforks import retrieval as retrieval_task
from fastforks.matching import sfm

from . import convert
from .nodes import (
    _DTYPE_TIP,
    _IMAGE,
    _OLD_BACKENDS,
    DTYPES,
    _mm,
    _Node,
    common,
    labels,
    load,
    model_id,
    model_input,
    node_errors,
    unlisted,
)
from .nodes_geometry import _folder

NO_RETRIEVAL = "none"  # match all pairs
BACKENDS = ["auto", "portable", "kernels"]  # no MLX path: the RANSAC and the matching run in PyTorch
_TIPS = {
    "images_folder": "Folder of the photos (png, jpg, ...), relative to ComfyUI's input folder, e.g. sfm_photos.",
    "matcher": "Matches each picked pair: keypoints + matcher (ALIKED + LightGlue, ...) or dense (LoMa, RoMa, ...).",
    "filename_prefix": "The new folder under ComfyUI's output folder (a number is appended).",
    "retrieval": "Picks the pairs to match; none matches all pairs (slow beyond about 100 photos).",
    "backend": (
        "auto: what measured fastest on this machine (our CUDA kernels where faster, else PyTorch). portable: plain"
        " PyTorch on any device. kernels: our kernels only; a model without them fails with a message. The matcher,"
        " the retrieval model and the RANSAC all use it; SfM has no MLX path."
    ),
    "pairs_per_image": "Each photo is matched with this many of the most similar others (by the retrieval model).",
    "ransac_px": "Inlier threshold of the RANSAC that verifies the matches, in pixels (Sampson distance; 4 as COLMAP).",
}


class Matcher(_Node):
    """The `matcher` dropdown: the matching models (sparse and dense) `sfm.colmap_database` takes."""

    TASK = "matching"
    DEFAULT = sfm.DEFAULT_MATCHER
    TAKES = frozenset({"image1", "image2"})

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that run on an image pair."""
        return cls.runs(mid)


class Retrieval(_Node):
    """The `retrieval` dropdown: the image retrieval models that pick the pairs."""

    TASK = "retrieval"
    DEFAULT = "megaloc"
    TAKES = _IMAGE

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that run on one image."""
        return cls.runs(mid)


def _backend_error(backend: str, node: str = "SfM") -> str:
    """Why `node` cannot run on `backend` ("" if it can); the old names of the other nodes' list are mapped first."""
    backend = _OLD_BACKENDS.get(backend, backend)
    if backend == "mlx":
        return f"backend: {node} has no MLX path (its matching and geometry run in PyTorch); pick auto or portable"
    if backend not in BACKENDS:
        return f"backend must be one of {', '.join(BACKENDS)}, got {backend!r}"
    return ""


@functools.cache
def _helper(base: type[_Node], *, commercial_only: bool) -> type[_Node]:
    """`base` in the pack of the SfM node (a commercial pack lists only its commercial models)."""
    return type(base.__name__, (base,), {"COMMERCIAL_ONLY": commercial_only})


class SfM(_Node):
    """Cameras and a sparse 3D model from a folder of photos: retrieval, matching, verification, COLMAP's mapper."""

    DESCRIPTION = (
        "Structure from motion on a folder of images (a path relative to ComfyUI's input folder): picks the pairs"
        " with a retrieval model, matches them (LoMa, ALIKED + LightGlue, RoMa, ...), verifies the matches, writes a"
        " COLMAP database and runs COLMAP's mapper (pycolmap). Output: a unique folder in ComfyUI's output folder"
        " with database.db and sparse/0 (cameras.bin, images.bin, points3D.bin), the path of the best model and the"
        " counts as JSON. A batch job of minutes; cancel works between the stages, the mapper itself cannot be"
        " interrupted. No dense reconstruction."
    )
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("model_path", "stats")
    OUTPUT_NODE = True
    MAPPERS = ("incremental", "global")
    # TASK stays None: two model dropdowns (`matcher`, `retrieval`), checked in `VALIDATE_INPUTS`

    @classmethod
    def _dropdown(cls, base: type[_Node]) -> tuple[list[str], dict[str, Any]]:
        return model_input(_helper(base, commercial_only=cls.COMMERCIAL_ONLY))

    @classmethod
    def dropdowns(cls) -> dict[str, type[_Node]]:
        """The `matcher` and `retrieval` dropdowns."""
        return {
            "matcher": _helper(Matcher, commercial_only=cls.COMMERCIAL_ONLY),
            "retrieval": _helper(Retrieval, commercial_only=cls.COMMERCIAL_ONLY),
        }

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        matchers, m_opts = cls._dropdown(Matcher)
        retrievals, r_opts = cls._dropdown(Retrieval)
        return {
            "required": {
                "images_folder": ("STRING", {"default": "sfm_photos", "tooltip": _TIPS["images_folder"]}),
                "matcher": (matchers, {**m_opts, "tooltip": _TIPS["matcher"]}),
                "retrieval": ([*retrievals, NO_RETRIEVAL], {**r_opts, "tooltip": _TIPS["retrieval"]}),
                "backend": (BACKENDS, {"default": "auto", "tooltip": _TIPS["backend"]}),
                "dtype": (DTYPES, {"default": "auto", "tooltip": _DTYPE_TIP}),
                "pairs_per_image": ("INT", {"default": 20, "min": 1, "max": 1000, "tooltip": _TIPS["pairs_per_image"]}),
                "ransac_px": (
                    "FLOAT",
                    {"default": 4.0, "min": 0.1, "max": 100.0, "step": 0.1, "tooltip": _TIPS["ransac_px"]},
                ),
                "single_camera": ("BOOLEAN", {"default": False, "tooltip": "One intrinsics set for same-size images."}),
                "mapper": (list(cls.MAPPERS), {"default": "incremental", "tooltip": "global = GLOMAP."}),
                "filename_prefix": ("STRING", {"default": "fastforks/sfm", "tooltip": _TIPS["filename_prefix"]}),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, matcher: str | None = None, retrieval: str | None = None, backend: str | None = None
    ) -> bool | str:
        """Like the one-dropdown nodes: a listed entry (any licence tag), else why not; old backend names map."""
        if backend is not None and (msg := _backend_error(backend)):
            return msg
        for value, base in ((matcher, Matcher), (retrieval, Retrieval)):
            if value is None or value == NO_RETRIEVAL:
                continue
            helper = _helper(base, commercial_only=cls.COMMERCIAL_ONLY)
            if model_id(value) not in {model_id(e) for e in labels(helper.ids())}:
                return unlisted(value, helper)
        return True

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        images_folder: str,
        matcher: str,
        retrieval: str,
        backend: str,
        dtype: str,
        pairs_per_image: int,
        ransac_px: float,
        single_camera: bool,
        mapper: str,
        filename_prefix: str,
    ) -> tuple[str, str]:
        """Run the pipeline into a new output folder."""
        import comfy.utils  # noqa: PLC0415 - ComfyUI only

        if msg := _backend_error(backend):
            raise ValueError(msg)
        src = convert.resolve_path(images_folder, "images_folder", kind="folder")
        prefix = convert.output_prefix(filename_prefix, "fastforks/sfm")
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name)
        matcher_model = load(matcher, backend, dtype)
        retrieval_model = None if retrieval == NO_RETRIEVAL else load(retrieval, backend, dtype)
        bar = comfy.utils.ProgressBar(4)

        def progress(_stage: str, done: int) -> None:
            _mm().throw_exception_if_processing_interrupted()
            bar.update_absolute(done, 4)

        with node_errors():
            stats = sfm.reconstruct(
                src,
                out,
                mapper=mapper,  # ty: ignore[invalid-argument-type]
                matcher=matcher_model,
                retrieval=retrieval_model,
                k=pairs_per_image,
                threshold=ransac_px,
                single_camera=single_camera,
                mode=backend,
                progress=progress,
            )
        bar.update_absolute(4, 4)
        if stats.model is None:
            msg = (
                f"the mapper registered no model from {stats.database.images} images ({stats.database.verified} of"
                f" {stats.database.pairs} pairs verified): the photos need to overlap; the database is in {out}"
            )
            raise ValueError(msg)
        info = {
            "images": stats.database.images,
            "pairs": stats.database.pairs,
            "verified_pairs": stats.database.verified,
            "models": stats.models,
            "registered_images": stats.registered,
            "points": stats.points,
            "seconds": {**stats.database.seconds, "mapping": stats.seconds},
            "output": str(out),
        }
        return str(stats.model), convert.to_json(info)


class RetrieveImages(_Node):
    """The most similar images of a batch, or of a gallery for each query image (place recognition)."""

    DESCRIPTION = (
        "Describes every image with a retrieval model (MegaLoc, DINOv2, ...) and searches the descriptors. top_k: for"
        " each image of the batch the k most similar images of the gallery (without a gallery: of the batch itself,"
        " leaving out the image). pairs: the image pairs to match of the batch (each image with its k nearest). Output:"
        " JSON with the indices (0-based in the batch / gallery) and the cosine similarities."
    )
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("index",)
    OUTPUT_TOOLTIPS = (
        "JSON: top_k {index [[gallery image of each rank] per query], scores}; pairs {pairs [[i, j], ...]} (i < j).",
    )
    TASK = "retrieval"
    DEFAULT = "megaloc"
    TAKES = _IMAGE
    MODES = ("top_k", "pairs")

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that run on one image."""
        return cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The query images (top_k) or the images to pair (pairs)."}),
                **common(cls),
                "mode": (list(cls.MODES), {"default": "top_k", "tooltip": "top_k: neighbours of each image; pairs."}),
                "k": (
                    "INT",
                    {"default": 5, "min": 1, "max": 1000, "tooltip": "Neighbours per image (cut to the size)."},
                ),
            },
            "optional": {
                "gallery": ("IMAGE", {"tooltip": "top_k: the images to search (default: the query batch itself)."}),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        mode: str,
        k: int,
        gallery: torch.Tensor | None = None,
    ) -> tuple[str]:
        """Search the descriptors."""
        if mode == "pairs" and gallery is not None:
            msg = "pairs matches the images of one batch: leave gallery unconnected"
            raise ValueError(msg)
        m = load(model, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()

        def describe(batch: torch.Tensor) -> torch.Tensor:
            return torch.stack([m(convert.frame(batch, i, m.device)).descriptor for i in range(batch.shape[0])])

        with node_errors():
            query = describe(image)
            if mode == "pairs":
                if query.shape[0] < 2:  # noqa: PLR2004 - a pair needs two images
                    msg = "pairs needs at least 2 images in the batch"
                    raise ValueError(msg)
                out: dict[str, Any] = {"pairs": retrieval_task.pairs(query, k=min(k, query.shape[0] - 1))}
            else:
                base = describe(gallery) if gallery is not None else None
                n = (query if base is None else base).shape[0] - (base is None)
                if n < 1:
                    msg = "top_k needs at least 2 images (or a gallery)"
                    raise ValueError(msg)
                scores, index = retrieval_task.top_k(query, base, k=min(k, n))
                out = {"index": index, "scores": scores}
        return (convert.to_json(out),)


NODES = (
    ("SfM", SfM, "Structure from motion ({pack})"),
    ("RetrieveImages", RetrieveImages, "Retrieve similar images ({pack})"),
)
