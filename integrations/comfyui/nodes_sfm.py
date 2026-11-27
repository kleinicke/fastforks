"""Node of the structure-from-motion pipeline: an image folder -> COLMAP database and sparse model."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

from fastforks.matching import sfm

from . import convert
from .nodes import (
    _IMAGE,
    BACKENDS,
    DTYPES,
    _mm,
    _Node,
    labels,
    load,
    model_id,
    model_input,
    node_errors,
    unlisted,
)
from .nodes_geometry import _folder

NO_RETRIEVAL = "none (match all pairs)"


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


@functools.cache
def _helper(base: type[_Node], *, commercial_only: bool) -> type[_Node]:
    """`base` in the pack of the SfM node (a commercial pack lists only its commercial models)."""
    return type(base.__name__, (base,), {"COMMERCIAL_ONLY": commercial_only})


class SfM(_Node):
    """Cameras and a sparse 3D model from a folder of photos: retrieval, matching, verification, COLMAP's mapper."""

    DESCRIPTION = (
        "Structure from motion on a folder of images (a path, or relative to ComfyUI's input folder): picks the pairs"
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
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        matchers, m_opts = cls._dropdown(Matcher)
        retrievals, r_opts = cls._dropdown(Retrieval)
        return {
            "required": {
                "images_folder": ("STRING", {"default": "", "tooltip": "Folder of the photos (png, jpg, ...)."}),
                "matcher": (matchers, m_opts),
                "retrieval": ([*retrievals, NO_RETRIEVAL], r_opts),
                "backend": (BACKENDS, {"default": "auto"}),
                "dtype": (DTYPES, {"default": "auto"}),
                "pairs_per_image": ("INT", {"default": 20, "min": 1, "max": 1000, "tooltip": "Most similar others."}),
                "threshold": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 100.0, "step": 0.1}),
                "single_camera": ("BOOLEAN", {"default": False, "tooltip": "One intrinsics set for same-size images."}),
                "mapper": (list(cls.MAPPERS), {"default": "incremental", "tooltip": "global = GLOMAP."}),
                "filename_prefix": ("STRING", {"default": "fastforks/sfm"}),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name
        cls, matcher: str | None = None, retrieval: str | None = None, backend: str | None = None
    ) -> bool | str:
        """Like the one-dropdown nodes: a listed entry (any licence tag), else why not."""
        if backend is not None and backend not in BACKENDS:
            return f"backend must be one of {', '.join(BACKENDS)}, got {backend!r}"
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
        threshold: float,
        single_camera: bool,
        mapper: str,
        filename_prefix: str,
    ) -> tuple[str, str]:
        """Run the pipeline into a new output folder."""
        import comfy.utils  # noqa: PLC0415 - ComfyUI only

        src = convert.resolve_path(images_folder, _folder("input"), directory=True)
        prefix = convert.output_prefix(filename_prefix, "fastforks/sfm")
        out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name)
        matcher_model = load(matcher, backend, dtype)
        retrieval_model = None if retrieval == NO_RETRIEVAL else load(retrieval, backend, "auto")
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
                threshold=threshold,
                single_camera=single_camera,
                mode=backend if backend in {"portable", "kernels"} else "auto",  # ty: ignore[invalid-argument-type]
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


NODES = (("SfM", SfM, "Structure from motion ({pack})"),)
