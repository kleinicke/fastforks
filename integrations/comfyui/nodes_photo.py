"""Nodes of the classical photo pipelines: chessboard calibration, photo-stack merges and the planar mosaic."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from fastforks import calibration, restoration
from fastforks.matching import mosaic

from . import convert
from .nodes import _mm, _Node, _out_device, node_errors
from .nodes_geometry import _folder
from .nodes_pipelines import _SIZE_TIP, _finite, _Pipeline, _size

BOARD_MODELS = ["opencv", "radtan", "pinhole", "kb4"]
BOARD_TYPES = ["chessboard", "charuco"]
CHARUCO_DICTIONARIES = [
    *(f"{n}x{n}_{k}" for n in (4, 5, 6, 7) for k in (50, 100, 250, 1000)),
    "aruco_original",
    "apriltag_16h5",
    "apriltag_25h9",
    "apriltag_36h10",
    "apriltag_36h11",
    "aruco_mip_36h12",
]
SAVE_AS = ["none", "opencv", "ros", "kalibr"]
MERGES = ["exposure fusion", "exposure hdr", "focus stack", "burst", "clean plate"]


def _photos(images: torch.Tensor, what: str, least: int) -> list[torch.Tensor]:
    """The images of a batch as `[3, H, W]` on the CPU; at least `least`."""
    if images.shape[0] < least:
        msg = f"{what}: needs at least {least} photos, got {images.shape[0]}; batch them (e.g. with Batch Images)"
        raise ValueError(msg)
    return [convert.frame(images, i, torch.device("cpu")) for i in range(images.shape[0])]


def _camera(cam: Any, std: dict[str, float] | None = None) -> dict[str, Any]:  # noqa: ANN401 - a fastforks camera
    out = {"model": cam.model_id, "width": cam.width, "height": cam.height, "fx": cam.fx, "fy": cam.fy}
    out |= {"cx": cam.cx, "cy": cam.cy, "coefficients": [float(getattr(cam, n)) for n in cam.coefficient_names]}
    return out | ({"std": std} if std else {})


class CalibrateBoard(_Node):
    """Camera intrinsics (and a stereo rig) from photos of a printed chessboard or ChArUco board."""

    DESCRIPTION = (
        "Calibrates a camera from 3 or more photos of a flat chessboard or ChArUco board in different poses (tilted,"
        " also near the image corners): finds the inner corners (ChArUco: also where only part of the board is in"
        " the photo), solves the intrinsics and distortion (Levenberg-Marquardt) and"
        " optionally writes an OpenCV / ROS / Kalibr file to the output folder. With images 2 (the second camera's"
        " photos taken at the same moments, same count) it calibrates the stereo pair. Views with a misdetected"
        " board are left out (used in the JSON)."
    )
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("preview", "calibration")
    OUTPUT_TOOLTIPS = (
        "The photos with the found board outlined in green (camera 1; ChArUco: a box per corner found).",
        "JSON: the camera(s) (fx fy cx cy, coefficients, std), RMS error in pixels, used views, the rig pose, file.",
    )
    NO_MODEL = "it finds the board corners and solves the camera"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        corner = {
            "min": 2,
            "max": 64,
            "tooltip": "Chessboard: inner corners (a board of 10 x 7 squares has 9 x 6). ChArUco: squares (as"
            " cv2.aruco.CharucoBoard).",
        }
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The board photos of camera 1 as one batch (3 or more, one size)."}),
                "columns": ("INT", {"default": 9, **corner}),
                "rows": ("INT", {"default": 6, **corner}),
                "square_mm": (
                    "FLOAT",
                    {"default": 25.0, "min": 0.01, "max": 10000.0, "step": 0.1, "tooltip": "Side of one square."},
                ),
                "camera_model": (
                    BOARD_MODELS,
                    {
                        "default": "opencv",
                        "tooltip": "opencv: k1 k2 p1 p2 k3 (cv2.calibrateCamera); radtan: k3 fixed (fewer views);"
                        " pinhole: no distortion; kb4: fisheye lenses.",
                    },
                ),
                "save_as": (
                    SAVE_AS,
                    {
                        "default": "none",
                        "tooltip": "Write fastforks_camera_<format>.yaml (stereo_ / camchain_ for a pair) to the output"
                        " folder; ros holds one camera.",
                    },
                ),
            },
            "optional": {
                "images2": (
                    "IMAGE",
                    {"tooltip": "Camera 2's photos taken with camera 1's (same count): a stereo rig."},
                ),
                "board": (
                    BOARD_TYPES,
                    {
                        "default": "chessboard",
                        "tooltip": "charuco: a chessboard with ArUco markers in the white squares (OpenCV's layout);"
                        " partly visible boards count.",
                    },
                ),
                "marker_mm": (
                    "FLOAT",
                    {
                        "default": 18.0,
                        "min": 0.01,
                        "max": 10000.0,
                        "step": 0.1,
                        "tooltip": "ChArUco: side of one marker (smaller than the square).",
                    },
                ),
                "dictionary": (
                    CHARUCO_DICTIONARIES,
                    {"default": "5x5_100", "tooltip": "ChArUco: the marker dictionary (cv2.aruco.DICT_...)."},
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        images: torch.Tensor,
        columns: int,
        rows: int,
        square_mm: float,
        camera_model: str,
        save_as: str,
        images2: torch.Tensor | None = None,
        board: str = "chessboard",
        marker_mm: float = 18.0,
        dictionary: str = "5x5_100",
    ) -> tuple[torch.Tensor, str]:
        """Calibrate camera 1 (or the pair)."""
        device = _mm().get_torch_device()
        first = _photos(images, "images", 3)
        out: dict[str, Any]
        with node_errors():
            spec: tuple[int, int] | calibration.Charuco = (columns, rows)
            square: float | None = square_mm / 1000
            if board == "charuco":
                spec = calibration.Charuco((columns, rows), square_mm / 1000, marker_mm / 1000, dictionary)
                square = None
            if images2 is None:
                cal = calibration.calibrate_board(first, spec, square, model=camera_model, device=device)  # ty: ignore[invalid-argument-type]
                corners = cal.corners
                out = {"camera": _camera(cal.camera, cal.std), "rms": cal.rms, "used": cal.used.tolist()}
            else:
                sets = [first, _photos(images2, "images2", 3)]
                rig = calibration.calibrate_rig(sets, spec, square, model=camera_model, device=device)  # ty: ignore[invalid-argument-type]
                cal, corners = rig, rig.corners[0]
                out = {"cameras": [_camera(c) for c in rig.cameras], "rms": rig.rms}
                out |= {"camera_rms": rig.camera_rms.tolist(), "used": rig.used.tolist()}
                out |= {"rotation": rig.rotations[1].tolist(), "translation_m": rig.translations[1].tolist()}
            if save_as != "none":
                name = "camchain" if save_as == "kalibr" else "stereo" if images2 is not None else "camera"
                path = Path(_folder("output")) / f"fastforks_{name}_{save_as}.yaml"  # replaced by the next run
                out["file"] = str(cal.save(path, save_as))  # ty: ignore[invalid-argument-type]
        shown = []
        for img, c in zip(first, corners, strict=True):
            if c is None:
                quad, width = np.zeros((0, 4, 2)), 3
            elif isinstance(spec, calibration.Charuco):  # a small box per corner found
                box = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * max(2.0, img.shape[1] / 200)
                quad, width = c[np.isfinite(c[:, 0])][:, None] + box, 1
            else:
                quad, width = c[[0, columns - 1, columns * rows - 1, columns * (rows - 1)]][None], 3
            shown.append(convert.draw_quads(img, torch.from_numpy(quad).float(), width=width))
        return convert.to_image(shown, _out_device()), convert.to_json(out)


class MergePhotos(_Pipeline):
    """One photo from a stack of photos of one scene: exposure bracket, focus stack, noisy burst or clean plate."""

    DESCRIPTION = (
        "Merges a batch of photos of one scene into one photo, aligned with the matcher: exposure fusion (Mertens) or"
        " an HDR radiance merge (tone mapped) of an exposure bracket, a focus stack (sharp everywhere, plus depth"
        " from focus), a noisy burst (less noise, moving parts kept sharp) or a clean plate (the empty place without"
        " passers-by). align none skips the matcher (a tripod, a rail, a microscope)."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "info")
    OUTPUT_TOOLTIPS = (
        "The merged photo.",
        (
            "focus stack: confidence; burst: share of the other frames merged per pixel; clean plate: where no photo"
            " showed it empty (inpaint it); exposures: where a photo was left out as moved (ghosts)."
        ),
        "JSON: used photos, reference, exposures (hdr), homographies, seconds.",
    )
    TASK = "matching"
    DEFAULT = "aliked-lightglue"  # the library's default aligner (Apache-2.0 / BSD-3)
    TAKES = frozenset({"image1", "image2"})
    NAME = "Merge photos"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that run on an image pair."""
        return cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The photos as one batch (focus stacks in focus order)."}),
                **cls._common(),
                "merge": (MERGES, {"default": "exposure fusion", "tooltip": "What the photos are."}),
                "align": (
                    ["auto", "none"],
                    {"default": "auto", "tooltip": "auto: align with the matcher; none: already aligned."},
                ),
                "max_size": ("INT", {"default": 1600, "min": 0, "max": 16384, "tooltip": _SIZE_TIP}),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        images: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        merge: str,
        align: str,
        max_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Merge the batch."""
        photos = _photos(images, "images", 3 if merge == "clean plate" else 2)
        auto = {"focus stack": "similarity", "burst": "homography"}.get(merge, "homography")
        how: Any = auto if align == "auto" else "none"
        kw: dict[str, Any] = {"align": how, "max_size": _size(max_size)}
        if how != "none":
            kw["matcher"] = self._load(model, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        info: dict[str, Any] = {}
        with node_errors():
            if merge == "burst":
                b = restoration.merge_burst(photos, **kw)
                mask = (b.merged - 1) / max(len(photos) - 1, 1)
                info |= {"align": b.align, "share": _finite(b.share), "reference": b.reference, "seconds": b.seconds}
                image = b.image
            else:
                if merge.startswith("exposure"):
                    method = "hdr" if merge == "exposure hdr" else "fusion"
                    r: Any = restoration.merge_exposures(photos, method=method, **kw)
                    mask = r.ghosts.float().amax(0)
                    info |= {"exposures": _finite(r.exposures), "method": r.method}
                elif merge == "focus stack":
                    r = restoration.focus_stack(photos, **kw)
                    mask = r.confidence.float()
                else:
                    r = restoration.clean_plate(photos, **kw)
                    mask = r.uncertain.float()
                info |= {"used": r.used.tolist(), "reference": r.reference, "seconds": r.seconds}
                info["homographies"] = [[_finite(x) for x in h] for h in r.homographies]
                image = r.image
        out = _out_device()
        return convert.to_image([image], out), convert.to_mask([mask], out), convert.to_json(info)


class Mosaic(_Pipeline):
    """A mosaic of overlapping photos of a flat scene (wall, whiteboard, map, flat ground from above)."""

    DESCRIPTION = (
        "Mosaics overlapping photos of a flat scene (a wall, a whiteboard, a document, a map, flat ground from a"
        " drone): matches the pairs, refines all homographies jointly and blends the photos with gain compensation."
        " For a scene with depth taken from one standpoint use Stitch."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("mosaic", "mask", "info")
    OUTPUT_TOOLTIPS = (
        "The mosaic, black outside the photos.",
        "1 where a photo covers it.",
        "JSON: used photos, photo -> mosaic homographies, gains, median transfer error (pixels).",
    )
    TASK = "matching"
    DEFAULT = "aliked-lightglue"
    TAKES = frozenset({"image1", "image2"})
    NAME = "Mosaic"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that run on an image pair."""
        return cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The photos as one batch (two or more; scaled to one size)."}),
                **cls._common(),
                "blend": (
                    ["multiband", "feather"],
                    {"default": "multiband", "tooltip": "multiband hides the seams; feather is faster, blurs more."},
                ),
                "pairs": (
                    ["all", "consecutive"],
                    {"default": "all", "tooltip": "all: every pair is matched; consecutive: photo i with i + 1."},
                ),
                "max_size": ("INT", {"default": 1600, "min": 0, "max": 16384, "tooltip": _SIZE_TIP}),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self, *, images: torch.Tensor, model: str, backend: str, dtype: str, blend: str, pairs: str, max_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Mosaic the batch."""
        photos = _photos(images, "images", 2)
        matcher = self._load(model, backend, dtype)
        chosen = None if pairs == "all" else [(i, i + 1) for i in range(len(photos) - 1)]
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            m = mosaic(photos, pairs=chosen, blend=blend, matcher=matcher, max_size=_size(max_size))  # ty: ignore[invalid-argument-type]
        info = {"used": m.used.tolist(), "reference": m.reference, "error": m.error, "gains": _finite(m.gains)}
        info["homographies"] = [[_finite(x) for x in h] for h in m.homographies]
        out = _out_device()
        return convert.to_image([m.image], out), convert.to_mask([m.mask.float()], out), convert.to_json(info)


NODES = (
    ("CalibrateBoard", CalibrateBoard, "Calibrate camera from a chessboard ({pack})"),
    ("MergePhotos", MergePhotos, "Merge photos: HDR / focus / burst / clean plate ({pack})"),
    ("Mosaic", Mosaic, "Mosaic flat scenes ({pack})"),
)
