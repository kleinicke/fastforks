"""Nodes of the multi-step pipelines: panorama stitching, video stabilisation, measuring, depth from two photos."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from fastforks.depth import measure
from fastforks.flow import stabilize
from fastforks.matching import stitch
from fastforks.stereo import from_photos

from . import convert
from .nodes import (
    _DTYPE_TIP,
    _PREVIEW_TIP,
    _RAW_TIP,
    _STEREO_CLIP,
    DTYPES,
    _depth,
    _inputs,
    _mm,
    _Node,
    _out_device,
    check_model,
    each,
    load,
    model_id,
    model_input,
    node_errors,
)
from .nodes_geometry import _folder
from .nodes_scene import _MODEL_3D_TIP, file_3d
from .nodes_sfm import BACKENDS, _backend_error, _helper

_SIZE_TIP = "Longest side the images are scaled down to for the models, in pixels (0: full size)."
_FOCAL_TIP = "Focal length of the photos in pixels (as the image is given, principal point at the centre)."


def _backend_tip(node: str) -> str:
    return (
        "auto: what measured fastest on this machine (our CUDA kernels where faster, else PyTorch). portable: plain"
        " PyTorch on any device. kernels: our kernels only; a model without them fails with a message. The models"
        f" and the geometry run on it; {node} has no MLX path."
    )


def _size(max_size: int) -> int | None:
    return max_size or None


def _finite(x: torch.Tensor) -> list[Any]:
    """A float tensor as a JSON list with NaN as null."""
    return [None if isinstance(v, float) and not math.isfinite(v) else v for v in x.tolist()]


def _num(v: float | None) -> float | None:
    return None if v is None or not math.isfinite(v) else v


class _Pipeline(_Node):
    """A pipeline node: its model dropdown, backends without MLX (the geometry runs in PyTorch), one `run`."""

    NAME = ""  # how the backend messages name the node

    @classmethod
    def _common(cls) -> dict[str, Any]:
        return {
            "model": model_input(cls),
            "backend": (BACKENDS, {"default": "auto", "tooltip": _backend_tip(cls.NAME)}),
            "dtype": (DTYPES, {"default": "auto", "tooltip": _DTYPE_TIP}),
        }

    @classmethod
    def VALIDATE_INPUTS(cls, model: str | None = None, backend: str | None = None) -> bool | str:  # noqa: N802
        """The model check of every node; backends without `mlx`."""
        if backend is not None and (msg := _backend_error(backend, cls.NAME)):
            return msg
        return super().VALIDATE_INPUTS(model)

    @classmethod
    def _load(cls, model: str, backend: str, dtype: str) -> Any:  # noqa: ANN401 - a fastforks model
        if msg := _backend_error(backend, cls.NAME):
            raise ValueError(msg)
        return load(model, backend, dtype)


class Stitch(_Pipeline):
    """A panorama from photos taken from one standpoint."""

    DESCRIPTION = (
        "Stitches a batch of photos taken from one standpoint (the camera turns, it does not move) into a panorama:"
        " matches the pairs, estimates the rotations and focal lengths, projects and blends the photos. Photos that"
        " overlap too little with the others are left out (the cameras JSON lists the used ones). A moved camera"
        " gives ghosts at the seams."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("panorama", "mask", "cameras")
    OUTPUT_TOOLTIPS = ("The panorama, black outside the photos.", "1 where a photo covers the panorama.", "JSON.")
    TASK = "matching"
    DEFAULT = "aliked-lightglue"  # the library's default (Apache-2.0 / BSD-3)
    TAKES = frozenset({"image1", "image2"})
    NAME = "Stitch"
    PAIRS = ("all", "consecutive", "loop")

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that run on an image pair."""
        return cls.runs(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The photos as one batch (two or more, one camera)."}),
                **cls._common(),
                "projection": (
                    ["auto", "spherical", "cylindrical", "planar"],
                    {
                        "default": "auto",
                        "tooltip": "planar keeps straight lines (under ~140 degrees), cylindrical keeps vertical"
                        " lines (wide horizontal panoramas), spherical any view; auto picks by the spread.",
                    },
                ),
                "blend": (
                    ["multiband", "feather"],
                    {"default": "multiband", "tooltip": "multiband hides the seams; feather is faster, blurs more."},
                ),
                "pairs": (
                    list(cls.PAIRS),
                    {
                        "default": "all",
                        "tooltip": "all: every pair is matched (n(n-1)/2 matcher calls). consecutive: only photo i"
                        " with i+1 (a long ordered sequence). loop: consecutive plus the last with the first (a full"
                        " circle).",
                    },
                ),
                "focal_px": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100000.0,
                        "step": 1.0,
                        "tooltip": f"{_FOCAL_TIP} Kept fixed; 0 estimates it.",
                    },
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
        projection: str,
        blend: str,
        pairs: str,
        focal_px: float,
        max_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Stitch the batch."""
        n = images.shape[0]
        if n < 2:  # noqa: PLR2004
            msg = "images: a panorama needs at least two photos; batch them (e.g. with a Batch Images node)"
            raise ValueError(msg)
        matcher = self._load(model, backend, dtype)
        chain = [(i, i + 1) for i in range(n - 1)] + ([(n - 1, 0)] if pairs == "loop" else [])
        chosen = None if pairs == "all" else chain
        photos = [convert.frame(images, i, torch.device("cpu")) for i in range(n)]
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            p = stitch(
                photos,
                pairs=chosen,
                projection=projection,  # ty: ignore[invalid-argument-type]
                blend=blend,  # ty: ignore[invalid-argument-type]
                focal=focal_px or None,
                matcher=matcher,
                max_size=_size(max_size),
            )
        cameras = {
            "projection": p.projection,
            "size": [p.image.shape[2], p.image.shape[1]],
            "scale": p.scale,
            "origin": list(p.origin),
            "used": p.used.tolist(),
            "focals": _finite(p.focals),
            "rotations": [[_finite(row) for row in r] for r in p.rotations],
            "gains": _finite(p.gains),
        }
        out = _out_device()
        return convert.to_image([p.image], out), convert.to_mask([p.mask.float()], out), convert.to_json(cameras)


class Stabilize(_Pipeline):
    """A shaky video steadied: the camera path is smoothed and each frame warped onto it."""

    DESCRIPTION = (
        "Stabilises the frames of one video: optical flow between consecutive frames gives the camera path, which is"
        " smoothed over time; every frame is warped onto the smooth path and zoomed (up to max_crop) so no border"
        " shows. Same frame count and size out."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("frames", "borders", "stats")
    OUTPUT_TOOLTIPS = (
        "The stabilised frames.",
        "1 where a frame shows no image (black border; borders black, or where max_crop did not suffice).",
        "JSON.",
    )
    TASK = "flow"
    DEFAULT = "neuflow-v2"  # the library's default (Apache-2.0)
    TAKES = frozenset({"image1", "image2"})
    NAME = "Stabilize"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": "The frames of one video in time order (two or more, one size)."}),
                **cls._common(),
                "smoothing": (
                    "FLOAT",
                    {
                        "default": 15.0,
                        "min": 0.5,
                        "max": 1000.0,
                        "step": 0.5,
                        "tooltip": "Path smoothing in frames (Gaussian sigma): larger is steadier and needs a larger"
                        " crop; 15 is half a second at 30 fps.",
                    },
                ),
                "max_crop": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 0.49,
                        "step": 0.01,
                        "tooltip": "Largest share of the width and height cut away to hide the borders (0.1 = 10 %);"
                        " where the smooth path needs more it follows the shaky one more closely.",
                    },
                ),
                "borders": (
                    ["crop", "black"],
                    {
                        "default": "crop",
                        "tooltip": "crop: zoom in (up to max_crop) so no border shows. black: no zoom, the full smooth"
                        " path, black borders (max_crop is ignored).",
                    },
                ),
                "motion": (
                    ["similarity", "affine", "homography"],
                    {
                        "default": "similarity",
                        "tooltip": "Camera motion between frames: similarity (shift, rotation, zoom; robust), affine,"
                        " or homography (also perspective; a turning camera or a flat scene).",
                    },
                ),
                "max_size": (
                    "INT",
                    {
                        "default": 960,
                        "min": 0,
                        "max": 16384,
                        "tooltip": "Longest side the frames are scaled down to for the flow, in pixels (0: full"
                        " size); the output keeps the input size.",
                    },
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        frames: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        smoothing: float,
        max_crop: float,
        borders: str,
        motion: str,
        max_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Stabilise the clip."""
        if frames.shape[0] < 2:  # noqa: PLR2004
            msg = "frames: a video needs at least two frames; load the clip as a batch (e.g. a Load Video node)"
            raise ValueError(msg)
        flow = self._load(model, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            v = stabilize(
                frames[..., :3].permute(0, 3, 1, 2),  # torch frames are CHW (a view, no copy)
                smoothing=smoothing,
                max_crop=None if borders == "black" else max_crop,
                motion=motion,  # ty: ignore[invalid-argument-type]
                flow=flow,
                max_size=_size(max_size),
            )
        out = _out_device()
        t, _, h, w = v.frames.shape
        image = torch.empty(t, h, w, 3, device=out)
        for a in range(0, t, 16):  # uint8 -> float in chunks: one float copy of the clip at a time
            image[a : a + 16] = v.frames[a : a + 16].to(out).permute(0, 2, 3, 1).float().div_(255)
        stats = {
            "frames": t,
            "zoom": v.zoom,
            "still_pairs": int((v.inliers == 0).sum()),
            "inliers": v.inliers.tolist(),
            "warps": v.warps.tolist(),
        }
        return image, (~v.mask).float().to(out), convert.to_json(stats)


def _takes_k(mid: str) -> bool:
    """Whether the model takes camera intrinsics (the contract lists unused inputs too)."""
    return _inputs.of(mid).get("intrinsics") in {"required", "optional"}


class Measure(_Pipeline):
    """Sizes of an object (mask) and distances between pixel pairs, from metric 3D points of one photo."""

    DESCRIPTION = (
        "Measures in metres from one photo with a metric depth model: the object of the mask (length, width, height"
        " above the floor or table it stands on, visible area, volume down to that support) and the 3D distance of"
        " pixel pairs. Monocular depth is accurate to a few percent at best, worse far away; a known focal length"
        " helps."
    )
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("preview", "measurements")
    OUTPUT_TOOLTIPS = ("The photo with the measured pixels tinted and the distances drawn.", "JSON, metres.")
    TASK = "depth"
    DEFAULT = "moge-2-vitb-normal"  # the library's default (non-commercial weights)
    COMMERCIAL_DEFAULT = "da3metric-large"
    NAME = "Measure"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Metric depth models that give 3D points: their own camera estimate, or intrinsics passed in."""
        if not _depth(mid, video=False):
            return False
        card = _card(mid)
        camera = {"points", "intrinsics"} & set(card.outputs) or _takes_k(mid)
        return card.output_info.get("kind") == "metric" and bool(camera)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The photo (a batch: each image with its mask)."}),
                **cls._common(),
                "between": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Pixel pairs whose 3D distance is wanted: 'x1,y1; x2,y2' (more pairs: four points,"
                        " six, ...). Empty: only the mask.",
                    },
                ),
                "plane": (
                    ["auto", "none"],
                    {
                        "default": "auto",
                        "tooltip": "auto: the floor / table under the object is fitted around the mask (height and"
                        " volume above it). none: only length and width.",
                    },
                ),
                "erode": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 64,
                        "tooltip": "Pixels removed from the mask edge (mixed depth at object edges).",
                    },
                ),
                "focal_px": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100000.0,
                        "step": 1.0,
                        "tooltip": (
                            f"{_FOCAL_TIP} At 0, the model supplies the camera if available."
                            " DA3 Metric assumes 300 px at network input size. Enter the actual focal length"
                            " in pixels at the original image size for metric scale."
                        ),
                    },
                ),
            },
            "optional": {"mask": ("MASK", {"tooltip": "The object to measure (one mask, or one per image)."})},
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        between: str,
        plane: str,
        erode: int,
        focal_px: float,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, str]:
        """Measure every image."""
        pts = convert.points(between, "between")
        if len(pts) % 2:
            msg = f"between: {len(pts)} points; give them in pairs ('x1,y1; x2,y2')"
            raise ValueError(msg)
        if mask is None and not pts:
            msg = "mask: nothing to measure; connect a mask of the object (e.g. from Segment) or fill in between"
            raise ValueError(msg)
        mid = model_id(model)
        takes_k, own = _takes_k(mid), {"points", "intrinsics"} & set(_card(mid).outputs)
        if focal_px and not takes_k:
            msg = f"focal_px: {mid} takes no camera intrinsics; set 0 (it estimates the camera itself)"
            raise ValueError(msg)
        if not focal_px and not own:
            msg = f"focal_px: {mid} estimates no camera; enter the focal length in pixels, or pick moge-2-vitb-normal"
            raise ValueError(msg)
        n, h, w = image.shape[0], image.shape[1], image.shape[2]
        if mask is not None and tuple(mask.shape[-2:]) != (h, w):
            msg = f"mask: {mask.shape[-1]}x{mask.shape[-2]} pixels, the image {w}x{h}; give the mask of this image"
            raise ValueError(msg)
        m = self._load(model, backend, dtype)
        k = None
        if focal_px:
            k = torch.tensor([[focal_px, 0.0, (w - 1) / 2], [0.0, focal_px, (h - 1) / 2], [0.0, 0.0, 1.0]])
        pairs = torch.tensor(pts).reshape(-1, 2, 2) if pts else None

        def one(i: int) -> tuple[torch.Tensor, dict[str, Any]]:
            obj = None if mask is None else convert.from_mask(mask, i, m.device) > 0.5  # noqa: PLR2004
            r = measure(
                convert.frame(image, i, m.device),
                obj,
                between=pairs,
                plane="auto" if plane == "auto" else None,
                erode=erode,
                model=m,
                intrinsics=k,
            )
            info = {
                "length": _num(r.length),
                "width": _num(r.width),
                "height": _num(r.height),
                "area": _num(r.area),
                "volume": _num(r.volume),
                "camera_distance": _num(r.camera_distance),
                "distances": None if r.distances is None else _finite(r.distances),
            }
            return _draw(image[i], r.mask, pts, info), info

        results = each(n, one)
        out = _out_device()
        preview = convert.to_image([p for p, _ in results], out)
        return preview, convert.to_json([info for _, info in results])


def _card(mid: str) -> Any:  # noqa: ANN401 - a ModelCard
    import fastforks  # noqa: PLC0415

    return fastforks.model_card(mid)


def _length(v: float) -> str:
    return f"{v * 100:.1f} cm" if v < 1 else f"{v:.2f} m"


def _draw(image: torch.Tensor, mask: torch.Tensor | None, pts: list[list[float]], info: dict[str, Any]) -> torch.Tensor:
    """`image` `[H, W, 3]`: the measured pixels tinted green, the pairs as red lines with their distance, the sizes."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415 - only this node draws

    rgb = image[..., :3].detach().float().cpu()
    if mask is not None:
        tint = mask.cpu().unsqueeze(-1)
        rgb = torch.where(tint, rgb * 0.6 + torch.tensor([0.0, 0.4, 0.0]), rgb)
    canvas = Image.fromarray(rgb.mul(255).round().clamp(0, 255).byte().numpy())
    draw = ImageDraw.Draw(canvas)
    size = max(12, min(canvas.size) // 30)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1: one small bitmap font
        font = ImageFont.load_default()
    for j, d in enumerate(info["distances"] or []):
        (x1, y1), (x2, y2) = pts[2 * j], pts[2 * j + 1]
        draw.line([(x1, y1), (x2, y2)], fill=(255, 0, 0), width=max(2, size // 6))
        label = "?" if d is None else _length(d)
        draw.text(((x1 + x2) / 2, (y1 + y2) / 2), label, fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=0)
    if info["length"] is not None:
        dims = [info["length"], info["width"]] + ([info["height"]] if info["height"] is not None else [])
        lines = [" x ".join(_length(v) for v in dims), f"area {info['area']:.3g} m2"]
        if info["volume"] is not None:
            lines.append(f"volume {info['volume'] * 1000:.3g} l")
        draw.multiline_text(
            (size // 2, size // 2), "\n".join(lines), fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=0
        )
    return torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)


class StereoMatcher(_Node):
    """The `matcher` dropdown of Depth from two photos: the models that match an image pair."""

    TASK = "matching"
    DEFAULT = "aliked-lightglue"  # the library's default (Apache-2.0 / BSD-3)
    TAKES = frozenset({"image1", "image2"})

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models that run on an image pair."""
        return cls.runs(mid)


class TwoPhotoDepth(_Pipeline):
    """Depth of the first of two photos taken side by side, without a stereo rig or rectification."""

    DESCRIPTION = (
        "Depth from two photos taken a step apart (no rig): matches them, estimates the relative pose, rectifies the"
        " pair and runs a stereo model. With the focal length the depth is metric (in the unit of baseline) and a"
        " point cloud can be saved; without it the map is a projective disparity (near = bright within a region, not"
        " to scale). The maps are at the working size (max_size)."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "FILE_3D", "IMAGE")
    RETURN_NAMES = ("depth", "cameras", "path", "model_3d", "raw")
    OUTPUT_TOOLTIPS = (
        _PREVIEW_TIP,
        "JSON.",
        "The saved .ply under ComfyUI's output folder, or empty.",
        _MODEL_3D_TIP + " The saved point cloud (save_ply), else none.",
        _RAW_TIP
        + " Here the depth in the unit of baseline (0 = unknown), or without focal_px the disparity in pixels.",
    )
    TASK = "stereo"
    DEFAULT = "raft-stereo-sceneflow"  # the library's default (MIT, any disparity range)
    TAKES = frozenset({"left", "right"})
    NAME = "Depth from two photos"

    @classmethod
    def dropdowns(cls) -> dict[str, type[_Node]]:
        """The stereo `model` and the `matcher`."""
        return {"model": cls, "matcher": _helper(StereoMatcher, commercial_only=cls.COMMERCIAL_ONLY)}

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        common = cls._common()
        matchers, opts = model_input(cls.dropdowns()["matcher"])
        return {
            "required": {
                "first": ("IMAGE", {"tooltip": "The photo the depth is of (one image)."}),
                "second": ("IMAGE", {"tooltip": "The same scene from a step to the side (one image, any size)."}),
                "model": common["model"],
                "matcher": (matchers, {**opts, "tooltip": "Matches the photos to find their relative pose."}),
                "backend": common["backend"],
                "dtype": common["dtype"],
                "focal_px": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100000.0,
                        "step": 1.0,
                        "tooltip": f"{_FOCAL_TIP} Both photos from one camera. 0: uncalibrated, a projective"
                        " disparity (no scale, no point cloud).",
                    },
                ),
                "baseline": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0001,
                        "max": 10000.0,
                        "step": 0.01,
                        "tooltip": "Distance between the two camera positions (e.g. 0.1 m): the depth and the cloud"
                        " are in its unit. 1: in baselines.",
                    },
                ),
                "max_size": ("INT", {"default": 1280, "min": 0, "max": 16384, "tooltip": _SIZE_TIP}),
                "save_ply": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "Save the coloured point cloud (needs focal_px)."},
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "fastforks/two_photos", "tooltip": "The .ply under ComfyUI's output folder."},
                ),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, model: str | None = None, matcher: str | None = None, backend: str | None = None
    ) -> bool | str:
        """The stereo model and backend as every pipeline node, then the matcher."""
        if (msg := super().VALIDATE_INPUTS(model, backend)) is not True:
            return msg
        return check_model(matcher, cls.dropdowns()["matcher"])

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        first: torch.Tensor,
        second: torch.Tensor,
        model: str,
        matcher: str,
        backend: str,
        dtype: str,
        focal_px: float,
        baseline: float,
        max_size: int,
        save_ply: bool,
        filename_prefix: str,
    ) -> tuple[torch.Tensor, str, str, object, torch.Tensor]:
        """Depth of the pair."""
        for name, t in (("first", first), ("second", second)):
            if t.shape[0] != 1:
                msg = f"{name}: {t.shape[0]} images; the node takes one photo per input (pick it with Image From Batch)"
                raise ValueError(msg)
        if save_ply and not focal_px:
            msg = "save_ply: a point cloud needs the scale; enter focal_px or turn save_ply off"
            raise ValueError(msg)
        net = self._load(model, backend, dtype)
        match = load(matcher, backend, dtype)
        cpu = torch.device("cpu")
        ks = {}
        if focal_px:
            for key, t in (("k1", first), ("k2", second)):
                h, w = t.shape[1], t.shape[2]
                ks[key] = torch.tensor([[focal_px, 0.0, (w - 1) / 2], [0.0, focal_px, (h - 1) / 2], [0.0, 0.0, 1.0]])
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            r = from_photos(
                convert.frame(first, 0, cpu),
                convert.frame(second, 0, cpu),
                **ks,  # ty: ignore[invalid-argument-type]
                baseline=baseline,
                model=net,
                matcher=match,  # ty: ignore[invalid-argument-type]
                max_size=_size(max_size),
            )
        g = r.matches.geometry
        info: dict[str, Any] = {
            "calibrated": bool(focal_px),
            "size": [r.image.shape[2], r.image.shape[1]],
            "scale": r.scale,
            "flipped": r.flipped,
            "matches": int(r.matches.points1.shape[0]),
            "inliers": int(g.inliers.sum()),
        }
        path = ""
        if focal_px:
            raw = torch.as_tensor(r.stereo.depth()).float()
            preview = convert.depth_image(None, 1.0 / raw, clip=_STEREO_CLIP)
            raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0)
            info |= {"rotation": g.R.tolist(), "translation": (g.t * baseline).tolist()}  # ty: ignore[unresolved-attribute]
            if save_ply:
                prefix = convert.output_prefix(filename_prefix, "fastforks/two_photos")
                out = convert.unique_path(Path(_folder("output")) / prefix.parent, prefix.name, ".ply")
                out.parent.mkdir(parents=True, exist_ok=True)
                r.stereo.save(out)
                path = str(out)
        else:
            raw = torch.as_tensor(r.stereo.disparity).float()
            preview = convert.depth_image(None, raw, clip=_STEREO_CLIP)
            info |= {"fundamental": g.F.tolist(), "H1": r.H1.tolist(), "H2": r.H2.tolist()}  # ty: ignore[unresolved-attribute]
        out, model_3d = _out_device(), file_3d(path) if path else None
        raw = convert.gray_image(raw[None].to(out))
        return convert.to_image([preview], out), convert.to_json(info), path, model_3d, raw


NODES = (
    ("Stitch", Stitch, "Stitch panorama ({pack})"),
    ("Stabilize", Stabilize, "Stabilize video ({pack})"),
    ("Measure", Measure, "Measure objects ({pack})"),
    ("TwoPhotoDepth", TwoPhotoDepth, "Depth from two photos ({pack})"),
)
