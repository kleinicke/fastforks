"""Nodes of the depth effects (refocus, relight, parallax clip) and of video object removal."""

from __future__ import annotations

from typing import Any

import torch

import fastforks
from fastforks.depth import parallax, refocus, relight
from fastforks.restoration import remove_objects

from . import convert
from .nodes import (
    _VIDEO_DEPTH,
    Inpaint,
    _depth,
    _mm,
    _Node,
    _out_device,
    check_model,
    each,
    load,
    model_id,
    model_input,
    node_errors,
    progress_bar,
    takes,
)
from .nodes_pipelines import _Pipeline, _size
from .nodes_sfm import BACKENDS, _backend_error, _helper
from .nodes_video import TrackDetector, _Tracking

_PATHS = ["orbit", "dolly", "dolly_zoom"]
_FILLS = ["stretch", "inpaint"]


def _image_out(frames: torch.Tensor) -> torch.Tensor:
    """uint8 frames `[N, 3, H, W]` as a ComfyUI IMAGE, converted in chunks (one float copy of the clip at a time)."""
    out = _out_device()
    n, _, h, w = frames.shape
    image = torch.empty(n, h, w, 3, device=out)
    for a in range(0, n, 16):
        image[a : a + 16] = frames[a : a + 16].to(out).permute(0, 2, 3, 1).float().div_(255)
    return image


def _geometry(mid: str) -> bool:
    """Whether an image depth model has camera-frame 3D points (points with no unknown shift, depth + intrinsics)."""
    card = fastforks.model_card(mid)
    outs = set(card.outputs)
    points = "points" in outs and card.output_info.get("kind") != "affine_invariant"
    return _depth(mid, video=False) and (points or {"depth", "intrinsics"} <= outs)


def _normals_options(model: str) -> dict[str, Any]:
    """The load options that switch on a model's normal head (MoGe's `normals`)."""
    return {"normals": True} if "normals" in fastforks.model_card(model_id(model)).options else {}


class Refocus(_Pipeline):
    """A photo refocused: blurred by depth around a focus plane, as a wide-aperture lens would."""

    DESCRIPTION = (
        "Changes the depth of field of each image: a depth model gives the nearness of every pixel and the image is"
        " blurred in linear light by how far it is from the focus plane (a disc, as a lens; near layers blur over far"
        " ones). With a subject mask the subject stays sharp and the focus is on it. No new detail: an already blurred"
        " background stays blurred."
    )
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "nearness")
    OUTPUT_TOOLTIPS = ("The refocused images.", "Nearness 0 (far) to 1 (near), the map the blur follows.")
    TASK = "depth"
    DEFAULT = "depth-anything-v2-s"  # the library's default (Apache-2.0)
    NAME = "Refocus"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Image depth models (relative depth is enough)."""
        return _depth(mid, video=False)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The photos (each refocused on its own)."}),
                **cls._common(),
                "focus": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Where to focus: 'x,y' a pixel, or a number from 0 (farthest) to 1 (nearest)."
                        " Empty: the subject (with a subject mask), else the image centre.",
                    },
                ),
                "aperture": (
                    "FLOAT",
                    {
                        "default": 0.02,
                        "min": 0.0,
                        "max": 0.2,
                        "step": 0.005,
                        "tooltip": "Blur radius for the full nearness range, as a share of the image diagonal (0.02:"
                        " 30 px at 1500 px); 0 = no blur.",
                    },
                ),
                "highlights": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.1,
                        "tooltip": "Boost of bright spots before the blur, for round bokeh discs (0 = none, 1-3 for"
                        " night lights).",
                    },
                ),
            },
            "optional": {
                "subject": ("MASK", {"tooltip": "Subject that stays sharp (1 = subject, e.g. a matting mask)."}),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        focus: str,
        aperture: float,
        highlights: float,
        subject: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refocus every image."""
        net = self._load(model, backend, dtype)
        text = focus.strip()
        at: tuple[float, float] | float | None = None
        if "," in text:
            x, y = convert.points(text, "focus")[0]
            at = (x, y)
        elif text:
            try:
                at = float(text)
            except ValueError as e:
                msg = f"focus: write a pixel 'x,y' or a nearness from 0 to 1, got {focus!r}"
                raise ValueError(msg) from e

        out = _out_device()
        images, nearness = convert.Batch(image.shape[0], out), convert.Batch(image.shape[0], out)

        def one(i: int) -> None:
            alpha = None if subject is None else convert.from_mask(subject, i, net.device)
            r = refocus(
                convert.frame(image, i, net.device),
                focus=at,
                aperture=aperture,
                highlights=highlights,
                subject=alpha,
                depth=net,
            )
            images.add(r.image)
            nearness.add(r.nearness)

        each(image.shape[0], one)
        return images.result(), nearness.result()


class Relight(_Pipeline):
    """A photo lit from a new direction: Lambert shading of its surface normals (no cast shadows)."""

    DESCRIPTION = (
        "Lights each image from a new direction: the model's surface normals (or normals from its 3D points) are"
        " shaded with Lambert's law and the shading multiplies the image in linear light. No cast shadows and no"
        " removal of the old light: strong shadows of the photo stay."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "shading", "normals")
    OUTPUT_TOOLTIPS = (
        "The relit images.",
        "The new light's shading, ambient (facing away) to 1 (facing the light), before strength and colour.",
        "The normals used, as a normal map (red = right, green = up, blue = towards the camera).",
    )
    TASK = "depth"
    DEFAULT = "moge-2-vitb-normal"  # the library's default (non-commercial normal head)
    COMMERCIAL_DEFAULT = "lotus-normal-d-v1-1"
    NAME = "Relight"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Image models with normals, 3D points, or depth with intrinsics."""
        card = fastforks.model_card(mid)
        outs = set(card.outputs)
        geometry = "normals" in outs or "points" in outs or {"depth", "intrinsics"} <= outs
        return geometry and card.family not in _VIDEO_DEPTH and takes(mid)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        axis = "Direction from the scene towards the light, camera axes (x right, y down, z into the scene): "
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The photos (each relit on its own)."}),
                **cls._common(),
                "light_x": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05, "tooltip": f"{axis}-1 = to the left."},
                ),
                "light_y": (
                    "FLOAT",
                    {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.05, "tooltip": f"{axis}-1 = upwards."},
                ),
                "light_z": (
                    "FLOAT",
                    {
                        "default": -1.0,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": f"{axis}-1 = towards the camera (lit from the front), 1 = from behind.",
                    },
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 0.8,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Share of the new shading (0 = the image as it is, 1 = only the new light).",
                    },
                ),
                "ambient": (
                    "FLOAT",
                    {
                        "default": 0.3,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Light that reaches every pixel (0 = surfaces facing away are black).",
                    },
                ),
                "soft": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Wraps the light around the surfaces (0 = hard Lambert, 1 = half lit at 90 deg).",
                    },
                ),
                "color": (
                    "STRING",
                    {"default": "1, 1, 1", "tooltip": "Light colour 'r, g, b' in linear light (1, 1, 1 = white)."},
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        light_x: float,
        light_y: float,
        light_z: float,
        strength: float,
        ambient: float,
        soft: float,
        color: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Relight every image."""
        form = f"color: write 'r, g, b' (e.g. '1, 0.9, 0.8'), got {color!r}"
        try:
            rgb = [float(v) for v in color.strip().strip("()[]").split(",")]
        except ValueError as e:
            raise ValueError(form) from e
        if len(rgb) != 3:  # noqa: PLR2004 - r, g, b
            raise ValueError(form)
        if msg := _backend_error(backend, self.NAME):
            raise ValueError(msg)
        net: Any = load(model, backend, dtype, _normals_options(model))  # a DepthModel

        out = _out_device()
        images, shading, normals = (convert.Batch(image.shape[0], out) for _ in range(3))

        def one(i: int) -> None:
            r = relight(
                convert.frame(image, i, net.device),
                (light_x, light_y, light_z),
                strength=strength,
                ambient=ambient,
                soft=soft,
                color=rgb,
                normals=net,
            )
            images.add(r.image)
            shading.add(r.shading)
            normals.add(convert.normals_image(r.normals))

        each(image.shape[0], one)
        return images.result(), shading.result(), normals.result()


class Parallax(_Pipeline):
    """A 3D camera move from one photo (2.5D parallax): its 3D points rendered along a camera path."""

    DESCRIPTION = (
        "Turns one photo into a short looping clip of a camera move: the depth model's 3D points are rendered from"
        " each camera of the path (orbit, dolly, or dolly zoom). Pixels no input pixel reaches (behind edges, at the"
        " border) are filled by stretching the farther neighbouring surface, or by LaMa per frame. Small moves look"
        " best (amount 0.03 to 0.1)."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("frames", "holes", "cameras")
    OUTPUT_TOOLTIPS = (
        "The clip (frames of the input size; the first frame is the photo).",
        "1 where no input pixel reached the frame (filled).",
        "JSON: per frame the world-to-camera pose and the intrinsics.",
    )
    TASK = "depth"
    DEFAULT = "moge-2-vitb-normal"  # the library's default (non-commercial metric points)
    COMMERCIAL_DEFAULT = "da3metric-large"
    NAME = "Parallax"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Image depth models with 3D points (relative depth such as Depth Anything V2 has none)."""
        return _geometry(mid)

    @classmethod
    def dropdowns(cls) -> dict[str, type[_Node]]:
        """The depth `model` and the `inpaint` model."""
        return {"model": cls, "inpaint": _helper(Inpaint, commercial_only=cls.COMMERCIAL_ONLY)}

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        common = cls._common()
        fills, opts = model_input(cls.dropdowns()["inpaint"])
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "One photo (pick it from a batch with Image From Batch)."}),
                "model": common["model"],
                "inpaint": (fills, {**opts, "tooltip": "Fills the holes when fill is inpaint (LaMa)."}),
                "backend": common["backend"],
                "dtype": common["dtype"],
                "path": (
                    _PATHS,
                    {
                        "default": "orbit",
                        "tooltip": "orbit: the camera circles in the image plane, looking at the median depth. dolly:"
                        " forward and back. dolly_zoom: back and forth while the zoom keeps the median depth's size"
                        " (the background grows and shrinks).",
                    },
                ),
                "frames": (
                    "INT",
                    {
                        "default": 60,
                        "min": 2,
                        "max": 60,
                        "tooltip": "Frames of the clip (a loop: 60 = 2 s at 30 fps). Each frame takes about 33 MB of"
                        " RAM at 1080p (ComfyUI keeps images and masks as float32): 60 frames = 2 GB.",
                    },
                ),
                "amount": (
                    "FLOAT",
                    {
                        "default": 0.05,
                        "min": 0.001,
                        "max": 1.0,
                        "step": 0.005,
                        "tooltip": "Camera travel as a share of the median depth (0.03 to 0.1; dolly_zoom up to 0.5):"
                        " larger moves open larger holes.",
                    },
                ),
                "fill": (
                    _FILLS,
                    {
                        "default": "stretch",
                        "tooltip": "stretch: the farther neighbouring surface is stretched over the holes (fast,"
                        " steady). inpaint: the inpaint model fills each frame (more detail, may flicker).",
                    },
                ),
            }
        }

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, model: str | None = None, inpaint: str | None = None, backend: str | None = None
    ) -> bool | str:
        """The depth model and backend as every pipeline node, then the inpaint model."""
        if (msg := super().VALIDATE_INPUTS(model, backend)) is not True:
            return msg
        return check_model(inpaint, cls.dropdowns()["inpaint"])

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        image: torch.Tensor,
        model: str,
        inpaint: str,
        backend: str,
        dtype: str,
        path: str,
        frames: int,
        amount: float,
        fill: str,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Render the clip."""
        if image.shape[0] != 1:
            msg = f"image: {image.shape[0]} images; the node takes one photo (pick it with Image From Batch)"
            raise ValueError(msg)
        net = self._load(model, backend, dtype)
        lama: Any = load(inpaint, backend, dtype) if fill == "inpaint" else inpaint  # a RestorationModel
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            clip = parallax(
                convert.frame(image, 0, net.device),
                path,  # ty: ignore[invalid-argument-type]
                frames=frames,
                amount=amount,
                fill=fill,  # ty: ignore[invalid-argument-type]
                depth=net,
                inpaint=lama,
                progress=progress_bar(),
            )
        h, w = clip.frames.shape[-2:]
        cameras = {"size": [w, h], "poses": clip.poses.tolist(), "intrinsics": clip.intrinsics.tolist()}
        holes = clip.holes.float().to(_out_device())
        return _image_out(clip.frames), holes, convert.to_json(cameras)


class RemovalFlow(_Node):
    """The `flow` dropdown of Remove video objects: optical flow between two frames."""

    TASK = "flow"
    DEFAULT = "sea-raft-s"  # the library's default (BSD-3)
    TAKES = frozenset({"image1", "image2"})


class RemovalSegmenter(_Node):
    """The `segmenter` dropdown of Remove video objects: the SAM 2 video models (they track a prompt through a clip)."""

    TASK = "promptable_segmentation"
    DEFAULT = "sam2.1-hiera-tiny"  # the library's default (Apache-2.0)

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The SAM 2 video models (they take the samurai option)."""
        return "samurai" in fastforks.model_card(mid).options


class RemovalDetector(TrackDetector):
    """The `detector` dropdown of Remove video objects: the text names anything, so the default is open-vocabulary."""

    DEFAULT = "grounding-dino-tiny"  # the library's default (Apache-2.0)


def _removal_backend_tip() -> str:
    return (
        "auto: what measured fastest on this machine (our CUDA kernels where faster, else PyTorch). portable: plain"
        " PyTorch on any device. kernels: our kernels only; a model without them fails with a message. Remove video"
        " objects has no MLX path (the flow propagation runs in PyTorch)."
    )


class RemoveObjects(_Tracking):
    """Objects removed from a video: background other frames show is copied along the flow, LaMa fills the rest."""

    DESCRIPTION = (
        "Removes objects from the frames of one video. The objects come from a text prompt (detected in every"
        " frame, tracked by SAM 2), a box or points on the first frame (SAM 2), one first-frame mask (SAM 2), or a"
        " mask per frame. The masks are grown by dilate; background that another frame shows is copied along the"
        " optical flow (checked forward and backward), what no frame shows is filled by LaMa on a few keyframes and"
        " carried along. Pixels outside the masks stay as they are. Shadows and reflections of the objects stay"
        " unless the masks cover them."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "MASK")
    RETURN_NAMES = ("frames", "mask", "inpainted")
    OUTPUT_TOOLTIPS = (
        "The frames without the objects (same count and size).",
        "1 on the removed region of each frame (the grown masks).",
        "1 where no frame showed the background and LaMa filled it.",
    )
    NAME = "Remove video objects"
    DROPDOWNS = {  # noqa: RUF012
        "flow": RemovalFlow,
        "inpaint": Inpaint,
        "segmenter": RemovalSegmenter,
        "detector": RemovalDetector,
    }

    @classmethod
    def _models(cls, tips: dict[str, str]) -> dict[str, Any]:
        out = super()._models(tips)
        out["backend"] = (BACKENDS, {"default": "auto", "tooltip": _removal_backend_tip()})
        return out

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802, PLR0913, PLR0917 - ComfyUI's names  # ty: ignore[invalid-method-override]
        cls,
        flow: str | None = None,
        inpaint: str | None = None,
        segmenter: str | None = None,
        detector: str | None = None,
        backend: str | None = None,
        text: str | None = None,
    ) -> bool | str:
        """The model dropdowns and the backend (no MLX). Only a text prompt uses the detector."""
        models = {"flow": flow, "inpaint": inpaint, "segmenter": segmenter, "detector": detector}
        return cls._check(backend, models, unused="" if text and text.strip() else "detector")

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        models = cls._models(
            {
                "flow": "Optical flow between frames: carries the background along (SEA-RAFT, NeuFlow v2, ...).",
                "inpaint": "Fills what no frame shows, on a few keyframes (LaMa).",
                "segmenter": "Tracks a text, box, point or first-frame mask prompt through the clip (SAM 2).",
                "detector": "Finds the text prompt's objects in every frame (Grounding DINO, OWLv2, ...).",
            }
        )
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": "The frames of one video in time order (two or more, one size)."}),
                "text": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "What to remove, e.g. 'person, backpack' (found in every frame). Give exactly"
                        " one of text, box, points or the mask input.",
                    },
                ),
                "box": (
                    "STRING",
                    {"default": "", "tooltip": "One object's box on the first frame: 'x0,y0,x1,y1' in pixels."},
                ),
                "points": (
                    "STRING",
                    {"default": "", "tooltip": "Points on one object in the first frame: 'x,y; x,y' in pixels."},
                ),
                **models,
                "dilate": (
                    "INT",
                    {
                        "default": 8,
                        "min": 0,
                        "max": 128,
                        "tooltip": "Pixels the masks grow by (input pixels): covers soft edges and motion blur.",
                    },
                ),
                "max_size": (
                    "INT",
                    {
                        "default": 960,
                        "min": 0,
                        "max": 16384,
                        "tooltip": "Longest side the frames are scaled down to for the optical flow, in pixels (0: full"
                        " size); colours are copied and LaMa fills at the input size.",
                    },
                ),
            },
            "optional": {
                "mask": (
                    "MASK",
                    {
                        "tooltip": "The objects instead of a prompt: one mask per frame, or one mask of the first"
                        " frame (SAM 2 tracks it).",
                    },
                ),
            },
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        frames: torch.Tensor,
        text: str,
        box: str,
        points: str,
        flow: str,
        inpaint: str,
        segmenter: str,
        detector: str,
        backend: str,
        dtype: str,
        dilate: int,
        max_size: int,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Remove the objects from the clip."""
        t = frames.shape[0]
        if t < 2:  # noqa: PLR2004
            msg = "frames: a video needs at least two frames; load the clip as a batch (e.g. a Load Video node)"
            raise ValueError(msg)
        prompt: dict[str, Any] = {}
        if text.strip():
            prompt["text"] = text.strip()
        if (b := convert.box(box)) is not None:
            prompt["boxes"] = [b]
        if p := convert.points(points):
            prompt["points"] = p
        if mask is not None:
            m = mask[None] if mask.ndim == 2 else mask  # noqa: PLR2004 - one unbatched mask
            if m.shape[0] not in (1, t):
                msg = f"mask: {m.shape[0]} masks for {t} frames; give one mask per frame or one of the first frame"
                raise ValueError(msg)
            prompt["masks"] = (m[0] if m.shape[0] == 1 else m) > 0.5  # noqa: PLR2004 - a soft mask's inside
        if len(prompt) != 1:
            given = ", ".join(prompt) or "none"
            msg = f"give exactly one of text, box, points or the mask input (given: {given})"
            raise ValueError(msg)
        models: dict[str, Any] = {
            "flow": self._load(flow, backend, dtype),
            "inpaint": self._load(inpaint, backend, dtype),
        }
        if "masks" not in prompt or prompt["masks"].ndim == 2:  # noqa: PLR2004 - a first-frame mask: SAM 2 tracks it
            models["segmenter"] = self._load(segmenter, backend, dtype)
        if "text" in prompt:
            models["detector"] = self._load(detector, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            r = remove_objects(
                frames[..., :3].permute(0, 3, 1, 2),  # torch frames are CHW (a view, no copy)
                prompt.pop("masks", None),
                **prompt,
                dilate=dilate,
                max_size=_size(max_size),
                progress=progress_bar(),
                **models,
            )
        out = _out_device()
        # The library can return CPU arrays when another caller selected NumPy outputs.
        return (
            _image_out(torch.as_tensor(r.frames)),
            torch.as_tensor(r.mask).to(device=out, dtype=torch.float32),
            torch.as_tensor(r.inpainted).to(device=out, dtype=torch.float32),
        )


NODES = (
    ("Refocus", Refocus, "Refocus photo ({pack})"),
    ("Relight", Relight, "Relight photo ({pack})"),
    ("Parallax", Parallax, "Parallax clip from a photo ({pack})"),
    ("RemoveObjects", RemoveObjects, "Remove video objects ({pack})"),
)
