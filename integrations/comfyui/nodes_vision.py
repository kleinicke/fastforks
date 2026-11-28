"""Nodes of the image-understanding tasks without a ComfyUI type of their own: camera calibration, OCR and features."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import fastforks

from . import convert
from .nodes import BATCH, _mm, _Node, _out_device, at, common, each, each_result, load, model_id

if TYPE_CHECKING:
    import torch


class Calibrate(_Node):
    """Camera intrinsics (and gravity) of an image: focal length, field of view, roll and pitch."""

    DESCRIPTION = (
        "Camera calibration as JSON per image: intrinsics (3x3, pixels), vertical field of view, and where the model"
        " gives them roll, pitch and gravity (radians; AnyCalib estimates the intrinsics only)."
    )
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("calibration",)
    TASK = "calibration"
    DEFAULT = "geocalib-pinhole"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {"required": {"image": ("IMAGE",), **common(cls)}, "optional": BATCH}

    def run(self, *, image: torch.Tensor, model: str, backend: str, dtype: str, batch_size: int = 1) -> tuple[str]:
        """Calibrate every image."""
        m = load(model, backend, dtype)

        def one(r: Any, k: int | None) -> dict[str, Any]:  # noqa: ANN401 - a calibration result
            out: dict[str, Any] = {"intrinsics": at(r.intrinsics, k).tolist()}
            for name in ("vfov", "roll", "pitch", "gravity"):
                if (v := at(getattr(r, name), k)) is not None:
                    out[name] = v.tolist()
            return out

        return (convert.to_json(each_result(image, m, batch_size, one)),)


class OCR(_Node):
    """Text in an image: the lines, their boxes and an overlay."""

    DESCRIPTION = (
        "Recognised text lines in reading order (one per line of the STRING), their quads as JSON ([x, y] corners in"
        " pixels, with the score) and the image with the quads drawn. Recognisers without a detector (PARSeq) read"
        " the whole image as one line."
    )
    RETURN_TYPES = ("STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("text", "lines", "preview")
    TASK = "ocr"
    DEFAULT = "ppocrv5-mobile"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {"image": ("IMAGE",), **common(cls), "line_width": ("INT", {"default": 2, "min": 1, "max": 32})}
        }

    def run(
        self, *, image: torch.Tensor, model: str, backend: str, dtype: str, line_width: int
    ) -> tuple[str, str, Any]:
        """Read every image; the text of image `i` is separated from the next one's by a blank line."""
        m = load(model, backend, dtype)

        def one(i: int) -> Any:  # noqa: ANN401 - (result, overlay)
            r = m(convert.frame(image, i, m.device))
            shown = convert.draw_quads(image[i, ..., :3].permute(2, 0, 1), r.boxes, width=line_width)
            return r, shown

        out = each(image.shape[0], one)
        text = "\n\n".join("\n".join(r.texts) for r, _ in out)
        boxes = [
            [
                {"text": t, "score": s, "quad": q}
                for t, s, q in zip(r.texts, r.scores.tolist(), r.boxes.tolist(), strict=True)
            ]
            for r, _ in out
        ]
        return text, convert.to_json(boxes), convert.to_image([o[1] for o in out], _out_device())


class Features(_Node):
    """Backbone features (DINO, CLIP, SigLIP, RADIO, ...) shown as a PCA colour map of the patch grid."""

    DESCRIPTION = (
        "The first three principal components of the patch features as RGB (similar parts get similar colours), at the"
        " input image's size. The usual way to look at what a DINO / CLIP / RADIO backbone sees."
    )
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("feature_map",)
    TASK = "features"
    DEFAULT = "dinov2-vits14"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = (
            "Shorter side the image is scaled to before the network (0: keep the size); each side is rounded to the"
            " model's patch size (e.g. 14 for DINOv2, 16 for DINOv3)."
        )
        opts = {"default": 518, "min": 0, "max": 4096, "step": 2, "tooltip": tip}
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "size": ("INT", opts),
            }
        }

    def run(self, *, image: torch.Tensor, model: str, backend: str, dtype: str, size: int) -> tuple[torch.Tensor]:
        """PCA map of every image."""
        m = load(model, backend, dtype)
        h, w = image.shape[1], image.shape[2]
        maps = each(
            image.shape[0],
            lambda i: convert.pca_image(m(convert.frame(image, i, m.device), size=size or None).feature_map(), (h, w)),
        )
        return (convert.to_image(maps, _out_device()),)


class VideoFeatures(_Node):
    """Clip features of a video encoder (V-JEPA 2): the clip embedding as JSON and a PCA colour video of its tokens."""

    DESCRIPTION = (
        "Encodes the IMAGE batch as one clip (a multiple of 2 frames, one size). embedding: the clip's embedding"
        " (pooler_output, the mean of its tokens) as a JSON list. feature_map: the first three principal components"
        " of the clip's tokens as RGB, one frame per 2 input frames, at the input size."
    )
    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("embedding", "feature_map")
    TASK = "features"
    DEFAULT = "vjepa2-vitl-fpc64-256"

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The video encoders of the features task."""
        from fastforks._core.model import runner_class  # noqa: PLC0415 - the runner's class, no weights

        return bool(runner_class(fastforks.model_card(mid), "portable").video)

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        tip = (
            "Shorter side the frames are scaled to before the network (0: keep the size); each side is rounded to the"
            " model's patch size (16). The model was trained at 256."
        )
        opts = {"default": 256, "min": 0, "max": 2048, "step": 2, "tooltip": tip}
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": "The frames of one clip in time order (one size, a multiple of 2)."}),
                **common(cls),
                "size": ("INT", opts),
            }
        }

    def run(self, *, frames: torch.Tensor, model: str, backend: str, dtype: str, size: int) -> tuple[str, torch.Tensor]:
        """Encode the clip."""
        m = load(model, backend, dtype)
        h, w = frames.shape[1], frames.shape[2]

        def clip(_: int) -> tuple[str, torch.Tensor]:
            r = m.video(convert.frames(frames, 0, frames.shape[0], m.device), size=size or None)
            return convert.to_json(r.pooler_output), convert.pca_images(r.feature_map(), (h, w))

        ((emb, maps),) = each(1, clip)
        return emb, convert.to_image(list(maps), _out_device())


NODES = (
    ("Calibrate", Calibrate, "Camera calibration ({pack})"),
    ("OCR", OCR, "OCR text ({pack})"),
    ("Features", Features, "Feature map (PCA, {pack})"),
    ("VideoFeatures", VideoFeatures, "Video features ({pack})"),
)
_ = (fastforks, _mm, model_id)
