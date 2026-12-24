"""Nodes of the image-understanding tasks without a ComfyUI type of their own: camera calibration, OCR and features."""

from __future__ import annotations

from typing import Any

import torch

import fastforks

from . import convert
from . import faces as _faces
from .nodes import BATCH, _mm, _Node, _out_device, at, common, each, each_result, load, model_id, node_errors


class VisionLanguage(_Node):
    """Run a Florence task prompt on each input image."""

    DESCRIPTION = (
        "Caption, read, locate or segment objects. Use a task such as <CAPTION>, <OCR>, <OD> or "
        "<OPEN_VOCABULARY_DETECTION>red car. Parsed coordinates are in input pixels."
    )
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("text", "answers_json")
    TASK = "vision_language"
    DEFAULT = "florence-2-base"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE",),
                **common(cls),
                "prompt": ("STRING", {"default": "<CAPTION>", "multiline": True}),
                "num_beams": ("INT", {"default": 3, "min": 1, "max": 8}),
                "max_new_tokens": ("INT", {"default": 1024, "min": 1, "max": 1024}),
            }
        }

    def run(  # noqa: PLR0913 - ComfyUI widgets
        self,
        *,
        image: torch.Tensor,
        model: str,
        backend: str,
        dtype: str,
        prompt: str,
        num_beams: int,
        max_new_tokens: int,
    ) -> tuple[str, str]:
        """Return clean text for caption and OCR prompts and JSON for structured answers."""
        m = load(model, backend, dtype)

        def one(i: int) -> tuple[str, dict[str, object]]:
            frame = convert.frame(image, i, image.device)
            result = m(frame, prompt=prompt.strip(), num_beams=num_beams, max_new_tokens=max_new_tokens)
            answer = next(iter(result.parsed.values()))
            return answer if isinstance(answer, str) else result.text, result.parsed

        results = each(image.shape[0], one)
        return "\n\n".join(text for text, _ in results), convert.to_json([answer for _, answer in results])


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
        maps = convert.Batch(image.shape[0], _out_device())

        def one(i: int) -> None:
            r = m(convert.frame(image, i, m.device), size=size or None)
            maps.add(convert.pca_image(r.feature_map(), (h, w)))

        each(image.shape[0], one)
        return (maps.result(),)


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

        return bool(runner_class(fastforks.model_card(mid), "portable").video)  # ty: ignore[unresolved-attribute]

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
            r = m.video(convert.frames(frames, 0, frames.shape[0], m.device), size=size or None)  # ty: ignore[unresolved-attribute]
            return convert.to_json(r.pooler_output), convert.pca_images(r.feature_map(), (h, w))

        ((emb, maps),) = each(1, clip)
        return emb, convert.to_image(list(maps), _out_device())


class TextQuery(_Node):
    """Images by a text query: rank the batch by how well each image fits a text (search) or label it (zero shot)."""

    DESCRIPTION = (
        "Encodes the text with the text tower of a CLIP / SigLIP 2 model and compares it with the images. search: the"
        " k images that fit the first text line best (best first); JSON with their indices and cosine similarities per"
        " line. zero_shot: one label per line; JSON with a probability per label for each image (CLIP: sums to 1;"
        " SigLIP 2: independent per label). image: the best-fitting images (search) or the input (zero_shot)."
    )
    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("result", "image")
    OUTPUT_TOOLTIPS = (
        "JSON: search {query: [{text, index, scores}]}; zero_shot {labels, probabilities [[per label] per image]}.",
        "search: the k best images of the first line, best first; zero_shot: the input images.",
    )
    TASK = "retrieval"
    DEFAULT = "siglip2-b16-256-text"
    MODES = ("search", "zero_shot")

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The retrieval models with a text tower (the `-text` ids)."""
        from fastforks._core.model import runner_class  # noqa: PLC0415 - the runner's class, no weights

        return bool(runner_class(fastforks.model_card(mid), "portable").text)  # ty: ignore[unresolved-attribute]

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The images to search or label."}),
                "text": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "a photo of a cat",
                        "tooltip": "search: one query per line (the first one orders the image output). zero_shot: one"
                        " label per line.",
                    },
                ),
                **common(cls),
                "mode": (
                    list(cls.MODES),
                    {"default": "search", "tooltip": "search: rank the images; zero_shot: label."},
                ),
                "k": (
                    "INT",
                    {
                        "default": 5,
                        "min": 1,
                        "max": 1000,
                        "tooltip": "search: images per query (cut to the batch size).",
                    },
                ),
                "template": (
                    "STRING",
                    {
                        "default": "a photo of a {}.",
                        "tooltip": "zero_shot: the prompt of each label, with {} for it.",
                    },
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self, *, image: torch.Tensor, text: str, model: str, backend: str, dtype: str, mode: str, k: int, template: str
    ) -> tuple[str, torch.Tensor]:
        """Rank or label the images."""
        lines = [t.strip() for t in text.splitlines() if t.strip()]
        if not lines:
            msg = "text is empty: write one query (search) or one label (zero_shot) per line"
            raise ValueError(msg)
        m = load(model, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            desc = torch.stack(
                [m.encode_image(convert.frame(image, i, m.device)).reshape(-1) for i in range(image.shape[0])]  # ty: ignore[unresolved-attribute]
            )
            if mode == "zero_shot":
                probs = torch.stack(
                    [m.zero_shot(convert.frame(image, i, m.device), lines, template) for i in range(image.shape[0])]  # ty: ignore[unresolved-attribute]
                )
                return convert.to_json({"labels": lines, "probabilities": probs}), image
            scores, index = m.search(lines, desc, k=min(k, desc.shape[0]))  # ty: ignore[unresolved-attribute]
        out = [{"text": t, "index": index[q], "scores": scores[q]} for q, t in enumerate(lines)]
        return convert.to_json({"query": out}), image[index[0].tolist()]


class VerifyFaces(_Node):
    """Same person or not: the face of each image of A against the face of the matching image of B."""

    DESCRIPTION = (
        "Finds the best-scoring face in each image (RetinaFace), aligns it to the ArcFace 112 x 112 template, describes"
        " it with a face recognition model and returns the cosine similarity of each A / B pair. A batch of B with one"
        " image is paired with every image of A. same_person is similarity >= threshold: the models have no universal"
        " threshold, calibrate it on pairs of your own data. crops: the aligned faces (A, then B)."
    )
    RETURN_TYPES = ("STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("similarity", "same_person", "crops")
    OUTPUT_TOOLTIPS = (
        "JSON list: cosine similarity of each pair (1 = identical description).",
        "JSON list: similarity >= threshold for each pair.",
        "The aligned 112 x 112 crops that were compared: the faces of A, then the faces of B.",
    )
    TASK = "retrieval"
    DEFAULT = "lvface-b"
    # the ArcFace (insightface `norm_crop`) template of a 112 x 112 crop: eyes, nose, mouth corners (x, y)
    TEMPLATE = (
        (38.2946, 51.6963),
        (73.5318, 51.5014),
        (56.0252, 71.7366),
        (41.5493, 92.3655),
        (70.7299, 92.2041),
    )

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The face recognition models."""
        return fastforks.model_card(mid).family == "lvface"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        return {
            "required": {
                "image_a": ("IMAGE", {"tooltip": "Photos with a face each (the best-scoring face of each is used)."}),
                "image_b": (
                    "IMAGE",
                    {"tooltip": "The photos to compare with, same count as A, or one image for all of A."},
                ),
                **common(cls),
                "threshold": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": -1.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "same_person: similarity at or above this.",
                    },
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self, *, image_a: torch.Tensor, image_b: torch.Tensor, model: str, backend: str, dtype: str, threshold: float
    ) -> tuple[str, str, torch.Tensor]:
        """Compare the faces pair by pair."""
        n = image_a.shape[0]
        if image_b.shape[0] not in {1, n}:
            msg = f"image_b has {image_b.shape[0]} images: it must have {n} (as image_a) or 1"
            raise ValueError(msg)
        m = load(model, backend, dtype)
        detector = load(_faces.DETECTOR, backend, "auto")
        template = torch.tensor(self.TEMPLATE)
        size = int(m.card.params["size"])

        def face(batch: torch.Tensor, i: int, name: str) -> torch.Tensor:
            x = convert.frame(batch, i, m.device)
            found = _faces.landmarks(detector, x.to(detector.device))
            if not found:
                msg = f"no face found in {name} image {i}"
                raise ValueError(msg)
            t = _faces.similarity(found[0].cpu(), template)  # best score first
            return _faces.warp(x.float(), t, (size, size), None).clamp(0, 1)

        with node_errors():
            ca = [face(image_a, i, "A") for i in range(n)]
            cb = [face(image_b, i if image_b.shape[0] > 1 else 0, "B") for i in range(n)]
            ea = torch.stack([m(c).descriptor.float().reshape(-1) for c in ca])
            eb = torch.stack([m(c).descriptor.float().reshape(-1) for c in cb])
        sim = torch.nn.functional.cosine_similarity(ea, eb, dim=-1).tolist()
        crops = convert.to_image(ca + cb, _out_device())
        return convert.to_json(sim), convert.to_json([s >= threshold for s in sim]), crops


NODES = (
    ("VisionLanguage", VisionLanguage, "Vision language ({pack})"),
    ("Calibrate", Calibrate, "Camera calibration ({pack})"),
    ("OCR", OCR, "OCR text ({pack})"),
    ("Features", Features, "Feature map (PCA, {pack})"),
    ("VideoFeatures", VideoFeatures, "Video features ({pack})"),
    ("TextQuery", TextQuery, "Text query ({pack})"),
    ("VerifyFaces", VerifyFaces, "Verify faces ({pack})"),
)
_ = (fastforks, _mm, model_id)
