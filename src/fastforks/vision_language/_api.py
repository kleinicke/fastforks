"""Prompt-driven image model API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.bench import input_device, synthetic_image
from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, is_batch, to_rgb_batch
from fastforks._core.lazy import lazy
from fastforks._core.linux_graph_defaults import VisionDecode
from fastforks._core.outputs import NumpyOutputs

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from fastforks._core.bench import BenchInputs, BenchSize
    from fastforks._core.model import Backend
    from fastforks.vision_language._runner import Runner

else:
    torch = lazy("torch")

TASK = "vision_language"


@dataclass(frozen=True, eq=False)
class EncodedImage:
    """One reusable image embedding, bound to the model that created it."""

    size: tuple[int, int]
    features: torch.Tensor = field(repr=False)
    owner: object = field(repr=False)


@dataclass(frozen=True)
class VisionLanguageResult(NumpyOutputs):
    """Generated tokens, text including special tokens and task-keyed native results.

    Parsed boxes, polygons and quadrilaterals use the original image's pixel coordinates.
    """

    token_ids: torch.Tensor
    text: str
    parsed: dict[str, object]
    model: str
    backend: Backend
    options: Mapping[str, Any] = field(default_factory=dict)


def _pixels(image: ImageLike) -> torch.Tensor:
    # Transformers resizes uint8 on the input device. Moving to CUDA before
    # antialiased interpolation changes rounded pixels and generated tokens.
    device = image.device if isinstance(image, torch.Tensor) else torch.device("cpu")
    return to_rgb_batch(image, device, keep_uint8=True)


class VisionLanguageModel(core.Model):
    """Image understanding with a task prompt. The portable module exports the vision encoder."""

    _list_images = 1
    _runner: Runner

    def encode_image(self, image: ImageLike) -> EncodedImage:
        """Encode a single image once to reuse across prompts on this model."""
        x = _pixels(image)
        if x.shape[0] != 1 or is_batch(image):
            msg = "encode_image expects a single image"
            raise InputError(msg)
        self._check_size(x)
        with self._session(graph_input=image):
            return self._encode(x)

    def _encode(self, x: torch.Tensor) -> EncodedImage:
        return EncodedImage((x.shape[-1], x.shape[-2]), self._runner.encode(x), self._runner.identity)

    def __call__(
        self,
        image: ImageLike | EncodedImage,
        *,
        prompt: str = "<CAPTION>",
        num_beams: int = 3,
        max_new_tokens: int = 1024,
    ) -> VisionLanguageResult | list[VisionLanguageResult]:
        """Run one prompt on an image, image batch or the result of encode_image.

        Use a task token alone (e.g. `<OD>`, `<OCR>`), with text
        (`<OPEN_VOCABULARY_DETECTION>car`) or with four normalized location
        tokens (`<REGION_TO_DESCRIPTION><loc_0><loc_0><loc_500><loc_500>`).
        Set num_beams=1 for greedy decoding.
        """
        for name, value in (
            ("num_beams", num_beams),
            ("max_new_tokens", max_new_tokens),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                msg = f"{name} must be a positive integer"
                raise InputError(msg)
        if not isinstance(prompt, str) or not prompt:
            msg = "prompt must be a non-empty task prompt"
            raise InputError(msg)

        def decode(item: EncodedImage) -> VisionLanguageResult:
            if item.owner is not self._runner.identity:
                msg = "Use the same model instance that encoded this image"
                raise InputError(msg)
            request = VisionDecode(prompt.partition(">")[0] + ">", num_beams, max_new_tokens)
            with self._session(graph_input=request):
                ids, text, parsed = self._runner(item.features, item.size, prompt, num_beams, max_new_tokens)
            return VisionLanguageResult(ids, text, parsed, self.variant.ref, self.backend, self.options)

        if isinstance(image, EncodedImage):
            return decode(image)
        x = _pixels(image)
        self._check_size(x)
        results = []
        for i in range(x.shape[0]):
            with self._session(graph_input=image):
                item = self._encode(x[i : i + 1])
            results.append(decode(item))
        return results if is_batch(image) else results[0]


def bench_inputs(model: VisionLanguageModel, size: BenchSize) -> BenchInputs:
    """End-to-end default caption, including image encoding and beam search."""
    return (synthetic_image(size.height, size.width, input_device(model)),), {}


list_models, model_card, load = task_api(
    TASK, VisionLanguageModel, note="Use prompt= on the loaded model to choose a task."
)
