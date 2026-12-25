"""Florence-2 with reusable image embeddings and native Transformers generation."""

from __future__ import annotations

import contextlib
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import functional as F

from fastforks._core.checkpoint import mismatch_details
from fastforks._core.errors import CheckpointMismatchError, InputError
from fastforks._core.runner import Forward, host
from fastforks._optimize.conv_ops import fuse_linears
from fastforks.kernels import cudnn_hacc
from fastforks.shared.cuda_graphs import SmallShapeGraphs, graph_replay_allowed
from fastforks.vision_language._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from collections.abc import Generator

    from fastforks._core.runner import Context


_TRIGRAM = 3  # fixed: the device processor implements trigrams only


@contextlib.contextmanager
def _folder(ctx: Context) -> Generator[str, None, None]:
    """The pinned files linked under their upstream names, for `from_pretrained`."""
    with tempfile.TemporaryDirectory() as folder:
        for spec, path in zip(ctx.variant.weights, ctx.weights(), strict=True):
            target = Path(folder) / spec.name.removeprefix(ctx.variant.id + ".")
            try:
                target.symlink_to(path.resolve())
            except OSError:  # Windows without symlink privileges
                shutil.copyfile(path, target)
        yield folder


def processor(ctx: Context) -> Any:  # noqa: ANN401 - transformers' processor: tokenizer, image processor, post-processing
    """The checkpoint's processor, assembled locally without fetching or executing repository code."""
    from transformers import AutoProcessor  # noqa: PLC0415 - optional dependency

    with _folder(ctx) as folder:
        return AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)


def _load(ctx: Context) -> tuple[Any, Any]:
    """Assemble pinned files locally without fetching or executing repository code."""
    from transformers import AutoProcessor, Florence2ForConditionalGeneration  # noqa: PLC0415 - optional dependency

    with _folder(ctx) as folder:
        proc = AutoProcessor.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        loaded: Any = Florence2ForConditionalGeneration.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            output_loading_info=True,
            ignore_mismatched_sizes=True,  # reported in `mismatched_keys` and refused below, not a bare RuntimeError
            dtype=ctx.torch_dtype,
        )
        net, report = loaded
        what = f"{ctx.variant.ref} checkpoint"
        missing, unexpected = sorted(report.get("missing_keys") or ()), sorted(report.get("unexpected_keys") or ())
        shapes = [(k, str(list(c)), str(list(n))) for k, c, n in sorted(report.get("mismatched_keys") or ())]
        if missing or unexpected or shapes:
            raise CheckpointMismatchError(what, mismatch_details(missing, unexpected, shapes))
        if report.get("error_msgs"):
            raise CheckpointMismatchError(what, "; ".join(map(str, report["error_msgs"])))
        return proc, net.eval().to(ctx.device)


def prompt_ids(p: Any, prompt: str, max_length: int) -> tuple[str, torch.Tensor]:  # noqa: ANN401 - the processor
    """The task token and the tokenised prompt (image placeholders, bos, the task's question, eos) of `prompt`."""
    tag, sep, argument = prompt.partition(">")
    task = tag + sep
    argument = argument.strip()
    if task in p.task_prompts_without_inputs and not argument:
        question = p.task_prompts_without_inputs[task]
    elif task in p.task_prompts_with_input and argument:
        if task.startswith("<REGION_TO"):
            if not re.fullmatch(r"(<loc_(?:0|[1-9][0-9]{0,2})>){4}", argument):
                msg = "Expected four <loc_N> tokens with N between 0 and 999"
                raise InputError(msg)
            left, top, right, bottom = map(int, re.findall(r"[0-9]+", argument))
            if left > right or top > bottom:
                msg = "Region coordinates must be in left, top, right, bottom order"
                raise InputError(msg)
        question = p.task_prompts_with_input[task].format(input=argument)
    else:
        msg = f"Unknown task or invalid argument for Florence-2 prompt {task!r}"
        raise InputError(msg)
    text = p.image_token * p.num_image_tokens + p.tokenizer.bos_token + question + p.tokenizer.eos_token
    ids = p.tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if ids.shape[1] > max_length or p.image_token in question:
        msg = "Prompt too long or contains a reserved image token"
        raise InputError(msg)
    return task, ids


class _NoRepeatTrigram:
    """Ban each earlier completion of the current pair without copying beam histories to the host."""

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if input_ids.shape[1] < _TRIGRAM:
            return scores
        match = (input_ids[:, :-2] == input_ids[:, -2:-1]) & (input_ids[:, 1:-1] == input_ids[:, -1:])
        # Nonmatches write into a disposable column so no real token is masked by them.
        out = F.pad(scores, (0, 1), value=-float("inf"))
        out.scatter_(1, torch.where(match, input_ids[:, 2:], scores.shape[1]), -float("inf"))
        return out[:, :-1]


class Portable(Runner):
    """Encode the image separately and combine its projected features with the task prompt."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint and configure the vision encoder."""
        super().__init__(ctx)
        self.identity = object()
        self.processor, self.net = _load(ctx)
        self.max_length = self.net.config.text_config.max_position_embeddings
        self.graphs = None
        if ctx.device.type == "cuda" and sys.platform == "linux" and ctx.params.cuda_graphs:
            size = self.processor.image_processor.size
            self.graphs = SmallShapeGraphs(
                self._vision,
                pixels=size.height * size.width,
                one_shape=True,
            )

    def _vision(self, x: torch.Tensor) -> torch.Tensor:
        return self.vision(x)  # the attribute: compile() replaces it

    def release_graphs(self) -> None:
        """Drop the cached vision graph."""
        if self.graphs is not None:
            self.graphs.release()

    def vision(self, pixels: torch.Tensor) -> torch.Tensor:
        """Project the vision features into the language embedding space."""
        return self.net.get_image_features(pixels).pooler_output

    def module(self) -> torch.nn.Module:
        """Vision encoder on normalized network-resolution pixels, returning the projected image tokens."""
        return Forward(
            self.net,
            lambda net, x: net.get_image_features(x).pooler_output,
            output_names=("image_features",),
        )

    @host
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Preprocess one RGB image on its input device."""
        levels = image if image.dtype == torch.uint8 else image.mul(255).round_().to(torch.uint8)
        pixels = self.processor.image_processor(images=levels[0], return_tensors="pt").pixel_values
        x = pixels.to(self.ctx.device, self.ctx.torch_dtype)
        return self.vision(x) if self.graphs is None else self.graphs(x)

    def _prompt(self, prompt: str) -> tuple[str, torch.Tensor]:
        task, ids = prompt_ids(self.processor, prompt, self.max_length)
        return task, ids.to(self.ctx.device)

    def _processors(self, encoded: torch.Tensor, beams: int) -> dict[str, object]:  # noqa: ARG002 - kernels hook
        return {}

    @host
    def __call__(
        self,
        features: torch.Tensor,
        size: tuple[int, int],
        prompt: str,
        beams: int,
        limit: int,
    ) -> tuple[torch.Tensor, str, dict[str, object]]:
        """Generate and decode a single task response."""
        if limit > self.max_length:
            msg = f"max_new_tokens must be at most {self.max_length}"
            raise InputError(msg)
        from .decoder import BeamCache  # noqa: PLC0415 - imports transformers (optional)

        task, x = self._prompt(prompt)
        words = self.net.get_input_embeddings()(x[:, self.processor.num_image_tokens :])
        emb = torch.cat([features, words], dim=1)
        mask = torch.ones_like(x)
        encoder = self.net.model.language_model.encoder(inputs_embeds=emb, attention_mask=mask)
        cache = BeamCache(self.net.config.text_config)
        options = {"past_key_values": cache} | self._processors(encoder.last_hidden_state, beams)
        # without a config of its own, `generate` builds and validates the model's default config on every call
        config = type(self.net.generation_config)(
            num_beams=beams,
            max_new_tokens=limit,
            no_repeat_ngram_size=options.pop("no_repeat_ngram_size", None),
            early_stopping=None if beams > 1 else False,  # None: the model's, which warns for one beam
        )
        ids = self.net.generate(
            input_ids=x, encoder_outputs=encoder, attention_mask=mask, generation_config=config, **options
        )[0]
        text = self.processor.tokenizer.decode(ids.tolist(), skip_special_tokens=False)
        parsed = self.processor.post_process_generation(text, task=task, image_size=size)
        return ids, text, parsed


class Kernels(Portable):
    """Our convolutions, GEMMs, attention and LayerNorm; trigrams suppressed on the device."""

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint and configure the vision encoder."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        # exact sums: 94 and 57 of 100 captions and detections equal float32's instead of 91 and 51, in the same time
        cudnn_hacc.route_convs(self.net.modules(), exact=True)
        fuse_linears(self.net, every=True, exact=True)
        self.decoder_graph = None

    def _vision(self, x: torch.Tensor) -> torch.Tensor:
        return self.vision(x)  # the attribute: compile() replaces it

    def release_graphs(self) -> None:
        """Release both the vision and the recurrent decoder buffers."""
        super().release_graphs()
        if self.decoder_graph is not None:
            self.decoder_graph.release()

    def _processors(self, encoded: torch.Tensor, beams: int) -> dict[str, object]:
        options: dict[str, object] = {}
        if self.net.generation_config.no_repeat_ngram_size == _TRIGRAM:
            options.update(logits_processor=[_NoRepeatTrigram()], no_repeat_ngram_size=0)
        if sys.platform == "linux" and self.ctx.params.cuda_graphs and graph_replay_allowed():
            from .decoder import DecoderGraph  # noqa: PLC0415 - imports transformers (optional)

            if self.decoder_graph is None:
                self.decoder_graph = DecoderGraph(self.net)
            options.update(self.decoder_graph.prepare(encoded, beams))
        return options


RUNNERS = {"portable": Portable, "kernels": Kernels}
