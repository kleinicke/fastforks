"""Florence-2's prompts and answers: the 15 tasks, the tokenizer and the parsing of locations (as transformers')."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError

if TYPE_CHECKING:
    from pathlib import Path

    from fastforks._core.runner import Context

SIZE = 768  # fixed: the side of the resized image
IMAGE_TOKENS = 577  # fixed: tokens of an image
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed: ImageNet normalisation (the image processor's)
_BINS = 1000  # fixed: values of a location token
_QUESTIONS = {
    "<OCR>": "What is the text in the image?",
    "<OCR_WITH_REGION>": "What is the text in the image, with regions?",
    "<CAPTION>": "What does the image describe?",
    "<DETAILED_CAPTION>": "Describe in detail what is shown in the image.",
    "<MORE_DETAILED_CAPTION>": "Describe with a paragraph what is shown in the image.",
    "<OD>": "Locate the objects with category name in the image.",
    "<DENSE_REGION_CAPTION>": "Locate the objects in the image, with their descriptions.",
    "<REGION_PROPOSAL>": "Locate the region proposals in the image.",
}
_QUESTIONS_ABOUT = {
    "<CAPTION_TO_PHRASE_GROUNDING>": "Locate the phrases in the caption: {}",
    "<REFERRING_EXPRESSION_SEGMENTATION>": "Locate {} in the image with mask",
    "<REGION_TO_SEGMENTATION>": "What is the polygon mask of region {}",
    "<OPEN_VOCABULARY_DETECTION>": "Locate {} in the image.",
    "<REGION_TO_CATEGORY>": "What is the region {}?",
    "<REGION_TO_DESCRIPTION>": "What does the region {} describe?",
    "<REGION_TO_OCR>": "What text is in the region {}?",
}
_LOCATION = r"<loc_(\d+)>"
_SHAPE = r"(?:<loc_\d+>|<sep>|<poly>|</poly>){4,}"


def file_index(ctx: Context, name: str) -> int:
    """The place of the checkpoint's file `name` in the variant's list."""
    return next(i for i, w in enumerate(ctx.variant.weights) if w.name == f"{ctx.variant.id}.{name}")


def read_json(ctx: Context, name: str) -> dict:
    """The checkpoint's file `name`."""
    path: Path = ctx.weights()[file_index(ctx, name)]
    return json.loads(path.read_text(encoding="utf-8"))


def _pixels(bins: list[int], size: tuple[int, int]) -> list[int]:
    """`x, y, x, y, ..` location tokens in pixels of the image (width, height): the centres of the bins."""
    return [int(np.float32(b + 0.5) * np.float32(size[i % 2] / _BINS)) for i, b in enumerate(bins)]


def _boxes(text: str, size: tuple[int, int], *, named: bool = True) -> list[tuple[str, list[list[int]]]]:
    """Each phrase and the boxes behind it; not `named`: boxes without a phrase."""
    out = []
    for part in re.findall(r"[^<]+(?:<loc_\d+>){4,}" if named else r"(?:<loc_\d+>){4,}", text):
        phrase = re.match(r"\s*.*?(?=<loc_)", part)
        if phrase:
            boxes = [_pixels(list(map(int, b)), size) for b in re.findall(_LOCATION * 4, part)]
            out.append((phrase.group().strip(), boxes))
    return out


def _polygons(text: str, size: tuple[int, int], *, named: bool = True) -> list[tuple[str, list[list[int]]]]:
    """Each object's phrase and polygons (`x, y, x, y, ..`); not `named`: without a phrase."""
    out = []
    for part in re.findall(r"[^<]+" + _SHAPE if named else _SHAPE, text):
        phrase = re.match(r"\s*.*?(?=<loc_|<poly>)", re.sub(r"^<loc_\d+>", "", part))
        if not phrase:
            continue
        for shape in re.findall(r"<poly>(.*?)</poly>", part) if "<poly>" in part and "</poly>" in part else [part]:
            runs = [list(map(int, re.findall(_LOCATION, s))) for s in re.findall(r"((?:<loc_\d+>)+)(?:<sep>|$)", shape)]
            if runs:
                out.append((phrase.group().strip(), [_pixels(r[: len(r) // 2 * 2], size) for r in runs]))
    return out


def _ascii(phrase: str) -> str:
    return phrase.encode("ascii", "ignore").decode("ascii")


class Prompts:
    """The tokenizer of one checkpoint, its tasks and their answers."""

    def __init__(self, ctx: Context) -> None:
        """Read the vocabulary and the words that are no phrases."""
        from tokenizers import Tokenizer  # noqa: PLC0415 - optional dependency

        self.tokenizer = Tokenizer.from_file(str(ctx.weights()[file_index(ctx, "tokenizer.json")]))
        rules = read_json(ctx, "processor_config.json")["post_processor_config"]
        self.no_phrases = frozenset(rules["phrase_grounding"]["banned_grounding_tokens"])

    def encode(self, prompt: str, max_length: int) -> tuple[str, list[int]]:
        """The task and the token ids behind the image's: start, the task's question, end.

        Raises:
            InputError: An unknown task, a missing or unexpected argument, or too long a text.
        """
        tag, sep, argument = prompt.partition(">")
        task, argument = tag + sep, argument.strip()
        if task in _QUESTIONS and not argument:
            question = _QUESTIONS[task]
        elif task in _QUESTIONS_ABOUT and argument:
            if task.startswith("<REGION_TO"):
                if not re.fullmatch(r"(<loc_(?:0|[1-9][0-9]{0,2})>){4}", argument):
                    msg = "Expected four <loc_N> tokens with N between 0 and 999"
                    raise InputError(msg)
                left, top, right, bottom = map(int, re.findall(r"[0-9]+", argument))
                if left > right or top > bottom:
                    msg = "Region coordinates must be in left, top, right, bottom order"
                    raise InputError(msg)
            question = _QUESTIONS_ABOUT[task].format(argument)
        else:
            msg = f"Unknown task or invalid argument for Florence-2 prompt {task!r}"
            raise InputError(msg)
        ids = self.tokenizer.encode(f"<s>{question}</s>", add_special_tokens=False).ids
        if IMAGE_TOKENS + len(ids) > max_length or "<image>" in question:
            msg = "Prompt too long or contains a reserved image token"
            raise InputError(msg)
        return task, ids

    def decode(self, ids: list[int]) -> str:
        """The text of an answer with its special tokens."""
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def parse(self, text: str, task: str, size: tuple[int, int]) -> dict[str, object]:
        """The answer `text` to `task` for an image of `size` (width, height): `{task: a text or lists}`."""
        text = text.replace("<s>", "").replace("</s>", "")
        shapes = text.replace("<pad>", "")
        if task == "<OCR_WITH_REGION>":
            found = re.findall("(.+?)" + _LOCATION * 8, shapes)
            boxes = [_pixels(list(map(int, bins)), size) for _, *bins in found]
            return {task: {"quad_boxes": boxes, "labels": [words.strip() for words, *_ in found]}}
        if task in {"<REFERRING_EXPRESSION_SEGMENTATION>", "<REGION_TO_SEGMENTATION>"}:
            objects = _polygons(shapes, size, named=False)
            return {task: {"polygons": [p for _, p in objects], "labels": [name for name, _ in objects]}}
        if task == "<OPEN_VOCABULARY_DETECTION>" and "<poly>" in shapes:
            objects = _polygons(shapes, size)
            answer = {"polygons": [p for _, p in objects], "polygons_labels": [name for name, _ in objects]}
            return {task: {"bboxes": [], "bboxes_labels": [], **answer}}
        if task not in {
            "<OD>",
            "<DENSE_REGION_CAPTION>",
            "<REGION_PROPOSAL>",
            "<CAPTION_TO_PHRASE_GROUNDING>",
            "<OPEN_VOCABULARY_DETECTION>",
        }:
            return {task: text.strip()}
        phrases = _boxes(shapes, size, named=task != "<REGION_PROPOSAL>")
        if task == "<CAPTION_TO_PHRASE_GROUNDING>":
            phrases = [(name, boxes) for name, boxes in phrases if name not in self.no_phrases]
        boxes = [box for _, boxes in phrases for box in boxes]
        labels = [_ascii(name) for name, boxes in phrases for _ in boxes]
        if task == "<OPEN_VOCABULARY_DETECTION>":
            return {task: {"bboxes": boxes, "bboxes_labels": labels, "polygons": [], "polygons_labels": []}}
        return {task: {"bboxes": boxes, "labels": labels}}
