"""Generate the Florence-2 default caption with unmodified Transformers 5.19.

Run with FASTFORKS_GOLDEN_PATH set, for all variants or those named. Only the pinned checkpoint files and
the synthetic input are shared with FastForks.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import torch
import transformers
from _common import image, write
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration

from fastforks._core import registry


@torch.inference_mode()
def golden(ref: str) -> None:
    """Save the upstream caption token sequence of one variant, including special tokens."""
    card, variant = registry.resolve_any(ref)
    with tempfile.TemporaryDirectory() as tmp:
        for spec, path in zip(variant.weights, registry.weights(card, variant), strict=True):
            target = Path(tmp) / spec.name.removeprefix(variant.id + ".")
            try:
                target.symlink_to(path.resolve())
            except OSError:
                shutil.copyfile(path, target)
        model = Florence2ForConditionalGeneration.from_pretrained(
            tmp, dtype=torch.float32, local_files_only=True
        ).eval()
        processor = AutoProcessor.from_pretrained(tmp, local_files_only=True)
        inputs = processor(images=Image.fromarray(image()), text="<CAPTION>", return_tensors="pt")
        ids = model.generate(**inputs, num_beams=3, max_new_tokens=1024)
        print(processor.batch_decode(ids))
        write(
            variant.ref,
            {"token_ids": ids[0].numpy()},
            family=card.family,
            task=card.task,
            upstream="https://github.com/huggingface/transformers@c4c4605f961877852b89b97478536bb3a26b6fd1",
            patch=None,
            settings=(
                "CPU float32, synth.image(), <CAPTION>, num_beams=3, max_new_tokens=1024, "
                f"torch {torch.__version__}, transformers {transformers.__version__}"
            ),
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for name in sys.argv[1:] or ["florence-2-base", "florence-2-base-ft", "florence-2-large", "florence-2-large-ft"]:
        golden(name)
