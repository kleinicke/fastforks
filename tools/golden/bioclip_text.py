"""Generate BioCLIP retrieval references with open-clip-torch 4.3.0, using its own PIL transform and tokenizer.

FASTFORKS_GOLDEN_PATH=... python tools/golden/bioclip_text.py <directory of card files> [ref ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import open_clip
import torch
from _common import write
from image_text import photo
from PIL import Image

from synth import texts

if TYPE_CHECKING:
    from collections.abc import Callable

UPSTREAM = "https://github.com/mlfoundations/open_clip@95b456ace5fca925999004883e7e5fa5ad9d7c55"
FILES = {
    "bioclip-text": "bioclip_open_clip_pytorch_model.bin",
    "bioclip-2-text": "bioclip_2_open_clip_model.safetensors",
}


def reference(root: Path, ref: str) -> tuple[open_clip.CLIP, Callable, Callable]:
    """Both towers in the architecture and preprocessing of the authors' OpenCLIP config."""
    cfg = json.loads((root / (ref.removesuffix("-text") + ".open_clip_config.json")).read_text(encoding="utf-8"))
    net = open_clip.CLIP(**cfg["model_cfg"])
    open_clip.load_checkpoint(net, str(root / FILES[ref]), strict=True, weights_only=True)
    preprocess = open_clip.image_transform(net.visual.image_size, is_train=False, **cfg["preprocess_cfg"])
    return net.eval(), preprocess, open_clip.tokenize


def main() -> None:
    assert open_clip.__version__ == "4.3.0"  # noqa: S101
    root = Path(sys.argv[1])
    img = photo()
    for ref in sys.argv[2:] or list(FILES):
        net, preprocess, tokenize = reference(root, ref)
        with torch.no_grad():
            d = net.encode_image(preprocess(Image.fromarray(img))[None], normalize=True)
            t = net.encode_text(tokenize(texts()), normalize=True)
        write(
            f"{ref}@1",
            {"input": img.astype("float32"), "descriptor": d[0].numpy(), "text": t.numpy()},
            family="image_text",
            upstream=UPSTREAM,
            patch=None,
            settings=(
                f"CPU float32, open-clip-torch {open_clip.__version__}, imageomics/{ref.removesuffix('-text')}, "
                f"PIL shortest-side resize and crop, 192x256 astronaut photo, 6 fixed texts (tests/synth.texts), "
                f"77 tokens, L2-normalised, torch {torch.__version__}"
            ),
            task="retrieval",
        )
        del net


if __name__ == "__main__":
    main()
