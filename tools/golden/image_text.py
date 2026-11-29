"""Image-text goldens from the Hugging Face transformers reference (CLIP / SigLIP 2 with the authors' weights).

Reference: `CLIPModel` / `SiglipModel` (transformers `TRANSFORMERS`) with the pinned checkpoint, CPU float32, and the
checkpoint's own processors: `CLIPImageProcessor` + `CLIPTokenizer` (OpenAI CLIP: bicubic resize of the shortest side
to 224, centre crop, 77 tokens) or `SiglipImageProcessor` + the Gemma tokenizer (`tokenizer.json`: 256 x 256 bilinear
resize, 64 tokens, the text lower-cased as the model card asks). The photo is a 192 x 256 crop of scikit-image's
`astronaut` (public domain, NASA; stored as `input`), the texts `tests/synth.texts()`. The stored `descriptor` and
`text` are the L2-normalised `get_image_features` / `get_text_features`.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/image_text.py <weights dir> [ref ...]

`<weights dir>` holds the checkpoints' weight files under the Hugging Face names, one folder per repository
(`openai_clip-vit-base-patch16/pytorch_model.bin`, `google_siglip2-base-patch16-256/model.safetensors`, ...); the small
files (processor / tokenizer configs) are fetched at the pinned revision.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from _common import write

from synth import texts

UPSTREAM = "https://github.com/huggingface/transformers"
COMMIT = "c4c4605f961877852b89b97478536bb3a26b6fd1"
TRANSFORMERS = "5.19.0"
# ref -> (repository, pinned revision, kind)
REFS = {
    "clip-b32-openai-text": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", "clip"),
    "clip-b16-openai-text": ("openai/clip-vit-base-patch16", "57c216476eefef5ab752ec549e440a49ae4ae5f3", "clip"),
    "clip-l14-openai-text": ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41", "clip"),
    "siglip2-b16-256-text": ("google/siglip2-base-patch16-256", "3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab", "siglip"),
    "siglip2-l16-256-text": ("google/siglip2-large-patch16-256", "787800c8990e6f058423089178e718139608408c", "siglip"),
}
SMALL = ["config.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json",
         "merges.txt", "tokenizer.json"]  # fmt: skip


def photo() -> np.ndarray:
    """The 192 x 256 uint8 crop of the astronaut image."""
    from skimage import data  # noqa: PLC0415 - reference environment

    return np.ascontiguousarray(data.astronaut()[0:384:2, 0:512:2])


def reference(repo: str, revision: str, weights: Path) -> tuple[torch.nn.Module, object, object]:
    """The model, image processor and tokenizer of `repo` at `revision`; the weight files come from `weights`."""
    import tempfile  # noqa: PLC0415

    from huggingface_hub import hf_hub_download  # noqa: PLC0415
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer  # noqa: PLC0415

    tmp = Path(tempfile.mkdtemp(prefix="ff-ref-"))
    for name in SMALL:
        with contextlib.suppress(Exception):  # the repository has no such file
            (tmp / name).symlink_to(hf_hub_download(repo, name, revision=revision))
    for f in weights.iterdir():
        (tmp / f.name).symlink_to(f.resolve())
    return (
        AutoModel.from_pretrained(tmp).eval(),
        AutoImageProcessor.from_pretrained(tmp),
        AutoTokenizer.from_pretrained(tmp),
    )


def main() -> None:
    import transformers  # noqa: PLC0415

    assert transformers.__version__ == TRANSFORMERS, transformers.__version__  # noqa: S101
    root = Path(sys.argv[1])
    img = photo()
    for ref in sys.argv[2:] or list(REFS):
        repo, revision, kind = REFS[ref]
        net, proc, tok = reference(repo, revision, root / repo.replace("/", "_"))
        prompts = texts()
        if kind == "siglip":
            prompts = [t.lower() for t in prompts]
            batch = tok(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            kw = {"input_ids": batch["input_ids"]}
        else:
            batch = tok(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
            kw = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
        with torch.no_grad():
            pix = proc(images=img, return_tensors="pt")["pixel_values"]
            d = net.get_image_features(pixel_values=pix)
            t = net.get_text_features(**kw)
        d, t = (x if isinstance(x, torch.Tensor) else x.pooler_output for x in (d, t))
        write(
            f"{ref}@1",
            {
                "input": img.astype(np.float32),
                "descriptor": F.normalize(d.float(), dim=-1)[0].numpy(),
                "text": F.normalize(t.float(), dim=-1).numpy(),
            },
            family="image_text",
            upstream=f"{UPSTREAM}@{COMMIT}",
            patch=None,
            settings=(
                f"CPU float32, transformers {TRANSFORMERS} {net.__class__.__name__} + {repo}@{revision[:8]} with its "
                f"own image processor and tokenizer ({'lower-cased text, 64' if kind == 'siglip' else '77'} tokens), "
                f"192x256 astronaut photo, 6 fixed texts (tests/synth.texts), L2-normalised, torch {torch.__version__}"
            ),
            task="retrieval",
        )


if __name__ == "__main__":
    main()
