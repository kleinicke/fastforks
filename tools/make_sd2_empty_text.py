"""Write `src/fastforks/shared/sd2/empty_text.npz`: the text states of the empty prompt, one entry per family.

    uv run python tools/make_sd2_empty_text.py

The Stable Diffusion 2 families condition their UNet on the empty prompt only, so the text encoder of their released
weights (0.7-1.4 GB, downloaded here if it is not local) gives one constant. `tests/test_sd2.py` compares the file with
the encoders found locally.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fastforks._core.files import FileSpec, locate
from fastforks._core.registry import WEIGHTS_PATH_ENV
from fastforks.shared.sd2 import EMPTY_PROMPT, EMPTY_PROMPT_77
from fastforks.shared.sd2.torch_net import EMPTY_TEXT, encode_text

HF = "https://huggingface.co/{}/resolve/{}/text_encoder/{}"
ENCODERS = {
    family: (FileSpec(f"text_encoder/{name}", sha256, size, HF.format(repo, revision, name)), prompt)
    for family, repo, revision, name, size, sha256, prompt in (
        (
            "marigold",
            "prs-eth/marigold-depth-v1-1",
            "9571e7123e258cf052b4e54241f17971c290e9a8",
            "model.safetensors",
            1361597018,
            "cce6febb0b6d876ee5eb24af35e27e764eb4f9b1d0b7c026c8c3333d4cfc916c",
            EMPTY_PROMPT,
        ),
        (
            "marigold_normals",  # the same file in marigold-normals-v1-1
            "prs-eth/marigold-normals-lcm-v0-1",
            "28214f06633a6a73088b569d1d068c3e48ea7902",
            "model.safetensors",
            1361597016,
            "1e4aa519f64dc6386f88221a66c106a09fa027b47a20cc0e126687695f2a6669",
            EMPTY_PROMPT,
        ),
        (
            "lotus",
            "jingheya/lotus-normal-g-v1-1",
            "92b42fd7f5c3f97f09a2af8e96263d87ea899bf1",
            "model.safetensors",
            680820392,
            "bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f",
            EMPTY_PROMPT,
        ),
        (
            "stablenormal",
            "Stable-X/yoso-normal-v0-3",
            "2202fcb69960d94b437e06c19c556a12ceeb57c0",
            "model.fp16.safetensors",
            680820392,
            "bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f",
            EMPTY_PROMPT_77,
        ),
    )
}


def states(family: str, *, allow_download: bool = True) -> np.ndarray:
    """The text encoder's `[1, tokens, 1024]` float32 states of the family's empty prompt."""
    spec, prompt = ENCODERS[family]
    path = locate(spec, group=family, env_var=WEIGHTS_PATH_ENV, allow_download=allow_download)
    return encode_text(path, prompt).numpy()


def main() -> None:
    out = {family: states(family) for family in ENCODERS}
    np.savez_compressed(EMPTY_TEXT, **out)
    print(Path(EMPTY_TEXT).stat().st_size, "bytes", {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
