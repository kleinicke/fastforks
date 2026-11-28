"""V-JEPA 2 encoder goldens from the reference implementation.

Reference: Hugging Face `transformers` (`REF_VERSION`) `VJEPA2Model`, CPU float32, eager attention,
encoder only, loaded from the `facebook/vjepa2-<arch>-fpc64-256` repositories (local copies) with
`crop_size=128`: the reference fixes the rotary position ids to the square `crop_size / 16` grid, so a 128 x 128 input
has the 8 x 8 grid it was written for. Input: the 8-frame synthetic clip `tests/synth.py clip(8)` resized as
`fastforks.features` does (128 x 128, bicubic, antialiased, clamped; ImageNet normalisation). Outputs:
`last_hidden_state` (final LayerNorm), `pooler_output` (its token mean, the port's definition), `hidden_states.0`
(patch embedding) and `.1` (after block 1).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/vjepa2.py WEIGHTS_DIR [vitl vitg ...]

`WEIGHTS_DIR` holds `vjepa2-<arch>-fpc64-256/` (config.json, model.safetensors). Needs transformers == `REF_VERSION`
(not a fastforks dependency: run with an environment that has it).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from _common import write

from synth import clip

UPSTREAM = "https://github.com/huggingface/transformers"
REF_VERSION = "5.19.0"
SIZE = 128  # tests/test_golden.py VIDEO_SIZE
LAYERS = (0, 1)  # tests/test_golden.py FEATURES_LAYERS
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
VARIANTS = ["vitl", "vitg"]


def _input() -> torch.Tensor:
    """`[1, T, 3, 128, 128]` normalised clip."""
    x = torch.from_numpy(np.stack(clip(8))).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=(SIZE, SIZE), mode="bicubic", antialias=True).clamp(0, 1)
    return ((x - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1))[None]


def main() -> None:
    weights = Path(sys.argv[1])
    os.environ["HF_HUB_OFFLINE"] = "1"
    import transformers  # noqa: PLC0415 - reference environment
    from transformers import VJEPA2Model  # noqa: PLC0415

    assert transformers.__version__ == REF_VERSION, transformers.__version__  # noqa: S101
    x = _input()
    for arch in sys.argv[2:] or VARIANTS:
        net = VJEPA2Model.from_pretrained(
            weights / f"vjepa2-{arch}-fpc64-256", attn_implementation="eager", dtype=torch.float32, crop_size=SIZE
        ).eval()
        enc_net, hs = net.encoder, {}  # the HF encoder returns no hidden states: hook the embeddings and block 1
        enc_net.embeddings.register_forward_hook(lambda _m, _i, o, hs=hs: hs.__setitem__(0, o))
        enc_net.layer[0].register_forward_hook(lambda _m, _i, o, hs=hs: hs.__setitem__(1, o[0]))
        with torch.inference_mode():
            enc = enc_net(pixel_values_videos=x).last_hidden_state
        maps = {"last_hidden_state": enc, "pooler_output": enc.mean(1)}
        maps |= {f"hidden_states.{i}": hs[i] for i in LAYERS}
        write(
            f"vjepa2-{arch}-fpc64-256@1",
            {k: v[0].numpy() for k, v in maps.items()},
            family="vjepa2",
            upstream=f"{UPSTREAM}@v{REF_VERSION}",
            patch=None,
            settings=f"CPU float32, VJEPA2Model eager, crop_size {SIZE}, 8 frames, torch {torch.__version__}",
            task="features",
        )
        print(f"  tokens {tuple(enc.shape)}, max |hs1| {hs[1].abs().max():.1f}")


if __name__ == "__main__":
    main()
