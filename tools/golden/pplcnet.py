"""PP-LCNet doc orientation goldens from PaddlePaddle (the authors' inference program).

Reference: `paddle.inference` running PaddleX's `inference.json` + `inference.pdiparams` (the card's files) on the
CPU in float32, on the card's `[io]` transform of a synthetic text page (`ocr._api.text_page`, 300 x 220, rotated by
90 degrees counter-clockwise; stored as `input`). The program ends in a softmax: the golden `logits` are the log of
its probabilities, as the runner returns them. The network is what the golden checks (PaddleX's OpenCV resize is
measured by the scanner evaluation instead).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/pplcnet.py PADDLE_PYTHON MODEL_DIR

`PADDLE_PYTHON` is a Python with `paddlepaddle` (3.3), outside this repo; it runs `pplcnet_paddle.py`. `MODEL_DIR`
holds the card's `PP-LCNet_x1_0_doc_ori/` files.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from _common import write

from fastforks._core import registry
from fastforks._core.preprocess import resize_crop, scale
from fastforks.ocr._api import text_page

TASK = "classification"


def page() -> np.ndarray:
    """The golden input: a synthetic text page `[H, W, 3]` uint8, turned 90 degrees counter-clockwise."""
    return np.ascontiguousarray(np.rot90(text_page(300, 220)))


def main() -> None:
    paddle_python, model = Path(sys.argv[1]), Path(sys.argv[2])
    card, variant = registry.resolve(TASK, "pplcnet-doc-ori")
    img = page()
    x = scale(resize_crop(torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255, variant.io), variant.io)
    with tempfile.TemporaryDirectory(prefix="ff-pplcnet-") as tmp:
        inp, out = Path(tmp) / "x.npy", Path(tmp) / "out.npz"
        np.save(inp, x.numpy())
        script = Path(__file__).with_name("pplcnet_paddle.py")
        subprocess.run([paddle_python, "-I", script, model, inp, out], check=True)
        with np.load(out) as res:
            probs, versions = res["probs"][0], str(res["versions"])
    write(
        variant.ref,
        {"logits": np.log(probs), "input": img.astype(np.float32)},
        family=card.family,
        upstream=f"{card.upstream}@{card.upstream_commit}",
        patch=None,
        settings=f"CPU float32 (no oneDNN), paddle.inference, {versions}",
        task=TASK,
    )
    print(f"  probs {np.round(probs, 4).tolist()}")


if __name__ == "__main__":
    main()
