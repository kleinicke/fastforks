"""UVDoc restoration golden from the reference implementation.

Reference: upstream tanguymagne/UVDoc (`REF_COMMIT`) `model.py` `UVDocnet(num_filter=32, kernel_size=5)` with the
checkpoint's `model_state`, called as `demo.py unwarp_img`: `cv2.resize` (INTER_LINEAR) of the float32 RGB image to
488 x 712, `model(inp)`, `utils.bilinear_unwarping` at the input size; on the CPU in float32, without the uint8
rounding, clamped to [0, 1]. Input: `tests/synth.py image(SIZE)` stored as `input`; output `image` `[3, H, W]`.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/uvdoc.py UVDOC_CHECKOUT WEIGHTS_DIR

WEIGHTS_DIR holds `uvdoc.pkl` (upstream `model/best_model.pkl`). Run with `CUDA_VISIBLE_DEVICES=`. `model.py` and
`utils.py` are loaded by path, unmodified (`utils.py`'s `from model import` resolves to the loaded module).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from _common import image, reference_tree, write

if TYPE_CHECKING:
    import types

FAMILY = "uvdoc"
UPSTREAM = "https://github.com/tanguymagne/UVDoc"
REF_COMMIT = "4c9b82b537057aff2526e6dd118a847cdd072e82"
SIZE = (150, 110)


def _load(tree: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, tree / f"{name}.py")
    if spec is None or spec.loader is None:
        raise ImportError(tree / f"{name}.py")
    sys.modules[name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkout", type=Path, help="git checkout of tanguymagne/UVDoc")
    ap.add_argument("weights", type=Path, help="directory with uvdoc.pkl")
    a = ap.parse_args()
    if torch.cuda.is_available():
        msg = "run with CUDA_VISIBLE_DEVICES= (the reference runs on the CPU)"
        raise SystemExit(msg)
    tree = reference_tree(a.checkout, REF_COMMIT)
    model, utils = _load(tree, "model"), _load(tree, "utils")
    net = model.UVDocnet(num_filter=32, kernel_size=5)
    ckpt = torch.load(a.weights / "uvdoc.pkl", map_location="cpu", weights_only=True)
    net.load_state_dict(ckpt["model_state"], strict=True)
    net.eval()
    img = image(*SIZE).astype(np.float32) / 255
    inp = torch.from_numpy(cv2.resize(img, utils.IMG_SIZE).transpose(2, 0, 1)).unsqueeze(0)
    with torch.inference_mode():
        points, _ = net(inp)
        out = utils.bilinear_unwarping(
            torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0), points, tuple(img.shape[:2][::-1])
        )
    out = out[0].clamp(0, 1).numpy()
    write(
        "uvdoc@1",
        {"input": image(*SIZE).astype(np.float32), "image": out},
        family=FAMILY,
        upstream=f"{UPSTREAM}@{REF_COMMIT}",
        patch=None,
        settings=f"CPU float32, demo.py unwarp_img (cv2 {cv2.__version__} INTER_LINEAR), clamped, no uint8 rounding; "
        f"tests/synth.py image{SIZE}; torch {torch.__version__}",
        task="restoration",
    )
    print(f"  uvdoc: image {out.shape}, mean {out.mean():.4f}")


if __name__ == "__main__":
    main()
