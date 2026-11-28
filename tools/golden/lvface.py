"""LVFace goldens from the authors' network (github.com/bytedance/LVFace @ `COMMIT`, unpatched).

Reference: `backbones.get_model(<name>)` (`backbones/vit.py`) with the HF `LVFace-<T|S|B|L>_Glint360K.pt` weights loaded
strictly, CPU float32, on a 120 x 120 face crop of scikit-image's `astronaut` (public domain, NASA; stored as `input`).
Pre-processing as `inference_onnx.py` on float pixels: resize to 112 x 112 (bilinear: torch `interpolate` replaces
`cv2.resize`, which rounds to uint8 in between), RGB, `(x - 0.5) / 0.5`. The stored descriptor is the network output
L2-normalised (the port's definition; upstream compares raw features by cosine similarity).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/lvface.py <LVFace clone> <weights dir> [t s b l]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from _common import reference_tree, write

UPSTREAM = "https://github.com/bytedance/LVFace"
COMMIT = "80bd20c8bb78e56eb708941180d800a27c396a6b"
NAMES = {
    "t": "vit_t_dp005_mask0",
    "s": "vit_s_dp005_mask_0",
    "b": "vit_b_dp005_mask_005",
    "l": "vit_l_dp005_mask_005",
}
SIZE = 112


def crop() -> np.ndarray:
    """The face crop `[120, 120, 3]` uint8 of scikit-image's astronaut image."""
    from skimage import data  # noqa: PLC0415 - reference environment

    return data.astronaut()[50:170, 155:275]


def network(clone: Path, name: str, weights: Path) -> torch.nn.Module:
    """Upstream `get_model(name)` of `clone` at `COMMIT` with `weights`, CPU float32, eval."""
    tree = str(reference_tree(clone, COMMIT))
    sys.path.insert(0, tree)
    from backbones import get_model  # noqa: PLC0415 - upstream's package

    net = get_model(name, fp16=False)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return net.eval()


def predict(net: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`[B, 3, H, W]` RGB in [0, 1] -> unit descriptors `[B, 512]` float32."""
    y = F.interpolate(x, (SIZE, SIZE), mode="bilinear", align_corners=False)
    return F.normalize(net((y - 0.5) / 0.5).float(), dim=-1)


def main() -> None:
    clone, weights = Path(sys.argv[1]), Path(sys.argv[2])
    img = crop()
    x = torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float() / 255
    for v in sys.argv[3:] or list(NAMES):
        net = network(clone, NAMES[v], weights / f"LVFace-{v.upper()}_Glint360K.pt")
        with torch.no_grad():
            d = predict(net, x)[0].numpy()
        write(
            f"lvface-{v}@1",
            {"input": img.astype(np.float32), "descriptor": d},
            family="lvface",
            upstream=f"{UPSTREAM}@{COMMIT}",
            patch=None,
            settings=(
                f"CPU float32, backbones.get_model('{NAMES[v]}') + HF Glint360K weights, 120x120 astronaut face crop "
                f"resized to {SIZE}x{SIZE} bilinear (float), (x - 0.5) / 0.5, L2-normalised, torch {torch.__version__}"
            ),
            task="retrieval",
        )


if __name__ == "__main__":
    main()
