"""BiRefNet goldens from the weights' own code (the HF repos' `birefnet.py`).

Reference: `birefnet.py` + `BiRefNet_config.py` of the HF snapshot (`HF_REVISION`, unpatched; needs
transformers, timm, kornia, einops), CPU float32, the safetensors loaded strictly, on scikit-image's `coffee.png` (CC0,
Rachel Michetti), for the matting and portrait weights `astronaut.png` (public domain, NASA); `IMAGE_SHA256`; stored as
`input`; the synthetic test image is all background for one model and all foreground for another. Pre- and
post-processing as the HF model card on float tensors: resize to 1024 x 1024 (`SIZES`: 2048 for the HR weights;
bilinear, antialiased: torchvision `Resize` on tensors), ImageNet normalisation, `model(x)[-1].sigmoid()`, bicubic
resize back to the image size, antialiased and clamped to [0, 1] (the card resizes the 8-bit mask with PIL, whose filter
is antialiased; float keeps the golden free of rounding).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/birefnet.py birefnet <HF snapshot> <weights.safetensors> IMAGE_PNG
"""

from __future__ import annotations

import hashlib
import importlib
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from _common import write
from PIL import Image

UPSTREAM = "https://huggingface.co"
HF_REVISION = {
    "birefnet": ("ZhengPeng7/BiRefNet", "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"),
    "birefnet-lite": ("ZhengPeng7/BiRefNet_lite", "aa62cd87eafb9cc43056d08ef3615a14628b831d"),
    "rmbg-2.0": ("briaai/RMBG-2.0", "2fd7b4b0f2393ddb39a267fb62df6c010928a6c6"),  # gated, CC BY-NC 4.0
    "birefnet-matting": ("ZhengPeng7/BiRefNet-matting", "8f8a4ff740900da6d8115ebff754bb4daae2e4cd"),
    "birefnet-hr-matting": ("ZhengPeng7/BiRefNet_HR-matting", "235c7cfcaf922db398d9ef61365f7709dea159f0"),
    "birefnet-portrait": ("ZhengPeng7/BiRefNet-portrait", "e91ff64c3d4c3b10e661db76f05ee45c18e938a8"),
}
IMAGE_SHA256 = {  # skimage 0.26 data/
    "coffee.png": "cc02f8ca188b167c775a7101b5d767d1e71792cf762c33d6fa15a4599b5a8de7",
    "astronaut.png": "88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5",
}
SIZE = 1024
SIZES = {"birefnet-hr-matting": 2048}  # network input side where it is not SIZE
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def network(snapshot: Path, weights: Path) -> Any:  # noqa: ANN401 - the HF model class
    """The HF `BiRefNet` of `snapshot` (its `birefnet.py`) with `weights`, CPU float32, eval."""
    from safetensors.torch import load_file  # noqa: PLC0415

    pkg = Path(tempfile.mkdtemp(prefix="ff-birefnet-")) / "hf_birefnet"
    pkg.mkdir()
    for f in ("birefnet.py", "BiRefNet_config.py"):
        shutil.copy(snapshot / f, pkg / f)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for k in [k for k in sys.modules if k.split(".")[0] == "hf_birefnet"]:  # a second snapshot in one process
        del sys.modules[k]
    sys.path.insert(0, str(pkg.parent))
    mod = importlib.import_module("hf_birefnet.birefnet")
    cfg = importlib.import_module("hf_birefnet.BiRefNet_config")
    sys.path.remove(str(pkg.parent))
    net = mod.BiRefNet(bb_pretrained=False, config=cfg.BiRefNetConfig(bb_pretrained=False))
    net.load_state_dict(load_file(weights), strict=True)
    return net.eval()


def predict(net: Any, x: torch.Tensor, size: int = SIZE) -> torch.Tensor:  # noqa: ANN401 - the HF model class
    """`[B, 3, H, W]` RGB in [0, 1] -> alpha `[B, H, W]` float32 (the network's dtype and device)."""
    p = next(net.parameters())
    y = F.interpolate(x, (size, size), mode="bilinear", align_corners=False, antialias=True)
    mean, std = (torch.tensor(v, device=x.device)[:, None, None] for v in (MEAN, STD))
    y = net(((y - mean) / std).to(p.dtype))[-1].float().sigmoid()
    return F.interpolate(y, x.shape[-2:], mode="bicubic", align_corners=False, antialias=True)[:, 0].clamp(0, 1)


def main() -> None:
    name, snapshot, weights, png = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    photo = "astronaut.png" if name.endswith(("matting", "portrait")) else "coffee.png"
    if hashlib.sha256(png.read_bytes()).hexdigest() != IMAGE_SHA256[photo]:
        msg = f"{png} is not scikit-image's {photo}"
        raise SystemExit(msg)
    img = np.asarray(Image.open(png).convert("RGB"))
    repo, rev = HF_REVISION[name]
    size = SIZES.get(name, SIZE)
    net = network(snapshot, weights)
    x = torch.from_numpy(img.copy()).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad():
        alpha = predict(net, x, size)[0].numpy().astype(np.float32)
    write(
        f"{name}@1",
        {"input": img.astype(np.float32), "alpha": alpha},
        family="birefnet",
        upstream=f"{UPSTREAM}/{repo}@{rev}",
        patch=None,
        settings=(
            f"CPU float32, HF birefnet.py + weights {repo}@{rev}, {size}x{size} bilinear antialiased, ImageNet "
            f"normalisation, sigmoid, bicubic antialiased back, {photo}, torch {torch.__version__}"
        ),
        task="matting",
    )
    print(f"  alpha {alpha.shape}, mean {alpha.mean():.4f}")


if __name__ == "__main__":
    main()
