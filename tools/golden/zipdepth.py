"""ZipDepth goldens from the reference implementation.

Reference: upstream fabiotosi92/ZipDepth (`REF_COMMIT`), CPU float32, `DepthInference.infer_image` with the default
`input_size=384` (OpenCV bilinear resize of the BGR uint8 image, ImageNet normalisation in the network, bilinear
upsampling back with `align_corners=True`). Run this with a Python that has OpenCV installed (matplotlib is stubbed).

    FASTFORKS_GOLDEN_PATH=... python tools/golden/zipdepth.py CHECKOUT WEIGHTS_DIR [zipdepth-base zipdepth-base-npu]

`WEIGHTS_DIR` holds `zipdepth_base.pth` and `zipdepth_base_npu.pth` (the checkpoints directory of the checkout).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from _common import image, reference_tree, write

UPSTREAM = "https://github.com/fabiotosi92/ZipDepth"
REF_COMMIT = "91f3fd21e131641f51e8d35736d1958350180e3a"
VARIANTS = {
    "zipdepth-base": ("zipdepth_base.pth", True),
    "zipdepth-base-npu": ("zipdepth_base_npu.pth", False),
}  # ref: (file, unfold)


def main() -> None:
    repo, weights = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(reference_tree(repo, REF_COMMIT)))
    sys.path.remove(str(Path(__file__).resolve().parent))
    import types  # noqa: PLC0415

    # the reference's colormap helper imports matplotlib at module level; the golden never draws
    sys.modules.setdefault("matplotlib", types.ModuleType("matplotlib")).pyplot = sys.modules.setdefault(  # ty: ignore[unresolved-attribute]
        "matplotlib.pyplot", types.ModuleType("matplotlib.pyplot")
    )
    import torch  # noqa: PLC0415 - after the path set-up
    from zipdepth.inference.predictor import DepthInference  # noqa: PLC0415 - reference checkout

    bgr = np.ascontiguousarray(image()[..., ::-1])  # infer_image takes cv2.imread's BGR
    for ref in sys.argv[3:] or VARIANTS:
        file, unfold = VARIANTS[ref]
        pred = DepthInference(str(weights / file), "base", "cpu", upsample_unfold=unfold, warmup_iters=0)
        with torch.inference_mode():
            inv = pred.infer_image(bgr)
        write(
            f"{ref}@1",
            {"inverse_depth": inv},
            family="zipdepth",
            upstream=f"{UPSTREAM}@{REF_COMMIT}",
            patch=None,
            settings=f"CPU float32, DepthInference.infer_image(input_size=384), torch {torch.__version__}",
            task="depth",
        )
        print(f"  median inverse depth {np.median(inv):.4f}")


if __name__ == "__main__":
    main()
