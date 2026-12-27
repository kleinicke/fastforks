"""EdgeTAM video-tracking goldens from the reference implementation.

Reference: upstream facebookresearch/EdgeTAM (`edgetam.REF_COMMIT`), CPU float32, `build_sam2_video_predictor` +
`SAM2VideoPredictor` on `tests/synth.py` `clip()`, prompted and stored as the video part of `sam2.py` (its PNG loading
and its scipy hole filling), and the box prompt on `LONG` frames (`long_box_`: more frames than the 7 memory maps and
the 16 object pointers). Written to `$FASTFORKS_GOLDEN_PATH/edgetam-video@1.npz`: its own file, so the image golden
`edgetam@1` stays as it is. Its SHA-256 is `tests/test_promptable_segmentation_video.py` `EDGETAM_VIDEO_SHA256`.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/edgetam_video.py EDGETAM_CHECKOUT
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import sam2 as sam2_golden  # tools/golden/sam2.py, before the reference package of the same name
import torch
from _common import reference_tree
from edgetam import REF_COMMIT, _untrained

from synth import clip_prompts

GOLDEN = "edgetam-video@1"  # fixed: the file name of these goldens
LONG = 20


def main() -> None:
    tree = reference_tree(Path(sys.argv[1]), REF_COMMIT)
    del sys.modules["sam2"]
    sys.path.insert(0, str(tree))
    import sam2.modeling.backbones.timm as backbone  # noqa: PLC0415  # reference checkout

    backbone.create_model = partial(_untrained, backbone.create_model)
    sam2_golden._patch_video_loading()  # noqa: SLF001
    sam2_golden.SAMURAI_FRAMES = LONG  # the length of a clip with prompts of its own
    config, weights = "configs/edgetam.yaml", tree / "checkpoints" / "edgetam.pt"
    maps = sam2_golden._video(config, weights)  # noqa: SLF001
    maps |= sam2_golden._video(config, weights, {"long_box_": clip_prompts()["video_box_"]})  # noqa: SLF001
    buf = io.BytesIO()
    np.savez(buf, allow_pickle=False, **{k: v.astype(np.float32) for k, v in maps.items()})
    data = buf.getvalue()
    (Path(os.environ["FASTFORKS_GOLDEN_PATH"]) / f"{GOLDEN}.npz").write_bytes(data)
    print(GOLDEN, hashlib.sha256(data).hexdigest(), f"torch {torch.__version__}")


if __name__ == "__main__":
    main()
