"""Generate a LoopMap reference with the pinned Meta code.

    FASTFORKS_GOLDEN_PATH=... python tools/golden/loopmap.py LOOPMAP_CHECKOUT --seeded
    FASTFORKS_GOLDEN_PATH=... python tools/golden/loopmap.py LOOPMAP_CHECKOUT model.safetensors

The seeded reference tests the full architecture independently of access to the released weights.
Use an authorized official checkpoint for the default resolution, stopping rule and trained-weight parity.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from _common import reference_tree, write

import goldens
from loopmap_fixture import seeded_loopmap
from synth import scene

UPSTREAM = "https://github.com/facebookresearch/loopmap"
REF_COMMIT = "c9000a8307def5920f118fdb3dc70438f164d3f6"


def main() -> None:
    """Compare the upstream reconstruction on the four-view reference scene."""
    tree = reference_tree(Path(sys.argv[1]), REF_COMMIT)
    sys.path.insert(0, str(tree))
    from loopmap.inference import decode_cameras_and_points, inference_size_hw  # noqa: PLC0415
    from loopmap.models import LoopMap  # noqa: PLC0415
    from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig  # noqa: PLC0415

    seeded = sys.argv[2] == "--seeded"
    net = seeded_loopmap(LoopMap) if seeded else LoopMap.from_checkpoint(Path(sys.argv[2]))
    side = 96 if seeded else 512
    stopping = AdaptiveStoppingConfig(max_steps=3, cutoff=0.0) if seeded else AdaptiveStoppingConfig()
    images = torch.from_numpy(scene()["images"]).permute(0, 3, 1, 2).float() / 255
    h, w = images.shape[-2:]
    hn, wn = inference_size_hw(h, w, long_side=side)
    x = F.interpolate(images, (hn, wn), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
    with torch.inference_mode():
        out = net(x[None], stopping=stopping)
        poses, k, _ = decode_cameras_and_points(out.pose_enc, out.depth)
        depth = F.interpolate(out.depth, (h, w), mode="bilinear", align_corners=False)[0]
        # Map upstream pixel centres back through the half-pixel resize transform.
        k[:, :, :2, 2] += 0.5
        k[:, :, 0] *= w / wn
        k[:, :, 1] *= h / hn
        k[:, :, :2, 2] -= 0.5
        maps = {"intrinsics": k[0].numpy(), "cam_to_world": poses[0].numpy(), "depth": depth.numpy()}
    write(
        "loopmap@1",
        maps,
        family="loopmap",
        task="multiview",
        upstream=f"{UPSTREAM}@{REF_COMMIT}",
        patch=None,
        settings=(
            f"{'Seeded architecture only (untrained)' if seeded else 'Official checkpoint'}, "
            f"CPU float32, 4 views, long side {side}, steps {out.stop_steps}, torch {torch.__version__}"
        ),
    )

    store = goldens.load("loopmap", "multiview")
    entry = store["refs"]["loopmap@1"]
    entry["gated"] = True
    if seeded:
        entry["fixture"] = "loopmap-seed-127"
        entry["options"] = [["long_side", side], ["max_steps", 3], ["cutoff", 0.0]]
    else:
        entry.pop("options", None)
        entry.pop("fixture", None)
    goldens.dump("loopmap", store, "multiview")


if __name__ == "__main__":
    main()
