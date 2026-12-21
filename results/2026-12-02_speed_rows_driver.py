"""tools/speed_check.py with the pose floor input (one person on a COCO image), for compile / tensorrt rows.

    python results/2026-12-02_speed_rows_driver.py run --modes compile tensorrt --only sapiens2-pose-0.4b --out ROWS

The pose floor rows (docs/data/speed.jsonl, sapiens2-pose-*) time ONE person box of COCO val2017 000000013291.jpg
(335x500, box 288.33,138.57,499.11,300.42), float CUDA image in. speed_check's own synthetic pose input is three crops, which
made the 2026-11-29 compile / tensorrt rows a different workload. Only `lib_inputs` differs from tools/speed_check.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import speed_check as sc  # noqa: E402

IMG = Path("/home/florian/projects/data/coco/val2017/000000013291.jpg")
BOX = [288.33, 138.57, 499.11, 300.42]
SCENE = "COCO val2017 000000013291.jpg, one person (GT box)"
sc.SCENES["COCO"] = IMG
_orig = sc.lib_inputs


def lib_inputs(model, task, ref, inp):
    if ref.startswith("sapiens2-pose") and inp["scene"].startswith("COCO"):
        import numpy as np
        import torch
        from PIL import Image

        a = np.asarray(Image.open(IMG).convert("RGB"))
        image = torch.from_numpy(a).permute(2, 0, 1).float().div(255).cuda()
        return (image,), {"boxes": torch.tensor([BOX], dtype=torch.float32, device="cuda")}
    return _orig(model, task, ref, inp)


sc.lib_inputs = lib_inputs
sc.__file__ = __file__
if __name__ == "__main__":
    sys.exit(sc.main())
