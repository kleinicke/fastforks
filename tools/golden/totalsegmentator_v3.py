"""Generate the references of the TotalSegmentator v3 CT checkpoints with TotalSegmentator 3.1.0.

Install upstream at COMMIT (nnU-Net at NNUNET, both from source) and set FASTFORKS_GOLDEN_PATH; weights from the
v3.0.0-weights release in TOTALSEG_HOME_DIR. Pass the upstream tests/reference_files/aorta_report/example_ct.nii.gz
and optionally one or more model IDs.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _HERE]
from totalsegmentator.predictor import TotalSegmentatorPredictor  # noqa: E402

sys.path.insert(0, str(_HERE))
from _common import write  # noqa: E402

COMMIT = "f84c96709727c6be0a5f3ea54b3b77eecdb65157"  # 3.1.0
NNUNET = "https://github.com/MIC-DKFZ/nnUNet@9920db74331c3a8a6813357c9ba4fde5e5104998"  # 2.9.0
CT_SHA256 = "372d98723e3283a8d4a0ae2f0ef1e581c0ad17b673b30b2e8d3e215180cc2a12"
VARIANTS = {  # task, fast, fastest, model_size
    "totalsegmentator-v3-total-single": ("total", False, False, "big"),
    "totalsegmentator-v3-total": ("total_5parts", False, False, "big"),
    "totalsegmentator-v3-total-3mm": ("total_5parts", True, False, "big"),
    "totalsegmentator-v3-total-6mm": ("total_5parts", False, True, "big"),
    "totalsegmentator-v3-total-small": ("total_5parts", False, False, "small"),
    "totalsegmentator-v3-total-small-3mm": ("total_5parts", True, False, "small"),
}


def main() -> None:
    ct = Path(sys.argv[1])
    if hashlib.sha256(ct.read_bytes()).hexdigest() != CT_SHA256:
        msg = "Expected example_ct.nii.gz from the pinned upstream checkout"
        raise ValueError(msg)
    img = nib.as_closest_canonical(nib.load(ct))
    starts = [(n - 96) // 2 for n in img.shape]
    img = img.slicer[tuple(slice(i, i + 96) for i in starts)]
    vol = np.asarray(img.dataobj, dtype=np.float32).T
    spacing = np.asarray(img.header.get_zooms()[::-1], dtype=np.float32)
    for name in sys.argv[2:] or VARIANTS:
        task, fast, fastest, size = VARIANTS[name]
        predictor = TotalSegmentatorPredictor(
            task, fast=fast, fastest=fastest, model_size=size, device="cpu", quiet=True
        )
        seg = predictor.predict(img, ml=True)
        write(
            f"{name}@1",
            {"input": vol, "spacing": spacing, "labels": np.asarray(seg.dataobj).T},
            family="totalsegmentator",
            upstream=f"https://github.com/wasserth/TotalSegmentator@{COMMIT}",
            patch=None,
            settings=f"example_ct centre 96^3 RAS, CPU float32, torch {torch.__version__}, nnU-Net {NNUNET}, "
            f"TotalSegmentatorPredictor({task!r}, fast={fast}, fastest={fastest}, model_size={size!r})",
            task="volume",
        )


if __name__ == "__main__":
    main()
