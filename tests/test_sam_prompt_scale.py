"""The shared SAM prompt / mask frame helpers follow upstream `ResizeLongestSide` and `Sam.postprocess_masks`.

SAM, SAM-HQ, MobileSAM and EfficientViT-SAM used to carry their own copies of both; they now call `scale_prompts` and
`postprocess_masks` from `fastforks.shared.sam_prompt`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import fastforks
from fastforks.shared.sam_prompt import postprocess_masks, preprocess_shape, scale_prompts

CPU = torch.device("cpu")


def _apply_coords(coords: np.ndarray, size: tuple[int, int], long_side: int) -> np.ndarray:
    """Upstream `ResizeLongestSide.apply_coords` (NumPy float64), then `SamPredictor`'s float32 tensor."""
    (old_h, old_w), (new_h, new_w) = size, preprocess_shape(*size, long_side)
    c = coords.astype(float)
    c[..., 0] = c[..., 0] * (new_w / old_w)
    c[..., 1] = c[..., 1] * (new_h / old_h)
    return c.astype(np.float32)


@pytest.mark.parametrize("long_side", [1024, 512])
@pytest.mark.parametrize("size", [(480, 640), (771, 333), (1024, 1024), (17, 2900)])
def test_scale_prompts_matches_upstream(size: tuple[int, int], long_side: int) -> None:
    g = torch.Generator().manual_seed(0)
    h, w = size
    points = torch.rand(3, 2, 2, generator=g) * torch.tensor([w, h])
    labels = torch.tensor([[1, 0], [1, 1], [0, 1]])
    boxes = torch.rand(3, 4, generator=g) * torch.tensor([w, h, w, h])
    prompts, box = scale_prompts(points, labels, boxes, size=size, long_side=long_side, device=CPU)
    assert prompts is not None
    assert box is not None
    pts, lab = prompts
    np.testing.assert_array_equal(pts.numpy(), _apply_coords(points.numpy(), size, long_side))
    ref_box = _apply_coords(boxes.numpy().reshape(-1, 2, 2), size, long_side).reshape(-1, 4)
    np.testing.assert_array_equal(box.numpy(), ref_box)
    assert lab is labels
    assert scale_prompts(points, None, None, size=size, long_side=long_side, device=CPU) == (None, None)


def test_postprocess_masks_matches_upstream() -> None:
    low = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    size, s = (300, 451), 1024
    nh, nw = preprocess_shape(*size, s)
    # upstream `Sam.postprocess_masks`
    ref = F.interpolate(low, (s, s), mode="bilinear", align_corners=False)[..., :nh, :nw]
    ref = F.interpolate(ref, size, mode="bilinear", align_corners=False)
    torch.testing.assert_close(postprocess_masks(low, size, s), ref, rtol=0, atol=0)


def test_no_family_copies_prompt_frame() -> None:
    """Families call the shared helpers instead of re-implementing the prompt / mask frame."""
    root = Path(fastforks.__file__).parent
    copies = sorted(
        str(p.relative_to(root))
        for p in (root / "promptable_segmentation" / "models").rglob("*.py")
        if "device_tensor([nw / w, nh / h]" in p.read_text() or ")[..., :nh, :nw]" in p.read_text()
    )
    assert not copies, f"use `fastforks.shared.sam_prompt.scale_prompts` / `postprocess_masks`: {copies}"
