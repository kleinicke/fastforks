"""Weight-free checks of the SAM 3 detector's PyTorch modules."""

from __future__ import annotations

import torch

from fastforks.promptable_segmentation.models.sam3.net import sam3


def test_float16_box_bias_is_the_rounded_float32_bias():
    torch.manual_seed(0)
    decoder = sam3.DetrDecoder(depth=1, queries=5)
    ref = torch.rand(2, 5, 4) * 0.5 + 0.25  # cxcywh inside the image
    with torch.inference_mode():
        want = decoder.rpb(ref, 6, 7)
        decoder.layers[0].vision_cross_attn.half()  # as `half_parts`: the bias MLPs stay float32
        got = decoder.rpb(ref, 6, 7)
    assert want.dtype == torch.float32
    assert got.dtype == torch.float16
    assert torch.equal(got, want.half())
