"""`convnext_trunk.stem_weights`: the fused stem's `[48, K]` operand is row-major whatever the conv weight's layout."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from fastforks.shared.convnext_trunk import stem_weights


@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last])
def test_stem_weights_row_major(memory_format: torch.memory_format) -> None:
    conv = nn.Conv2d(3, 96, 4, stride=4).to(memory_format=memory_format)
    w = stem_weights(conv, torch.device("cpu"))
    assert w.is_contiguous()  # the kernel reads it as row-major; a channels-last weight reshapes to a transposed view
    assert torch.equal(w, conv.weight.detach().permute(2, 3, 1, 0).reshape(48, 96).half())


def test_stem_weights_rejects_other_stems() -> None:
    with pytest.raises(ValueError, match="even K"):
        stem_weights(nn.Conv2d(3, 95, 4, stride=4), torch.device("cpu"))
