"""Layout, arithmetic and lifetime contracts for shared vision transformer paths."""

import pytest
import torch
import torch.nn.functional as F

from fastforks.shared.patches import patch_rows, positioned_tokens


@pytest.mark.parametrize("channels_last", [False, True])
def test_patch_layout(*, channels_last: bool) -> None:
    x = torch.randn(2, 3, 42, 70)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    rows = patch_rows(x, 14)
    assert rows.is_contiguous()
    assert torch.equal(rows, F.unfold(x, 14, stride=14).transpose(1, 2).half())
    with pytest.raises(ValueError, match="complete"):
        patch_rows(x, 16)


@pytest.mark.parametrize("count", [0, 4])
@pytest.mark.parametrize("mixed", [False, True])
@torch.inference_mode()
def test_patch_positions(count: int, *, mixed: bool) -> None:
    patches = torch.randn(3, 15, 64).half()
    cls = torch.randn(1, 1, 64).half()
    pos = torch.randn(1, 16, 64, dtype=torch.float32 if mixed else torch.float16)
    regs = torch.randn(1, count, 64).half() if count else None
    ref = torch.cat((cls.expand(3, -1, -1), patches), 1) + pos
    if regs is not None:
        ref = torch.cat((ref[:, :1], regs.expand(3, -1, -1), ref[:, 1:]), 1)
    actual = positioned_tokens(patches, cls, pos, regs)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
