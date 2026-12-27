"""Grounding DINO's kernels against plain PyTorch: the two attentions between image and text, the encoder's sampling."""

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import gdino

pytestmark = pytest.mark.gpu


def _half(*shape: int) -> torch.Tensor:
    return torch.randn(shape, device="cuda").half()


@pytest.mark.parametrize(("rows", "cols", "pad"), [(1, 8, 0), (70, 8, 3), (5000, 24, 5), (2111, 256, 0)])
def test_fusion_matches_torch(rows: int, cols: int, pad: int) -> None:
    """Softmax over the text (padded columns get none) and over the image tokens, in one pass over the logits."""
    torch.manual_seed(0)
    heads, d = 4, gdino.WIDTH
    s = (torch.randn(rows, heads * cols, device="cuda") * 4).half()
    if pad:
        s.view(rows, heads, cols)[..., -pad:] = -65504
    x, pos, values, bias = _half(rows, d), _half(rows, d), _half(heads * cols, d), _half(d)
    y, moved, means = gdino.fusion(s, x, pos, values, bias, heads)
    logits = s.double().view(rows, heads, cols)
    want = (
        x.double()
        + bias.double()
        + torch.einsum("rht,htd->rd", logits.softmax(-1), values.double().view(heads, cols, d))
    )
    torch.testing.assert_close(y.double(), want, rtol=1e-3, atol=4e-3)
    torch.testing.assert_close(moved.double(), want + pos.double(), rtol=1e-3, atol=4e-3)
    attended = torch.einsum("rht,rd->htd", logits.softmax(0), x.double())
    real = cols - pad
    got = means.double().view(heads, cols, d)
    torch.testing.assert_close(got[:, :real], attended[:, :real], rtol=1e-3, atol=2e-3)


def test_fusion_checks_its_inputs() -> None:
    x, values, bias = _half(16, 256), _half(32, 256), _half(256)
    with pytest.raises(ValueError, match="multiple of 8"):
        gdino.fusion(_half(16, 36), x, x, values, bias, 4)
    with pytest.raises(ValueError, match="pos must be"):
        gdino.fusion(_half(16, 32), x, x.float(), values, bias, 4)


@pytest.mark.parametrize("shapes", [[(1, 1)], [(5, 7), (3, 4)], [(33, 42), (17, 21), (9, 11), (5, 6)]])
def test_deform_matches_grid_sample(shapes: list[tuple[int, int]]) -> None:
    """The tokens read around their own places in every level, also outside the maps (zeros)."""
    torch.manual_seed(0)
    heads, levels, points = 8, len(shapes), 4
    n = sum(h * w for h, w in shapes)
    value, offsets, logits = (
        _half(n, heads, 32),
        _half(n, heads * levels * points * 2) * 2,
        _half(n, heads * levels * points),
    )
    starts = [sum(h * w for h, w in shapes[:i]) for i in range(levels)]
    sizes = torch.tensor([(*s, i) for s, i in zip(shapes, starts, strict=True)], dtype=torch.int32, device="cuda")
    got = gdino.deform(value, offsets, logits, shapes, sizes)

    rows, columns = (
        torch.cat([((torch.arange(h * w) // w, torch.arange(h * w) % w)[k] + 0.5) / (h, w)[k] for h, w in shapes])
        for k in range(2)
    )
    centres = torch.stack((columns, rows), -1).cuda()
    offsets = offsets.float().view(n, heads, levels, points, 2)
    weights = logits.float().view(n, heads, -1).softmax(-1).view(n, heads, levels, points)
    want = torch.zeros(n, heads, 32, device="cuda")
    for i, ((h, w), start) in enumerate(zip(shapes, starts, strict=True)):
        grid = 2 * (centres[:, None, None] + offsets[:, :, i] / torch.tensor([w, h], device="cuda")) - 1
        level = value[start : start + h * w].float().permute(1, 2, 0).reshape(heads, 32, h, w)
        read = F.grid_sample(level, grid.transpose(0, 1), align_corners=False)
        want += (read.permute(2, 0, 1, 3) * weights[:, :, None, i]).sum(-1)
    torch.testing.assert_close(got.float().view(n, heads, 32), want, rtol=1e-3, atol=5e-3)
