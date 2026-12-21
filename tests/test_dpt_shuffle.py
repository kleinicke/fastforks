"""Non-overlapping depth and SAM upsamplers share the DPT pixel-shuffle projection layout."""

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels.dpt_fused import shuffle_weights


@pytest.mark.parametrize("scale", [1, 2, 4])
@pytest.mark.parametrize("bias", [False, True])
def test_shuffle_weights_match_transposed_convolution(scale: int, *, bias: bool) -> None:
    layer = torch.nn.ConvTranspose2d(5, 3, scale, stride=scale, bias=bias)
    rows, offsets, s = shuffle_weights(layer, torch.device("cpu"))
    assert s == scale
    assert rows.is_contiguous()
    assert not rows.requires_grad
    assert rows.dtype == torch.float16
    assert (offsets is not None) == bias
    # Select one input channel per pixel so both orders are exact, even with repeated offsets.
    x = F.one_hot(torch.arange(42).view(2, 3, 7) % 5, 5).float()
    projected = F.linear(x, rows.float(), offsets.float() if offsets is not None else None)
    actual = projected.view(2, 3, 7, s, s, 3).permute(0, 5, 1, 3, 2, 4).reshape(2, 3, 3 * s, 7 * s)
    expected = layer.half().float()(x.permute(0, 3, 1, 2))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "options",
    [
        {"kernel_size": 3},
        {"stride": (2, 1)},
        {"padding": 1},
        {"output_padding": 1},
        {"dilation": 2},
        {"groups": 2},
    ],
)
def test_shuffle_rejects_other_geometry(options: dict) -> None:
    layer = torch.nn.ConvTranspose2d(4, 4, **({"kernel_size": 2, "stride": 2} | options))
    with pytest.raises(ValueError, match="kernel == stride"):
        shuffle_weights(layer, torch.device("cpu"))
