"""ReCoVEr kernels: the motion pack keeps the border tile and flow strides."""

import types

import pytest
import torch

from fastforks.flow.models.recover import model as recover
from fastforks.kernels import dpt_fused, recover_motion


@pytest.mark.gpu
@pytest.mark.parametrize(("height", "width"), [(5, 5), (9, 13)])
def test_recover_motion_pack(height: int, width: int) -> None:

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.float16, device="cuda")

    motion = sample(2, 126, height, width)
    tile = sample(1, 126, 5, 5)
    flow = sample(2, 4, height, width * 2)[:, ::2, :, 1::2]
    rows = [0, 1, *([2] * (height - 4)), 3, 4]
    cols = [0, 1, *([2] * (width - 4)), 3, 4]
    expected = torch.cat(((motion + tile[:, :, rows][:, :, :, cols]).relu(), flow), dim=1)
    actual = recover_motion.pack(motion, tile, flow)
    assert actual.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(("height", "width"), [(8, 16), (47, 156)])
def test_mask_projection_any_grid(height: int, width: int) -> None:
    """The mask GEMM matches the conv head on an aligned grid and an odd one (375 x 1242 -> 47 x 156: N % 8 == 4)."""
    g = torch.Generator(device="cuda").manual_seed(0)
    head = torch.nn.Sequential(torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv2d(64, 72, 1))
    head = head.cuda().half().to(memory_format=torch.channels_last)  # the model's layout (`ReCoVEr.layout`)
    recover._FUSED[:] = [dpt_fused.load(torch.device("cuda"))]
    w, b = head[2].weight.detach()[:, :, 0, 0], head[2].bias.detach()
    net = types.SimpleNamespace(upsample_weight=head, mask_weight=(0.25 * w).contiguous())
    net.mask_bias = (0.25 * b.float())[:, None]
    x = torch.randn(2, 32, height, width, device="cuda", generator=g).half().to(memory_format=torch.channels_last)
    with torch.inference_mode():
        actual = recover._mask(net, x)
        expected = 0.25 * head(x).float()
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
