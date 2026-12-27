"""GMFlow's kernels against plain operations: the matching against the float64 softmax expectation of the same float16
features, the residual sum with its LayerNorm, and the motion encoder's convolution of a float32 flow in float16."""

import pytest
import torch

from fastforks.flow.models.gmflow.net.reg_refine import BasicMotionEncoder
from fastforks.kernels.gmflow import add_layer_norm
from fastforks.kernels.gmflow_match import expected_match
from fastforks.shared.cnn_kernels.raft import prepare_motion

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize(
    ("b", "n", "m", "sharp"),  # sharp: up to scores of 700, one key takes all
    [(1, 300, 517, 1), (2, 128, 128, 3), (1, 1, 5, 1), (1, 1000, 2100, 4), (2, 257, 129, 2), (1, 65, 64, 8)],
)
@torch.inference_mode()
def test_expected_match(b: int, n: int, m: int, sharp: float) -> None:
    torch.manual_seed(n + m)
    q, k = (torch.randn(b, tokens, 128, device="cuda").mul_(sharp).half() for tokens in (n, m))
    v = torch.rand(b, m, 2, device="cuda") * 240
    want = torch.softmax(q.double() @ k.double().transpose(1, 2) / 128**0.5, -1) @ v.double()
    products = torch.softmax(q.float() @ k.float().transpose(1, 2) / 128**0.5, -1) @ v  # the same steps, stored
    error = (products - want).abs().max().item()
    assert (expected_match(q, k, v) - want).abs().max().item() <= max(2 * error, 2e-4)


@pytest.mark.parametrize(("b", "n", "c"), [(1, 35, 128), (3, 77, 192), (2, 5, 8), (4, 33, 40)])
@torch.inference_mode()
def test_add_layer_norm(b: int, n: int, c: int) -> None:
    """In two parts and in another token order; the fp16 copy is the rounded sum."""
    torch.manual_seed(n)
    norm = torch.nn.LayerNorm(c).cuda()
    norm.weight.copy_(torch.randn(c))
    norm.bias.copy_(torch.randn(c))
    source, update = torch.randn(b, n, c, device="cuda") * 20, torch.randn(b, n, c, device="cuda").mul_(5).half()
    out, low = torch.full_like(source, torch.nan), torch.full_like(update, torch.nan)
    order = torch.randperm(n, device="cuda")
    rows, first = update.view(-1, c), b * n // 3
    for start, part in ((0, rows[:first]), (first, rows[first:])):
        if part.data_ptr() % 16 == 0:
            add_layer_norm(source, part, norm, out, low, first=start, order=order.int())
    want = source + norm(update.float())
    torch.testing.assert_close(out[:, order], want, rtol=2e-6, atol=2e-5)
    assert torch.equal(low, out.half())
    with pytest.raises(ValueError, match="add_layer_norm"):
        add_layer_norm(source, rows, norm, out, low, first=1)


@torch.inference_mode()
def test_motion_encoder_keeps_the_flow() -> None:
    """Flows of hundreds of pixels that differ by less than an fp16 step (1/4 px there)."""
    torch.manual_seed(0)
    encoder = BasicMotionEncoder(corr_channels=81).cuda()
    encoder.convf1.weight -= encoder.convf1.weight.mean((2, 3), keepdim=True)  # only the differences matter
    flow = 300 + 0.1 * torch.randn(2, 2, 17, 23, device="cuda")
    corr = torch.randn(2, 81, 17, 23, device="cuda").to(torch.float16, memory_format=torch.channels_last)
    want = encoder(flow, corr.float())[:, :-2]
    prepare_motion(encoder)
    error = (encoder(flow, corr)[:, :-2] - want).abs().max()
    assert error < 0.01 * want.abs().max()
