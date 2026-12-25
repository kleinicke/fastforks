"""`gmflow_match`: the matching in one pass against the float64 softmax expectation of the same float16 features."""

import pytest
import torch

from fastforks.kernels.gmflow_match import expected_match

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
