"""`gmflow_match`: the one-pass float32 global matching equals the float64 softmax expectation as closely as the
chunked GEMM + `expectation2` path (it is not bit-equal: other summation order, online softmax), for ragged row and
key counts, batches and peaky scores."""

import pytest
import torch

from fastforks.flow.models.gmflow import model as gm
from fastforks.kernels import gmflow_match

pytestmark = pytest.mark.gpu


def _reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q, k, v = q.double(), k.double(), v.double()
    return torch.softmax(q @ k.transpose(1, 2) / q.shape[-1] ** 0.5, -1) @ v


@pytest.mark.parametrize(
    ("b", "n", "m", "sharp"),
    [(1, 300, 517, 1.0), (2, 128, 128, 3.0), (1, 1, 5, 1.0), (1, 1000, 2100, 4.0), (2, 257, 129, 2.0)],
)
@torch.inference_mode()
def test_fused_match_matches_float64(monkeypatch: pytest.MonkeyPatch, b: int, n: int, m: int, sharp: float) -> None:
    if gmflow_match.load(torch.device("cuda")) is None:
        pytest.skip("no gmflow_match binary")
    torch.manual_seed(n + m)
    q = torch.randn(b, n, 128, device="cuda") * sharp
    k = torch.randn(b, m, 128, device="cuda") * sharp
    v = torch.rand(b, m, 2, device="cuda") * 240
    expected = _reference(q, k, v)
    monkeypatch.setattr(gm, "FUSED_MATCH", False)
    chunked = (gm._chunked(q, k, v, fused_expectation=True).double() - expected).abs().max().item()
    monkeypatch.setattr(gm, "FUSED_MATCH", True)
    fused = (gm._chunked(q.transpose(1, 2).contiguous().transpose(1, 2), k, v).double() - expected).abs().max().item()
    assert fused <= max(2 * chunked, 2e-4), (fused, chunked)
