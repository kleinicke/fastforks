"""`topk_readout`: MatAnyone's top-30 softmax readout in one kernel, against `torch.topk` and float32 sums."""

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import topk_readout
from fastforks.matting.models.matanyone.model import affinity_readout, fused_readout


@pytest.fixture(autouse=True)
def _library() -> None:
    try:
        topk_readout.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("topk_readout binary not built")


@pytest.mark.gpu
@pytest.mark.parametrize("n", [30, 31, 2047, 2049, 9000, 65536, 65541])
def test_readout_equals_topk_and_softmax(n: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(n)
    values = torch.randn(n, 16, device="cuda", generator=g).half()
    rows = [torch.randn(40, n, device="cuda", generator=g) * 3 - 20]
    rows += [rows[0].sort(1).values, rows[0].sort(1, descending=True).values]  # every token enters the top, or none
    scores = torch.cat(rows).half()
    top, at = scores.float().topk(30, 1)
    want = (top.softmax(1)[..., None] * values.float()[at]).sum(1)
    padded = F.pad(scores, (0, -n % 8), value=1000.0)  # the padding is ignored
    got = topk_readout.readout(padded, values)
    # equal float16 scores at the 30th place are free to differ: compare the rows without
    clear = scores.float().topk(min(31, n), 1).values
    clear = clear[:, 29] > clear[:, 30] if n > 30 else torch.ones(len(scores), dtype=torch.bool, device="cuda")
    assert clear.sum() >= 1
    assert (got.float() - want)[clear].abs().max() < 2e-3


@pytest.mark.gpu
def test_equal_scores_take_the_first_tokens() -> None:
    n = 5000
    values = torch.arange(n, device="cuda").half()[:, None].expand(n, 2).contiguous()
    scores = torch.zeros(3, n, device="cuda").half()
    scores[1, 1000:] = 1
    scores[2, 4000] = 20
    got = topk_readout.readout(scores, values)
    assert got[:, 0].tolist() == [14.5, 1014.5, 4000.0]


@pytest.mark.gpu
def test_readout_rejects() -> None:
    values = torch.zeros(64, 8, device="cuda").half()
    for scores, v in (
        (torch.zeros(2, 72, device="cuda").half(), values),  # more than the padding
        (torch.zeros(2, 64, device="cuda"), values),  # float32
        (torch.zeros(2, 24, device="cuda").half(), values[:24]),  # fewer than 30 tokens
        (torch.zeros(2, 64, device="cuda").half(), values[:, :7].contiguous()),
        (torch.zeros(2, 64).half(), values),
    ):
        with pytest.raises(ValueError, match="topk_readout"):
            topk_readout.readout(scores, v)


@pytest.mark.gpu
def test_fused_readout_is_closer_to_float32_than_upstreams_steps() -> None:
    """Keys with a large common part, as the network's: the similarity's terms cancel, float16 steps round each."""
    g = torch.Generator(device="cuda").manual_seed(0)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=g)

    base = rand(1, 64, 1) * 2
    mk, ms, v = base + rand(1, 64, 3 * 45 * 60 + 1) * 0.5, 1 + rand(1, 1, 3 * 45 * 60 + 1).square(), rand(1, 32, 8101)
    qk, qe = base[..., None] + rand(1, 64, 45, 60) * 0.5, rand(1, 64, 45, 60).sigmoid()
    half = [t.half() for t in (qk, qe, mk, ms, v)]
    want = affinity_readout(*(t.float() for t in half), 30)
    steps, fused = affinity_readout(*half, 30), fused_readout(*half)
    assert fused.shape == want.shape
    error, upstream = ((x.float() - want).abs().mean() for x in (fused, steps))
    assert error < upstream / 2, (error, upstream)
