"""SegNeXt: the BatchNorm / layer-scale fold leaves plain constants behind; kernels graphs at the ADE20K test size."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from fastforks import segmentation
from fastforks._core.errors import WeightsError
from fastforks.kernels import group_silu, nmf
from fastforks.segmentation.models.segnext.model import _hamburger
from fastforks.segmentation.models.segnext.net import Hamburger, build
from fastforks.shared import mscan
from fastforks.shared.mscan import fold


def test_fold_leaves_no_buffer_that_requires_grad() -> None:
    """`res_scale` is computed from Parameters: kept attached it requires grad, and torch.export warns about (and
    detaches) such an attribute, which failed test_module_compile_export (warnings are errors there)."""
    net = build("mscan-t").eval()
    fold(net)
    grads = [name for name, b in net.named_buffers() if b.requires_grad]
    assert not grads, grads[:3]
    scales = [m.res_scale for m in net.modules() if getattr(m, "res_scale", None) is not None]
    assert scales
    assert not any(s.requires_grad for s in scales)
    with torch.inference_mode():
        assert net(torch.rand(1, 3, 64, 64)).isfinite().all()


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_kernels_graph_at_the_test_size() -> None:
    """A 1024 x 2048 image (network input 512 x 1024, launch-bound) replays a graph: 1/8 logits == eager."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        m = segmentation.load("segnext-mscan-t-ade20k", mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"segnext-mscan-t-ade20k weights not available: {e}")
    r: Any = m._runner
    g = r._graphs
    gen = torch.Generator("cuda").manual_seed(0)
    x, y = (torch.rand(1, 3, 1024, 2048, device="cuda", generator=gen) for _ in range(2))
    with torch.inference_mode():
        pixels, g.pixels = g.pixels, 0
        eager = [r._scores(x)[0], r._scores(y)[0]]
        g.pixels = pixels
        r._scores(x)  # first call: eager
        assert not g.cache.graphs
        first = r._scores(x)[0]  # second: captures
        assert len(g.cache.graphs) == 1
        second = r._scores(y)[0]  # replay
    torch.testing.assert_close(first, eager[0], rtol=0, atol=0)
    torch.testing.assert_close(second, eager[1], rtol=0, atol=0)
    assert first.data_ptr() != second.data_ptr()
    m.release_graphs()
    assert not g.cache.graphs


@pytest.mark.gpu
@pytest.mark.parametrize("d", [256, 512, 1024])
@pytest.mark.parametrize("n", [1, 77, 4100])
def test_kernel_nmf_rank_16_matches_float64(n: int, d: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    x = (3 * torch.rand(n, d, device="cuda") * (torch.rand(n, d, device="cuda") > 0.4)).half()
    bases = F.normalize(torch.rand(d, 16, device="cuda"), dim=0)
    want_c, want_b = mscan.nmf(x.double()[None], bases.double()[None])
    want = (want_c @ want_b.mT)[0]
    coef, b = nmf.factorise16(x, bases, mscan.NMF_STEPS)
    error = (coef.double() @ b.double().T - want).norm() / want.norm()
    assert error < 5e-4, float(error)


@pytest.mark.gpu
@pytest.mark.parametrize("fits", [True, False])
def test_kernel_hamburger_matches_modules(fits: bool, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: FBT001
    """A batch of two, of an odd size; also without the kernel (Turing, 1024 channels)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if not fits:
        monkeypatch.setattr(nmf, "fits16", lambda _: False)
    group_silu.load(torch.device("cuda"))
    torch.manual_seed(0)
    ham = Hamburger(512).cuda().eval()
    x = torch.rand(2, 512, 9, 13, device="cuda")
    with torch.inference_mode():
        want = ham(x)
        ham.ham_in.half(), ham.ham_out.conv.half()
        got = _hamburger(ham, x.half().contiguous(memory_format=torch.channels_last))
    torch.testing.assert_close(got.float(), want, rtol=0, atol=1e-2)
