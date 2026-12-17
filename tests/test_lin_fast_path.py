"""`conv_ops.lin`: the direct-rows fast path gives the bits of the generic 1x1-conv route for every shape it takes."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu

_SHAPES = [(1, 64, 64), (197, 768, 768), (5, 104, 64), (4096, 96, 288), (33, 16, 8), (33, 8, 16), (7, 72, 104)]


@pytest.mark.parametrize(("m", "k", "n_out"), _SHAPES)
@pytest.mark.parametrize("res", [False, True])
@pytest.mark.parametrize("act", [0, 1, 3, 5])
def test_lin_equals_conv_route(  # noqa: PLR0913, PLR0917 - one shape per case
    m: int,
    k: int,
    n_out: int,
    res: bool,  # noqa: FBT001
    act: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastforks._optimize import conv_ops as C  # noqa: PLC0415

    monkeypatch.setattr(C, "_lin_timed", lambda _dev: False)  # the fused route (a timed host may pick cuBLAS)
    if res and act == 0 and m < C.LIN_MAX_ROWS and m * 2 * k * n_out >= C.LIN_MIN_WORK:
        pytest.skip("this shape takes the cuBLAS dispatch")
    g = torch.Generator("cuda").manual_seed(0)
    h = torch.half
    x = torch.randn(2, m, k, device="cuda", dtype=h, generator=g)
    w = torch.randn(n_out, k, 1, 1, device="cuda", dtype=h, generator=g).contiguous(memory_format=torch.channels_last)
    b = torch.randn(n_out, device="cuda", dtype=h, generator=g)
    r = torch.randn(2, m, n_out, device="cuda", dtype=h, generator=g) if res else None
    got = C.lin(x, w, b, r, act)
    rows = x.reshape(-1, k)
    rr = None if r is None else r.reshape(2 * m, -1).view(1, 2 * m, 1, -1).permute(0, 3, 1, 2)
    ref = C.conv_fused(rows.view(1, 2 * m, 1, k).permute(0, 3, 1, 2), w, b, rr, [0, 0], [1, 1], act)
    ref = ref.permute(0, 2, 3, 1).reshape(2, m, -1)
    assert got.shape == ref.shape
    assert torch.equal(got, ref)


@pytest.mark.parametrize(("m", "k", "n_out"), [(197, 768, 768), (4096, 96, 288)])
def test_timed_lin_matches_the_fused_route(m: int, k: int, n_out: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """A timed host (Jetson Orin) runs each shape on the faster of cuBLAS and the fused GEMM, chosen once per shape."""
    from fastforks._optimize import conv_ops as C  # noqa: PLC0415

    g = torch.Generator("cuda").manual_seed(0)
    x = torch.randn(2, m, k, device="cuda", dtype=torch.half, generator=g)
    w = torch.randn(n_out, k, 1, 1, device="cuda", dtype=torch.half, generator=g)
    w = (0.05 * w).contiguous(memory_format=torch.channels_last)
    b = torch.randn(n_out, device="cuda", dtype=torch.half, generator=g)
    monkeypatch.setattr(C, "_lin_timed", lambda _dev: False)
    want = C.lin(x, w, b, None, 1)
    monkeypatch.setattr(C, "_lin_timed", lambda _dev: True)
    monkeypatch.setattr(C, "_CHOICE", {})
    got = C.lin(x, w, b, None, 1)
    assert len(C._CHOICE) == 1
    torch.testing.assert_close(got, want, rtol=0, atol=0.01 * float(want.abs().max()))
    torch.testing.assert_close(C.lin(x, w, b, None, 1), got, rtol=0, atol=0)  # the cached choice
