"""MoGe kernels-mode host helpers: the NHWC replicate pad, the neck's view-plane uv tables."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.depth.models.moge.model import _pad, uv_tables, view_plane_uv


@pytest.mark.parametrize("shape", [(1, 5, 7, 3), (2, 1, 6, 4), (1, 6, 1, 4), (1, 1, 1, 2), (1, 2, 2, 8)])
@pytest.mark.parametrize("relu", [True, False])
def test_pad_matches_replicate(shape: tuple[int, int, int, int], *, relu: bool) -> None:
    x = torch.randn(shape).half()
    ref = F.pad((x.clamp_min(0) if relu else x).permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate").permute(0, 2, 3, 1)
    assert torch.equal(_pad(x, relu=relu), ref)


def test_uv_tables_are_the_necks_uv_conv() -> None:
    """Level i: the 1x1 conv of the view plane at (rows, cols) << i, fp16 NHWC per item, fresh per call."""
    torch.manual_seed(0)
    rows, cols, a, b = 5, 7, 1.49, 2
    convs = [(torch.randn(8, 2), torch.randn(8)) for _ in range(3)]
    got = uv_tables(convs, (rows, cols), a, b, torch.device("cpu"))
    for i, ((w, bias), t) in enumerate(zip(convs, got, strict=True)):
        uv = view_plane_uv(cols << i, rows << i, a, "cpu")
        want = F.conv2d(uv.permute(2, 0, 1)[None], w[:, :, None, None], bias).permute(0, 2, 3, 1).half()
        torch.testing.assert_close(t, want.expand(b, -1, -1, -1), rtol=1e-3, atol=1e-3)  # fp32 order: <= 1 fp16 ulp
    again = uv_tables(convs, (rows, cols), a, b, torch.device("cpu"))
    assert all(x.data_ptr() != y.data_ptr() for x, y in zip(got, again, strict=True))  # the neck writes into them
