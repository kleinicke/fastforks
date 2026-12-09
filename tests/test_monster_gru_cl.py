"""RT-MonSter++ ConvGRU: the channels-last buffer path equals the torch.cat route bit for bit."""

import pytest
import torch

from fastforks.stereo.models.rt_monster_plusplus.net.update import ConvGRU


@pytest.mark.gpu
def test_convgru_cl_matches_cat():
    torch.manual_seed(0)
    g = ConvGRU(16, 24).cuda().half().to(memory_format=torch.channels_last)
    h = torch.randn(1, 16, 20, 30, device="cuda", dtype=torch.half).contiguous(memory_format=torch.channels_last)
    cz, cr, cq = (torch.randn_like(h) for _ in range(3))
    xs = [
        torch.randn(1, 8, 20, 30, device="cuda", dtype=torch.half),
        torch.randn(1, 16, 20, 30, device="cuda", dtype=torch.half),
    ]
    with torch.no_grad():
        fast = g(h, cz, cr, cq, *xs)
        x = torch.cat(xs, 1)
        z = torch.sigmoid(g.convz(torch.cat([h, x], 1)) + cz)
        r = torch.sigmoid(g.convr(torch.cat([h, x], 1)) + cr)
        q = torch.tanh(g.convq(torch.cat([r * h, x], 1)) + cq)
        ref = (1 - z) * h + z * q
    assert torch.equal(fast, ref)
