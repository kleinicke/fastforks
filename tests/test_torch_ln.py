"""`torch_ln` (fp16 LayerNorm, one warp a row) gives the same bits as `F.layer_norm`."""

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import torch_ln


@pytest.mark.gpu
@pytest.mark.parametrize("c", [4, 36, 256, 300, 768, 1024, 1280, 3076, 4096])
def test_layer_norm_bit_equal(c: int) -> None:
    try:
        torch_ln.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("torch_ln binary not built")
    rng = torch.Generator(device="cuda").manual_seed(c)
    w = torch.randn(c, device="cuda", generator=rng).half()
    b = torch.randn(c, device="cuda", generator=rng).half()
    for scale, shift in ((1.0, 0.0), (300.0, -100.0)):
        x = (torch.randn(2, 67, c, device="cuda", generator=rng) * scale + shift).half()
        assert torch_ln.supported(x, w, b)
        assert torch.equal(torch_ln.norm(x, w, b, 1e-6), F.layer_norm(x, (c,), w, b, 1e-6))


@pytest.mark.gpu
def test_norm_falls_back() -> None:
    x = torch.randn(5, 12, device="cuda").half()
    w, b = torch.ones(12, device="cuda").half(), torch.zeros(12, device="cuda").half()
    for args in ((x.float(), w.float(), b.float()), (x[:, :8], w[:8], b[:8]), (x, None, None), (x[:, 2:], w[2:], b[2:])):
        assert not torch_ln.supported(*args)
        assert torch.equal(torch_ln.norm(*args, 1e-5), F.layer_norm(args[0], args[0].shape[-1:], args[1], args[2], 1e-5))
