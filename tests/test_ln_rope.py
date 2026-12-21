"""`ln_rope`: 64-wide fp16 LayerNorm and FlexGlue's fused qkv split + q / k LayerNorm + rotary, bit-equal to PyTorch."""

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import ln_rope
from fastforks.matching.models.flexglue.net.flexglue import apply_rotary


def _require() -> None:
    try:
        ln_rope.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("ln_rope binary not built")


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 7, 4097])
def test_layer_norm_bit_equal(rows: int) -> None:
    _require()
    g = torch.Generator(device="cuda").manual_seed(rows)
    w, b = (torch.randn(64, device="cuda", generator=g).half() for _ in range(2))
    for scale, shift in ((1.0, 0.0), (300.0, -100.0)):
        x = (torch.randn(rows, 64, device="cuda", generator=g) * scale + shift).half()
        assert torch.equal(ln_rope.layer_norm(x, w, b, 1e-5), F.layer_norm(x, (64,), w, b, 1e-5))


@pytest.mark.gpu
@pytest.mark.parametrize(("n", "heads"), [(1, 8), (37, 8), (2048, 4)])
def test_qkv_ln_rope_bit_equal(n: int, heads: int) -> None:
    _require()
    g = torch.Generator(device="cuda").manual_seed(n)
    qkv = (torch.randn(1, n, heads * 192, device="cuda", generator=g) * 3).half()
    norms = [tuple(torch.randn(64, device="cuda", generator=g).half() for _ in range(2)) for _ in range(2)]
    angle = torch.randn(1, 1, n, 32, device="cuda", generator=g) * 3
    enc = torch.stack([angle.cos(), angle.sin()]).repeat_interleave(2, -1).half()  # [2, B, 1, N, 64] as the model's
    q, k, v = qkv.unflatten(-1, (heads, -1, 3)).unbind(-1)
    rope = enc.transpose(-3, -2)
    want = [
        apply_rotary(rope, F.layer_norm(t.contiguous(), (64,), *w, 1e-5)) for t, w in ((q, norms[0]), (k, norms[1]))
    ]
    got = ln_rope.qkv_ln_rope(qkv, heads, q_norm=norms[0], k_norm=norms[1], enc=enc, eps=1e-5)
    assert torch.equal(got[0], want[0])
    assert torch.equal(got[1], want[1])
    assert torch.equal(got[2], v.contiguous())


@pytest.mark.gpu
def test_rejects_unsupported() -> None:
    x = torch.randn(4, 64, device="cuda").half()
    w = torch.ones(64, device="cuda").half()
    with pytest.raises(ValueError, match="64"):
        ln_rope.layer_norm(x[:, :32], w[:32], w[:32], 1e-5)
    with pytest.raises(ValueError, match="shapes"):
        ln_rope.qkv_ln_rope(
            torch.zeros(1, 4, 190, device="cuda").half(),
            1,
            q_norm=(w, w),
            k_norm=(w, w),
            enc=torch.zeros(2, 1, 4, 64, device="cuda").half(),
            eps=1e-5,
        )
