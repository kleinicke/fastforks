"""`lightglue_ops`: LightGlue's packed float16 matcher steps, bit-equal to the PyTorch ops they replace."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import lightglue_ops
from fastforks.shared.lightglue.net.lightglue import rotate_half


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [0, 1, 37, 4099])
@torch.inference_mode()
def test_qkv_rope_bits(tokens: int) -> None:
    heads = 4
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    qkv = torch.randn(tokens, heads * 192, device="cuda", generator=gen) * 3
    bias = torch.randn(heads * 192, device="cuda", generator=gen)
    proj = torch.randn(tokens, 32, device="cuda", generator=gen) * 5
    cos, sin = (f(proj).repeat_interleave(2, -1)[:, None] for f in (torch.cos, torch.sin))
    q, k, v = lightglue_ops.qkv_rope(qkv, bias, cos, sin, heads)
    view = (qkv + bias).view(tokens, heads, 64, 3)
    qk = view[..., :2].movedim(-1, 0).contiguous()
    rq, rk = (qk * cos + rotate_half(qk) * sin).half()
    for got, want in ((q, rq), (k, rk), (v, view[..., 2].half())):
        assert got.shape == (tokens, heads, 64)
        assert torch.equal(got, want)


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [0, 1, 37, 4099])
@torch.inference_mode()
def test_ln_gelu_bits(tokens: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    h = torch.randn(tokens, 512, device="cuda", generator=gen) * 4 + 1
    h_bias, weight, bias = torch.randn(3, 512, device="cuda", generator=gen).unbind()
    got = lightglue_ops.ln_gelu(h, h_bias, weight, bias, 1e-5)
    assert torch.equal(got, F.gelu(F.layer_norm(h + h_bias, (512,), weight, bias, 1e-5)).half())


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [0, 1, 37, 4099])
@torch.inference_mode()
def test_residual_bits(tokens: int) -> None:
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x, y = torch.randn(2, tokens, 256, device="cuda", generator=gen).unbind()
    x = x.contiguous()
    y_bias = torch.randn(256, device="cuda", generator=gen)
    shadow = torch.randn(tokens, 512, device="cuda", generator=gen).half()
    message = shadow[:, 256:].clone()
    want = x + (y + y_bias)
    lightglue_ops.residual(x, y.contiguous(), y_bias, shadow)
    assert torch.equal(x, want)
    assert torch.equal(shadow[:, :256], want.half())
    assert torch.equal(shadow[:, 256:], message)  # the message half is untouched


def test_rejects_other_layouts() -> None:
    x = torch.zeros(4, 256)
    with pytest.raises(ValueError, match="qkv_rope"):
        lightglue_ops.qkv_rope(torch.zeros(4, 768), torch.zeros(768), torch.zeros(4, 64), torch.zeros(4, 64), 4)  # CPU
    with pytest.raises(ValueError, match="ln_gelu"):
        lightglue_ops.ln_gelu(torch.zeros(4, 256), *torch.zeros(3, 256), 1e-5)  # width
    with pytest.raises(ValueError, match="residual"):
        lightglue_ops.residual(x, x, torch.zeros(256), torch.zeros(4, 512, dtype=torch.float16))  # CPU
