"""vit_gemm: the fused epilogues agree with torch (bias + residual in place, SwiGLU, GEGLU, GELU); SD2 packing.

The packing test runs on the CPU: the packed block's modules must still compute the original function.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import vit_gemm
from fastforks.shared.sd2.net.fast import _pack
from fastforks.shared.sd2.net.unet import BasicTransformerBlock


def _gemm() -> vit_gemm.VitGemm:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        return vit_gemm.load(torch.device("cuda"))
    except KernelUnavailableError as e:
        pytest.skip(str(e))


def _close(y: torch.Tensor, want: torch.Tensor) -> None:
    torch.testing.assert_close(y.float(), want, rtol=0, atol=0.01 * float(want.abs().max()))


@pytest.mark.gpu
@pytest.mark.parametrize("m", [77, 1000])
def test_bias_residual_in_place(m: int) -> None:
    g = _gemm()
    gen = torch.Generator("cuda").manual_seed(m)
    x, w = (torch.randn(s, device="cuda", generator=gen).half() for s in ((1, m, 320), (320, 320)))
    b, res = torch.randn(320, device="cuda", generator=gen).half(), torch.randn(1, m, 320, device="cuda").half()
    want = x.float() @ w.float().T + b.float() + res.float()
    _close(g.gemm(x, w, b, res=res, out=res), want)


@pytest.mark.gpu
def test_gelu_epilogue() -> None:
    g = _gemm()
    gen = torch.Generator("cuda").manual_seed(2)
    x = torch.randn(1, 333, 256, device="cuda", generator=gen).half()
    w = (torch.randn(1024, 256, device="cuda", generator=gen) / 8).half()
    b = torch.randn(1024, device="cuda", generator=gen).half()
    _close(g.gemm(x, w, b, gelu=True), F.gelu(x.float() @ w.float().T + b.float()))


@pytest.mark.gpu
@pytest.mark.parametrize("act", ["swiglu", "geglu"])
def test_glu_epilogues(act: str) -> None:
    g = _gemm()
    gen = torch.Generator("cuda").manual_seed(1)
    x = torch.randn(1, 333, 320, device="cuda", generator=gen).half()
    w = (torch.randn(2 * 640, 320, device="cuda", generator=gen) / 8).half()  # [gate; up]
    b = torch.randn(2 * 640, device="cuda", generator=gen).half()
    gate, up = (x.float() @ w.float().T + b.float()).chunk(2, -1)
    want = (F.silu(gate) if act == "swiglu" else F.gelu(gate)) * up
    y = g.gemm(x, vit_gemm.swiglu_rows(w), vit_gemm.swiglu_rows(b), **{act: True})
    assert y.shape == (1, 333, 640)
    _close(y, want)


def test_sd2_packing_keeps_the_block_function() -> None:
    torch.manual_seed(0)
    blk = BasicTransformerBlock(64, 2, 32).eval()
    x, ctx = torch.randn(2, 10, 64), torch.randn(2, 7, 32)
    with torch.no_grad():
        want = blk(x, ctx)
        qkv = _pack(blk)
        assert _pack(blk) is qkv  # once
        a = blk.attn1
        assert all(lin.weight.untyped_storage().data_ptr() == qkv.data_ptr() for lin in (a.to_q, a.to_k, a.to_v))
        torch.testing.assert_close(blk(x, ctx), want)
