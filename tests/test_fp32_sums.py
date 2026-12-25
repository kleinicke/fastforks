"""Cards that run fp16 tensor-core math with fp32 sums at full rate (all but GeForce) get fp32 sums everywhere.

fp16 sums gain no speed there; they put 54 models outside their golden bounds on an L4 (`tapnext-pp`: 1.6 px mean).
`FASTFORKS_ACC` selects either path on any card.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate
from fastforks._core.kernels import half_rate_fp32_acc
from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc, dpt_fused, vit_gemm
from fastforks.kernels._gemm import tile

if TYPE_CHECKING:
    from collections.abc import Callable

M, K, N = 4096, 1024, 256
H, W = 64, 64


def _cublas(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    with fp16_accumulate():
        return F.linear(x, w)


def _cudnn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    y = cudnn_hacc.conv_half_acc(_map(x), _map(w, 1, 1), None, (0, 0), (1, 1))
    return y.permute(0, 2, 3, 1).reshape(M, N)


def _map(x: torch.Tensor, h: int = H, w: int = W) -> torch.Tensor:
    return x.view(-1, h, w, x.shape[-1]).permute(0, 3, 1, 2)


def _dpt_conv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return dpt_fused.DptFused(x.device).conv(x.view(1, H, W, K), w.view(N, 1, 1, K)).view(M, N)


OPS: dict[str, Callable[..., torch.Tensor]] = {
    "cublas": _cublas,
    "cudnn_hacc": _cudnn,
    "dpt_fused.conv": _dpt_conv,
    "dpt_fused.gemm": lambda x, w: dpt_fused.DptFused(x.device).gemm(x, w),
    "fvm_conv": lambda x, w: conv_ops.lin(x, w.view(N, K, 1, 1).contiguous(memory_format=torch.channels_last), None),
    "vit_gemm": lambda x, w: vit_gemm.VitGemm(x.device).gemm(x, w),
}


@pytest.mark.gpu
@pytest.mark.parametrize("op", OPS)
def test_sums_follow_the_card(op: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """fp32 sums end one rounding away from the float32 product; `Fp16Steps` stays near them, plain fp16 sums drift."""
    g = torch.Generator("cuda").manual_seed(0)
    x, w = (torch.rand(n, K, device="cuda", generator=g).half() for n in (M, N))
    want = F.linear(x.float(), w.float())
    err = {}
    monkeypatch.setattr(cudnn_hacc, "fits_fused", lambda *_: False)  # cuDNN's own sums
    ours = op not in {"cublas", "cudnn_hacc"}
    both = ours or half_rate_fp32_acc(x.device)  # NVIDIA's libraries take fp16 sums on GeForce only
    for acc in ("fp16", "fp32") if both else ("fp32",):
        monkeypatch.setenv("FASTFORKS_ACC", acc)
        tile.cache_clear()
        monkeypatch.setattr(cudnn_hacc, "_FP32", {})
        monkeypatch.setattr(cudnn_hacc, "_instance", functools.cache(cudnn_hacc.CudnnHalfConv))  # no cached plans
        err[acc] = (OPS[op](x, w).float() - want).abs().mean().item()
    tile.cache_clear()
    rounding = (want.half().float() - want).abs().mean().item()
    assert err["fp32"] < (1.1 if ours else 1.3) * rounding, err  # cuBLAS on an L4: 1.2
    if ours:  # 1.48 on an RTX 5060 Ti; the instruction itself is less exact on older cards: 1.76 (L4), 1.78 (A100)
        older = torch.cuda.get_device_capability()[0] < 10
        assert err["fp16"] < (1.9 if older else 1.6) * rounding, err
    elif "fp16" in err:
        assert err["fp16"] > 2 * rounding, err


def test_fp16_accumulate_flag_follows_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """`fp16_accumulate` sets cuBLAS's flag on GeForce only."""
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    mm = torch.backends.cuda.matmul
    before = mm.allow_fp16_accumulation
    for name, want in (("NVIDIA GeForce RTX 4090", True), ("NVIDIA L4", False)):
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d=None, name=name: name)
        with fp16_accumulate():
            assert mm.allow_fp16_accumulation is want
        assert mm.allow_fp16_accumulation == before


@pytest.mark.gpu
def test_first_convs_sum_in_fp32() -> None:
    """Ramps and constants, as in the motion bases FlowSeek reads: their products cancel, and fp16 sums keep little."""
    v, u = torch.meshgrid(*(torch.linspace(-0.5, 0.5, n, device="cuda") for n in (H, W)), indexing="ij")
    x = torch.stack([u, v, u * v, u * u, v * v, torch.ones_like(u), -torch.ones_like(u), 1 - u] * 2)[None].half()
    x = x.contiguous(memory_format=torch.channels_last)
    g = torch.Generator("cuda").manual_seed(0)
    w = torch.randn(64, 16, 7, 7, device="cuda", generator=g)
    w = (8 * (w - w.mean(dim=(2, 3), keepdim=True))).half().contiguous(memory_format=torch.channels_last)
    want = F.conv2d(x.float(), w.float(), None, 2, 3)[:, :, 2:-2, 2:-2]
    ours = conv_ops.conv_fused(x, w, None, None, (3, 3), (2, 2), 0)[:, :, 2:-2, 2:-2]
    torchs = F.conv2d(x, w, None, 2, 3)[:, :, 2:-2, 2:-2]
    err = [(y.float() - want).mean(dim=(2, 3)).abs().mean().item() for y in (ours, torchs)]
    assert err[0] < 1.2 * err[1], err


@pytest.mark.gpu
def test_patch_embeddings_sum_in_fp32() -> None:
    """Patches of a smooth image under zero-mean filters: the products cancel, and fp16 sums keep little."""
    k = dpt_fused.load(torch.device("cuda"))
    g = torch.Generator("cuda").manual_seed(0)
    ramp = torch.linspace(-1, 1, 3 * 14 * 14, device="cuda")
    x = (1.5 + 0.1 * ramp * torch.rand(1024, 1, device="cuda", generator=g)).half()
    x = F.pad(x, (0, 4))  # K is a multiple of 8
    w = torch.randn(384, x.shape[1], device="cuda", generator=g)
    w = (w - w.mean(1, keepdim=True)).half()
    want = F.linear(x.double(), w.double())
    ours, torchs = k.gemm(x, w, image=True), F.linear(x, w)
    err = [(y.double() - want).pow(2).mean().sqrt().item() for y in (ours, torchs)]
    assert err[0] < 1.2 * err[1], err
