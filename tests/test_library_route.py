"""What H100 and B200 leave to cuBLAS / cuDNN (`_gemm.newer_tensor_cores`) gives what our kernels give, bit for bit."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
import torch

from fastforks._optimize import conv_ops
from fastforks.kernels import _gemm, dpt_fused, ffs_cutlass, flash_hacc, gru_conv, sr_conv, vit_gemm

if TYPE_CHECKING:
    from collections.abc import Callable

CL = torch.channels_last
M, K, N = 48 * 32, 1024, 1152  # just enough multiply-adds
H, C, S = 144, 128, (1, 1)


def _ints(top: int, *shape: int) -> torch.Tensor:
    g = torch.Generator("cuda").manual_seed(sum(shape) + top)
    return torch.randint(-top, top + 1, shape, device="cuda", generator=g).half()


def _maps(*shape: int) -> torch.Tensor:
    return _ints(2, *shape).contiguous(memory_format=CL)


def _vit(**modes: bool) -> list[torch.Tensor]:
    return [vit_gemm.load(torch.device("cuda")).gemm(_ints(2, 1, M, K), _ints(1, N, K), _ints(9, N), **modes)]


def _rope() -> list[torch.Tensor]:
    table = torch.randn(M - 1, 2, 32, device="cuda")
    table = table.clamp(0, 0)  # integers stay integers
    lib = vit_gemm.load(torch.device("cuda"))
    return [lib.gemm(_ints(2, 1, M, K), _ints(1, N, K), _ints(9, N), rope=(table, M, 1, 0.5))]


def _dpt(*, own: bool) -> list[torch.Tensor]:
    x, w, b, r = _ints(2, 2, M // 2, K), _ints(1, N, K), _ints(9, N), _ints(9, 2, M // 2, N)
    lib = dpt_fused.load(x.device)
    y = lib.gemm(x, w, b, scale=_ints(2, N).float(), res=r, act="relu", out=r if own else None)
    return [y, r, lib.gemm(x, w, b), lib.gemm(x, w, None, out=torch.empty_like(r))]


def _dpt_shuffle() -> list[torch.Tensor]:
    x, w, b = _ints(2, 1, M, K), _ints(1, N, K), _ints(9, N)
    lib = dpt_fused.load(x.device)
    return [lib.gemm(x, w, b, shuffle=(48, 32, 2, 2)), lib.gemm(x, w, b, shuffle=(48, 32, 2, 2), padded=True)]


def _dpt_conv() -> list[torch.Tensor]:
    x, w, b, r = _ints(2, 1, H, H, C), _ints(1, C, 3, 3, C), _ints(9, C), _ints(9, 1, H, H, C)
    lib, y2, padded = (
        dpt_fused.load(x.device),
        torch.empty_like(r),
        torch.empty(1, H + 2, H + 2, C, device="cuda").half(),
    )
    y = lib.conv(x, w, b, padding=1, res=r, res2=x, y2=y2)
    return [y, y2, lib.conv(x, w, b, padding=1, act="relu", padded=padded)]


def _lin() -> list[torch.Tensor]:
    x, w, b, r = _ints(2, M, K), _ints(1, N, K), _ints(9, N), _ints(9, M, N)
    wide = torch.zeros(M, N + 16, device="cuda").half()
    conv_ops.lin(x, w, b, None, conv_ops.RELU, wide[:, 8 : N + 8])
    return [conv_ops.lin(x, w, b), conv_ops.lin(x, w[:, :, None, None], b, r, conv_ops.RELU), wide]


def _pairs() -> list[torch.Tensor]:
    return [conv_ops.linear(_ints(2, 1, 8 * M, 180), _ints(1, 540, 180), _ints(9, 540))]


def _conv() -> list[torch.Tensor]:
    x, w, b, r = _maps(1, C, 2 * H, 2 * H), _maps(C, C, 3, 3), _ints(9, C), _maps(1, C, H, H)
    wide, table = torch.zeros(1, C + 8, H, H, device="cuda").half().contiguous(memory_format=CL), _ints(3, C).float()
    conv_ops.conv_fused(x, w, b, r, (1, 1), (2, 2), conv_ops.RELU, scale=table, shift=table, out=wide[:, 8:])
    after = conv_ops.conv_fused(x, w, b, r, (2, 2), (2, 2), conv_ops.RELU, (2, 2), after=True)
    nchw = conv_ops.conv_fused(x, w, None, None, (1, 1), (2, 2), 0, times=_ints(3, 1, C, H, H))
    return [wide, after, nchw, conv_ops.conv_fused(x, w, None, None, (1, 1), (2, 2), 0, affine=(2.0, 1.0))]


def _volume() -> list[torch.Tensor]:
    cl = torch.channels_last_3d
    x, w = _ints(2, 1, C, 32, 40, 48).contiguous(memory_format=cl), _ints(1, C, C, 3, 3, 3).contiguous(memory_format=cl)
    return [conv_ops.conv_fused(x, w, _ints(9, C), None, (1, 1, 1), (1, 1, 1), conv_ops.RELU)]


def _others(name: str) -> list[torch.Tensor]:
    x, w, b, r = _maps(1, C, H, H), _maps(C, C, 3, 3), _ints(9, C), _maps(1, C, H, H)
    y = torch.empty_like(r)
    if name == "sr":
        sr_conv.load(x.device).conv(x, w, b, y, scale=1.0, residual=r)
    elif name == "gru":
        gru_conv.load(x.device).state(x, w, r, r, [y], bias=b.float())
    else:
        y = ffs_cutlass.load(x.device).conv2d(x, w, b, pad=S, res=r)
    return [y]


CASES: dict[str, Callable[[], list[torch.Tensor]]] = {
    "vit": _vit,
    "gelu": lambda: _vit(gelu=True),
    "swiglu": lambda: _vit(swiglu=True),
    "geglu": lambda: _vit(geglu=True),
    "rope": _rope,
    "dpt": lambda: _dpt(own=False),
    "dpt-in-place": lambda: _dpt(own=True),
    "dpt-shuffle": _dpt_shuffle,
    "dpt-conv": _dpt_conv,
    "lin": _lin,
    "pairs": _pairs,
    "conv": _conv,
    "volume": _volume,
    **{n: functools.partial(_others, n) for n in ("sr", "gru", "ffs")},
}


@pytest.mark.gpu
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("name", CASES)
@torch.inference_mode()
def test_products(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    ours, calls = CASES[name](), []
    monkeypatch.setattr(_gemm, "newer_tensor_cores", lambda _: True)
    monkeypatch.setattr(_gemm, "_a100", lambda _: False)
    for at, f in ((_gemm, "torch_linear"), (conv_ops, "torch_linear"), (torch, "conv2d"), (torch, "conv3d")):
        monkeypatch.setattr(at, f, functools.partial(lambda real, *a: calls.append(1) or real(*a), getattr(at, f)))
    for a, b in zip(ours, CASES[name](), strict=True):
        assert torch.equal(a, b)
    assert calls


@pytest.mark.gpu
@pytest.mark.usefixtures("desktop")
@torch.inference_mode()
def test_long_products_on_an_a100(monkeypatch: pytest.MonkeyPatch) -> None:
    x, w, b, r = _ints(1, 1, 300, 4096), _ints(1, 64, 4096), _ints(9, 64), _ints(9, 1, 300, 64)
    lib, calls, got = vit_gemm.load(x.device), [], []
    linear = _gemm.torch_linear
    for at in (_gemm, conv_ops):
        monkeypatch.setattr(at, "torch_linear", lambda *a: calls.append(1) or linear(*a))
    for a100 in (False, True):
        monkeypatch.setattr(_gemm, "_a100", lambda _, a100=a100: a100)
        got.append((lib.gemm(x, w, b, res=r), conv_ops.lin(x, w, b, r)))
        assert len(calls) == 2 * a100
    for a, y in zip(*got, strict=True):
        assert torch.equal(a, y)


@pytest.mark.gpu
@pytest.mark.parametrize("packed", [False, True], ids=["qkv", "own"])
@torch.inference_mode()
def test_attention(packed: bool, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: FBT001
    b, n, h, d = 2, 100, 3, 64
    q, k, v = torch.randn(b, n, 3, h, d, device="cuda").half().permute(2, 0, 3, 1, 4)  # as a ViT has them
    if packed:
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    flash, rows = flash_hacc.Flash64(), [t.transpose(1, 2) for t in (q, k, v)]
    ours = flash_hacc.attention(q, k, v).transpose(1, 2), flash(*rows, 0.125)
    monkeypatch.setattr(flash_hacc, "newer_tensor_cores", lambda _: True)
    theirs = flash_hacc.attention(q, k, v).transpose(1, 2), flash(*rows, 0.125)
    for a, y in zip(ours, theirs, strict=True):
        assert (a - y).abs().max() < 2e-3
        assert a.is_contiguous()  # the output projection takes it as it is
        assert y.is_contiguous()
