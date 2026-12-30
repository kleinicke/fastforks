"""Large 3 x 3 convs on AMD GPUs: by matrix products of 4 x 4 tiles, or MIOpen's channels-first kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._optimize import conv_ops
from fastforks.kernels import ffs_cutlass, fvm_conv

CL, CL3 = torch.channels_last, torch.channels_last_3d


@pytest.mark.parametrize(
    ("x", "w", "miopen"),
    [
        ((1, 256, 100, 152), (256, 256, 3, 3), True),
        ((1, 384, 248, 368), (256, 384, 3, 3), True),
        ((1, 64, 248, 368), (96, 64, 3, 3), True),
        ((1, 512, 25, 38), (512, 512, 3, 3), False),  # few pixels
        ((1, 64, 400, 608), (64, 64, 3, 3), False),  # few channels
    ],
)
def test_choice(x: tuple[int, ...], w: tuple[int, ...], *, miopen: bool) -> None:
    """The faster one of the measured shapes."""
    assert fvm_conv.fits_miopen(x, w) == miopen


@pytest.mark.parametrize(
    ("x", "w", "winograd"),
    [
        ((1, 256, 100, 152), (256, 256, 3, 3), True),
        ((1, 640, 62, 93), (640, 640, 3, 3), True),
        ((1, 512, 25, 38), (512, 512, 3, 3), True),
        ((1, 256, 32, 32), (256, 256, 3, 3), False),  # few pixels
        ((1, 64, 248, 368), (96, 64, 3, 3), False),  # few channels
        ((1, 260, 100, 152), (256, 260, 3, 3), False),  # no multiple of 8
        ((1, 256, 646, 645), (64, 256, 3, 3), True),
        ((1, 1280, 31, 47), (1280, 1280, 3, 3), True),
        ((1, 2560, 8, 12), (1280, 2560, 3, 3), False),  # a wide weight for few pixels
        ((8, 2560, 8, 12), (1280, 2560, 3, 3), True),
    ],
)
def test_choice_of_tiles(x: tuple[int, ...], w: tuple[int, ...], *, winograd: bool) -> None:
    """The matrix products need enough pixels and channels."""
    assert fvm_conv.fits_winograd(x, w) == winograd


def test_own_rows() -> None:
    """Planes of 2^n pixels, which are slow for MIOpen, get their zero rows from us."""
    edge = fvm_conv._edge
    assert [edge((h, w), (1, 1)) for h, w in ((512, 512), (128, 64), (512, 520), (96, 160), (64, 4))] == [1, 1, 0, 0, 0]
    assert (edge((64, 64), (0, 0)), edge((64, 64), (2, 1))) == (0, 2)


@pytest.mark.skipif(torch.version.hip is not None, reason="AMD build of PyTorch")
def test_other_gpus_keep_their_kernels() -> None:
    """Without ROCm neither answers, however large the conv."""
    x, w = torch.empty(1, 256, 100, 152, device="meta"), torch.empty(256, 256, 3, 3, device="meta")
    assert fvm_conv.miopen_conv(x.to(memory_format=CL), w.to(memory_format=CL), (1, 1), (1, 1)) is None
    v, taps = torch.empty(1, 256, 9, 100, 152, device="meta"), torch.empty(256, 256, 3, 3, 3, device="meta")
    assert not fvm_conv.fits_winograd3d(v.to(memory_format=CL3), taps.to(memory_format=CL3), (1, 1, 1), 9)


def _by(route: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every conv it can take goes this way, in small parts."""
    for name in ("fits_winograd", "fits_miopen", "fits_miopen3d"):
        on = name.startswith(f"fits_{route}")
        monkeypatch.setattr(fvm_conv, name, lambda *_, on=on: on)
    monkeypatch.setattr(fvm_conv, "_BAND", 2 << 20)
    monkeypatch.setattr(fvm_conv, "_STRIP", 1 << 16)


def _close(got: torch.Tensor, want: torch.Tensor) -> None:
    """Within the rounding of fp16 tiles: 0.1 % of the mean for noise, 1 to 6 % for the worst of a million values."""
    error, size = (got.float() - want).abs(), want.abs().mean()
    assert error.mean() < 3e-3 * size
    assert error.max() < 0.08 * size


@pytest.mark.gpu
@pytest.mark.skipif(torch.version.hip is None, reason="needs an AMD GPU")
@pytest.mark.parametrize(
    "size", [(1, 64, 64), (2, 32, 128), (2, 16, 8), (2, 40, 60), (3, 33, 47), (2, 1, 5), (1, 9, 9)]
)
@pytest.mark.parametrize(("c", "k"), [(64, 128), (72, 40), (8, 200)])
@pytest.mark.parametrize("route", ["winograd", "miopen"])
def test_agrees_with_pytorch(
    size: tuple[int, int, int], c: int, k: int, route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every term, batches, numbers of pixels that are no multiple of 8, outputs into a slice."""
    _by(route, monkeypatch)
    (n, h, wide), g = size, torch.Generator("cuda").manual_seed(0)
    x = torch.randn(n, c, h, wide, device="cuda", generator=g).half().contiguous(memory_format=CL)
    w = (torch.randn(k, c, 3, 3, device="cuda", generator=g) * 0.1).half().contiguous(memory_format=CL)
    bias, res = torch.randn(k, device="cuda", generator=g).half(), torch.randn(n, k, h, wide, device="cuda").half()
    scale, shift = torch.rand(2, k, device="cuda", generator=g) + 0.5
    res = res.contiguous(memory_format=CL)
    y = F.conv2d(x.float(), w.float(), None, 1, 1)
    want = ((y + bias.view(-1, 1, 1)) * scale.view(-1, 1, 1) + shift.view(-1, 1, 1) + res).relu()
    wider = torch.full((n, k + 16, h, wide), 7.0, device="cuda").half().contiguous(memory_format=CL)
    args = (1, 1), (1, 1), 1
    got = conv_ops.conv_fused(x, w, bias, res, *args, scale=scale, shift=shift)
    conv_ops.conv_fused(x, w, bias, res, *args, scale=scale, shift=shift, out=wider[:, 8:-8])
    _close(got, want)
    assert torch.equal(wider[:, 8:-8], got)
    assert (wider[:, :8] == 7).all()
    assert (wider[:, -8:] == 7).all()
    plain = conv_ops.conv_fused(x, w, None, None, (1, 1), (1, 1), 0)
    _close(plain, y)


@pytest.mark.gpu
@pytest.mark.skipif(torch.version.hip is None, reason="needs an AMD GPU")
@pytest.mark.parametrize(
    ("x", "k", "taps", "stride", "pad"),
    [
        ((2, 16, 7, 33, 47), 24, 3, 1, 1),
        ((2, 24, 9, 40, 24), 32, 3, 2, 1),
        ((1, 32, 5, 8, 9), 32, 1, 1, 0),
        ((2, 16, 7, 32, 64), 24, 3, 1, 1),
    ],
)
@pytest.mark.parametrize("after", [False, True])
@pytest.mark.parametrize("route", ["winograd", "miopen"])
def test_volumes_agree_with_pytorch(  # noqa: PLR0913, PLR0917 - the geometry
    x: tuple[int, ...],
    k: int,
    taps: int,
    stride: int,
    pad: int,
    route: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    after: bool,
) -> None:
    """A volume's planes, stacked and computed in parts: batches, strides and paddings of the depth, a residual."""
    _by(route, monkeypatch)
    monkeypatch.setattr(fvm_conv, "_STACKED", 4 * 2 * taps * x[1] * x[3] * x[4])  # four planes at once
    g = torch.Generator("cuda").manual_seed(0)
    v = torch.randn(x, device="cuda", generator=g).half().contiguous(memory_format=CL3)
    w = (torch.randn(k, x[1], taps, 3, 3, device="cuda", generator=g) * 0.05).half().contiguous(memory_format=CL3)
    bias = torch.randn(k, device="cuda", generator=g).half()
    y = F.conv3d(v.float(), w.float(), bias.float(), (stride, 1, 1), (pad, 1, 1))
    res = torch.randn(y.shape, device="cuda", generator=g).half().contiguous(memory_format=CL3)
    got = conv_ops.conv_fused(v, w, bias, res, (pad, 1, 1), (stride, 1, 1), 1, after=after)
    _close(got, (y.relu() + res).relu() if after else (y + res).relu())


@pytest.mark.gpu
@pytest.mark.skipif(torch.version.hip is None, reason="needs an AMD GPU")
@pytest.mark.parametrize("pad", [(1, 1, 1), (0, 0, 1), (1, 2, 0)])
def test_gated_volume(pad: tuple[int, int, int], monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate `[N, K, P, Q]` of `ffs_cutlass`, one for all planes of an image, in both images."""
    _by("winograd", monkeypatch)
    g = torch.Generator("cuda").manual_seed(0)
    v = torch.randn(2, 16, 6, 18, 23, device="cuda", generator=g).half().contiguous(memory_format=CL3)
    w = (torch.randn(24, 16, 3, 3, 3, device="cuda", generator=g) * 0.05).half().contiguous(memory_format=CL3)
    y = F.conv3d(v.float(), w.float(), None, 1, pad)
    gate = torch.rand(2, 24, *y.shape[3:], device="cuda", generator=g).half().contiguous(memory_format=CL)
    got = torch.empty_like(y, dtype=torch.half, memory_format=CL3)
    size = y.shape[2], y.shape[3], y.shape[4]
    lib = ffs_cutlass.load(v.device)
    lib._conv(v, w, None, pad, (1, 1, 1), size, got, 24, ffs_cutlass.ACT_RELU, None, gate)
    _close(got, y.relu() * gate[:, :, None].float())
