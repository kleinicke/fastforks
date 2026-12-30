"""Large 3 x 3 convs on AMD GPUs by products of transformed 4 x 4 tiles (`fvm_conv.winograd`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._optimize import conv_ops
from fastforks.kernels import ffs_cutlass, fvm_conv

CL, CL3 = torch.channels_last, torch.channels_last_3d


@pytest.mark.parametrize(
    ("x", "w", "winograd"),
    [
        ((1, 256, 100, 152), (256, 256, 3, 3), True),
        ((1, 640, 62, 93), (640, 640, 3, 3), True),
        ((1, 512, 25, 38), (512, 512, 3, 3), True),
        ((1, 256, 32, 32), (256, 256, 3, 3), False),  # few pixels
        ((1, 64, 248, 368), (96, 64, 3, 3), True),
        ((1, 64, 400, 608), (64, 64, 3, 3), False),  # few channels
        ((1, 24, 400, 608), (256, 24, 3, 3), False),
        ((1, 260, 100, 152), (256, 260, 3, 3), False),  # no multiple of 8
        ((1, 1280, 31, 47), (1280, 1280, 3, 3), True),
        ((1, 2560, 8, 12), (1280, 2560, 3, 3), False),  # a wide weight for few pixels
        ((16, 2560, 8, 12), (1280, 2560, 3, 3), True),
        ((1, 32, 48, 136, 240), (32, 32, 3, 3, 3), True),
        ((1, 16, 48, 136, 240), (16, 16, 3, 3, 3), False),
        ((1, 320, 8, 8, 8), (320, 320, 3, 3, 3), False),  # 4 tiles a plane
    ],
)
def test_choice(x: tuple[int, ...], w: tuple[int, ...], *, winograd: bool) -> None:
    """The tiles need enough pixels and channels."""
    assert fvm_conv.fits_winograd(x, w) == winograd


@pytest.mark.skipif(torch.version.hip is not None, reason="AMD build of PyTorch")
def test_other_gpus_keep_their_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ROCm no conv goes this way, however large."""
    x, w = torch.empty(1, 256, 100, 152, device="meta"), torch.empty(256, 256, 3, 3, device="meta")
    x, w = x.to(memory_format=CL), w.to(memory_format=CL)
    monkeypatch.setattr(fvm_conv, "products", lambda x, w, *_: (x, w, None))
    ((flag, channels, sums, weight),) = fvm_conv.launches(x, w, None, 100 * 152, (1, 1), (1, 1))
    assert (flag, channels) == (0, 256)
    assert sums is x
    assert weight is w
    v, taps = torch.empty(1, 256, 9, 100, 152, device="meta"), torch.empty(256, 256, 3, 3, 3, device="meta")
    v, taps, ones = v.to(memory_format=CL3), taps.to(memory_format=CL3), (1, 1, 1)
    ((flag, g, sums, weight),) = fvm_conv.launches3d(v, taps, None, (9, 100, 152), ones, ones)
    assert (flag, *g) == (0, 1, 9, 100, 152, 256, 256, 3, 3, 3, *ones, *ones)
    assert sums is v
    assert weight is taps


def _all(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every conv it can take goes this way, in small parts."""
    monkeypatch.setattr(fvm_conv, "fits_winograd", lambda *_: True)
    monkeypatch.setattr(fvm_conv, "_BAND", 1 << 20)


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
def test_agrees_with_pytorch(size: tuple[int, int, int], c: int, k: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every term, batches, numbers of pixels that are no multiple of 8, outputs into a slice."""
    _all(monkeypatch)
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
@pytest.mark.parametrize("size", [(2, 40, 60), (1, 33, 47), (1, 13, 70)])
@pytest.mark.parametrize(("dilation", "pad"), [((2, 2), (2, 2)), ((4, 4), (4, 4)), ((1, 6), (1, 5)), ((5, 3), (0, 3))])
def test_dilated(
    size: tuple[int, int, int], dilation: tuple[int, int], pad: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiles whose pixels are as far apart as the filter's, in parts, with a number of pixels that is no multiple."""
    _all(monkeypatch)
    monkeypatch.setattr(fvm_conv, "_BAND", 1 << 18)
    (n, h, wide), g = size, torch.Generator("cuda").manual_seed(0)
    x = torch.randn(n, 72, h, wide, device="cuda", generator=g).half().contiguous(memory_format=CL)
    w = (torch.randn(40, 72, 3, 3, device="cuda", generator=g) * 0.1).half().contiguous(memory_format=CL)
    want = F.conv2d(x.float(), w.float(), None, 1, pad, dilation)
    _close(conv_ops.conv_fused(x, w, None, None, pad, (1, 1), 0, dilation), want)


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
def test_volumes_agree_with_pytorch(  # noqa: PLR0913, PLR0917 - the geometry
    x: tuple[int, ...],
    k: int,
    taps: int,
    stride: int,
    pad: int,
    monkeypatch: pytest.MonkeyPatch,
    *,
    after: bool,
) -> None:
    """A volume's planes, stacked and computed in parts: batches, strides and paddings of the depth, a residual."""
    _all(monkeypatch)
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
@pytest.mark.parametrize("winograd", [False, True])
@pytest.mark.parametrize("size", [(2100, 2100), (48, 300, 310), (48, 400, 460)])
def test_more_rows_of_tiles_than_16_bits_count(
    size: tuple[int, ...], monkeypatch: pytest.MonkeyPatch, *, winograd: bool
) -> None:
    """RDNA 4 refuses a launch of more than 65536 blocks in y: PSMNet's volume of 48 x 252 x 372 with 8 outputs."""
    if winograd:
        _all(monkeypatch)
    g, n, form = torch.Generator("cuda").manual_seed(0), len(size), CL if len(size) == 2 else CL3
    x = torch.randn(1, 8, *size, device="cuda", generator=g).half().contiguous(memory_format=form)
    w = (torch.randn(8, 8, *(3,) * n, device="cuda", generator=g) * 0.1).half().contiguous(memory_format=form)
    got = conv_ops.conv_fused(x, w, None, None, (1,) * n, (1,) * n, 0, (1,) * n)
    _close(got, (F.conv2d if n == 2 else F.conv3d)(x.float(), w.float(), None, 1, 1))


@pytest.mark.gpu
@pytest.mark.skipif(torch.version.hip is None, reason="needs an AMD GPU")
@pytest.mark.parametrize("pad", [(1, 1, 1), (0, 0, 1), (1, 2, 0)])
def test_gated_volume(pad: tuple[int, int, int], monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate `[N, K, P, Q]` of `ffs_cutlass`, one for all planes of an image, in both images."""
    _all(monkeypatch)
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


@pytest.mark.gpu
@pytest.mark.skipif(torch.version.hip is None, reason="needs an AMD GPU")
@pytest.mark.parametrize("up", [(1, 1, 1), (2, 2, 2), (1, 2, 2)])
@pytest.mark.parametrize(("size", "planes"), [((6, 18, 22), None), ((6, 40, 34), (0, 2)), ((8, 10, 70), (3, 7))])
def test_sources_of_a_volume(
    up: tuple[int, int, int],
    size: tuple[int, int, int],
    planes: tuple[int, int] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`conv_brick`: two inputs, normalized on the way in, one the cells of an upsampling; the output's moments."""
    _all(monkeypatch)
    n, c, k, g = 2, (16, 24), 40, torch.Generator("cuda").manual_seed(0)
    parts = [torch.randn(n, i, *size, device="cuda", generator=g).half().contiguous(memory_format=CL3) for i in c]
    scales = [torch.rand(n, i, 2, device="cuda", generator=g) + 0.3 for i in c]
    w = (torch.randn(k, sum(c), 3, 3, 3, device="cuda", generator=g) * 0.05).half().contiguous(memory_format=CL3)
    normed = [
        F.leaky_relu(p.float() * s[..., 0, None, None, None] + s[..., 1, None, None, None], slope)
        for p, s, slope in zip(parts, scales, (0.01, 1.0), strict=True)
    ]
    first, stop = planes or (0, size[0])
    want = F.conv3d(torch.cat(normed, 1), w.float(), padding=1)[:, :, first:stop]
    cells = parts[0]
    if up != (1, 1, 1):
        d, h, wd = (s // u for s, u in zip(size, up, strict=True))
        cells = cells.movedim(1, -1).reshape(n, d, up[0], h, up[1], wd, up[2], c[0])
        cells = cells.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(n, d, h, wd, -1, c[0]).contiguous()
    v = [conv_ops.Voxels(cells, scales[0], 0.01, up), conv_ops.Voxels(parts[1], scales[1])]
    y, moments = conv_ops.conv_brick(v, w, planes=planes, moments=True)
    _close(y, want)
    assert torch.equal(conv_ops.conv_brick(v, w, planes=planes)[0], y)
    one = torch.ones(k, device="cuda", dtype=torch.float16)
    scale, shift = conv_ops.brick_scale([moments], one, one * 0, 1e-5).double().unbind(-1)
    var, mean = torch.var_mean(y.double(), (2, 3, 4), correction=0)
    torch.testing.assert_close(scale, (var + 1e-5).rsqrt(), rtol=1e-3, atol=0)
    torch.testing.assert_close(shift, -mean * scale, rtol=1e-3, atol=1e-3)
