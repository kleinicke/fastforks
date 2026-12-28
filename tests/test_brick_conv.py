"""The 3x3x3 kernel (`brick_conv.h`), bit for bit on small integers, and nnU-Net's blocks on it (`_nnunet_kernels`)."""

from __future__ import annotations

import copy
import os

import pytest
import torch
import torch.nn.functional as F

from fastforks._optimize.conv_ops import Voxels, brick_scale, conv_brick
from fastforks.kernels import cudnn_hacc
from fastforks.volume import _nnunet, _nnunet_kernels
from fastforks.volume._nnunet_runner import fuse_blocks
from fastforks.volume._plan import Plan

pytestmark = pytest.mark.gpu

_CL = torch.channels_last_3d
# [N, C, D, H, W], K: every kernel (1 or more stages; 8, 16, 32 filters), borders in every direction, a single voxel
SHAPES = [
    ((1, 8, 13, 21, 30), 8),
    ((2, 8, 12, 16, 40), 24),
    ((1, 8, 3, 64, 64), 32),
    ((1, 16, 9, 17, 24), 16),
    ((2, 24, 8, 9, 31), 16),
    ((1, 32, 10, 20, 33), 32),
    ((1, 40, 7, 16, 16), 48),
    ((2, 64, 9, 17, 9), 32),
    ((1, 48, 5, 5, 5), 8),
    ((3, 32, 1, 1, 1), 40),
    ((2, 16, 40, 33, 47), 72),
]
SMEM_64 = 4 * (55 * 8 * 16 + 128) + 2 * 600 * 2 * 16 + 8 * 4  # bytes of a block for 49 - 64 channels (`Brick::bytes`)


def _ints(low: int, high: int, shape: tuple[int, ...]) -> torch.Tensor:
    x = torch.randint(low, high, shape, device="cuda").half()
    return x.contiguous(memory_format=_CL) if x.dim() == 5 else x


@pytest.fixture(params=["fp16", "fp32"], autouse=True)
def _sums(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FASTFORKS_ACC", request.param)
    torch.manual_seed(0)


@pytest.mark.parametrize(("shape", "k"), SHAPES)
def test_exact(shape: tuple[int, ...], k: int, block_memory) -> None:
    """The conv, its epilogue, a part of the planes, and the zeros around the volume."""
    block_memory(SMEM_64 if shape[1] > 48 else 0)
    x, w, b = _ints(-3, 4, shape), _ints(-2, 3, (k, shape[1], 3, 3, 3)), _ints(-5, 6, (k,))
    want = F.conv3d(x.float(), w.float(), padding=1)
    r = _ints(-9, 9, tuple(want.shape))
    assert torch.equal(conv_brick([Voxels(x)], w)[0].float(), want)
    y = conv_brick([Voxels(x)], w, b, r, act=1)[0]
    assert torch.equal(y.float(), (want + b.view(1, -1, 1, 1, 1) + r).relu())
    scale, shift = (torch.randint(-1, 3, (k,), device="cuda").float() for _ in "ab")
    v = (want + b.view(1, -1, 1, 1, 1)) * scale.view(1, -1, 1, 1, 1) + shift.view(1, -1, 1, 1, 1)
    for after, end in ((False, (v + r).relu()), (True, (v.relu() + r).relu())):
        got = conv_brick([Voxels(x)], w, b, r, act=1, scale=scale, shift=shift, after=after, out=y)[0]
        assert got is y
        assert torch.equal(y.float(), end)
    if shape[2] > 2:
        assert torch.equal(conv_brick([Voxels(x)], w, planes=(1, shape[2] - 1))[0].float(), want[:, :, 1:-1])


@pytest.mark.parametrize("c", [8, 16, 32])
def test_sums_beyond_fp16(c: int) -> None:
    """A scale brings sums of up to 2 * 65504 back into the range; larger ones are inf with fp16 sums, never NaN.

    An infinite input gives NaN with 8 channels: they are padded with weights of zero.
    """
    v = torch.tensor([1, 48, 80, 112, 400, float("nan"), *[float("inf")] * (c > 8)], device="cuda")
    v = torch.cat([v, -v]).view(-1, 1, 1, 1, 1) * (32 // c)
    x = v.expand(-1, c, 3, 3, 3).half().contiguous(memory_format=_CL)
    w = torch.ones(16, c, 3, 3, 3, device="cuda").half().contiguous(memory_format=_CL)
    scale, want = torch.full((16,), 1 / 64, device="cuda"), v.expand(-1, 16, 1, 1, 1) * 27 * c / 64
    if os.environ["FASTFORKS_ACC"] == "fp16":
        want = torch.where(want.abs() > 2 * 65504 / 64, want.sign() * torch.inf, want)
    y = conv_brick([Voxels(x)], w, scale=scale)[0][:, :, 1:2, 1:2, 1:2]
    assert torch.equal(y.float().nan_to_num(-1.0, 9e9, -9e9), want.half().float().nan_to_num(-1.0, 9e9, -9e9))


@pytest.mark.parametrize(("shape", "k"), [s for s in SHAPES if s[0][1] > 8])
@pytest.mark.parametrize("up", [(1, 1, 1), (2, 2, 2), (1, 2, 2)])
def test_exact_joined(shape: tuple[int, ...], k: int, up: tuple[int, int, int], block_memory) -> None:
    """Two inputs, each normalized on the way in, the first as the cells of an upsampling; the output's moments."""
    n, c, *size = shape
    block_memory(SMEM_64 if c > 48 else 0)
    if any(s < u for s, u in zip(size, up, strict=True)):
        pytest.skip("smaller than a cell")
    size, split = [s // u * u for s, u in zip(size, up, strict=True)], c // 16 * 8
    parts = [_ints(-3, 4, (n, i, *size)) for i in (split, c - split)]
    scales = [torch.randint(-1, 3, (n, i, 2), device="cuda").float() for i in (split, c - split)]
    w = _ints(-2, 3, (k, c, 3, 3, 3))
    normed = [
        F.leaky_relu(p.float() * s[..., 0, None, None, None] + s[..., 1, None, None, None], slope)
        for p, s, slope in zip(parts, scales, (0.5, 1.0), strict=True)
    ]
    want = F.conv3d(torch.cat(normed, 1), w.float(), padding=1)
    cells = parts[0]
    if up != (1, 1, 1):
        d, h, wd = (s // u for s, u in zip(size, up, strict=True))
        cells = cells.movedim(1, -1).reshape(n, d, up[0], h, up[1], wd, up[2], split)
        cells = cells.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(n, d, h, wd, -1, split).contiguous()
    y, moments = conv_brick([Voxels(cells, scales[0], 0.5, up), Voxels(parts[1], scales[1])], w, moments=True)
    assert torch.equal(y.float(), want)
    one = torch.ones(k, device="cuda", dtype=torch.float16)
    scale, shift = brick_scale([moments], one, one * 0, 1e-5).double().unbind(-1)
    var, mean = torch.var_mean(want.double(), (2, 3, 4), correction=0)
    torch.testing.assert_close(scale, (var + 1e-5).rsqrt(), rtol=1e-4, atol=0)
    torch.testing.assert_close(shift, -mean * scale, rtol=1e-4, atol=1e-4)


def _net(network: str) -> _nnunet.UNet:
    """A small U-Net whose blocks all have the widths of the kernel, but one of 128 inputs."""
    n = 4
    plan = Plan(
        network=network,
        patch_size=(32, 48, 48),
        spacing=(1.0, 1.0, 1.0),
        features=(16, 32, 64, 128),
        kernel_sizes=((3, 3, 3),) * n,
        strides=((1, 1, 1), (2, 2, 2), (1, 2, 2), (2, 2, 2)),
        n_conv_encoder=(2,) * n,
        n_conv_decoder=(2,) * (n - 1),
        norms=(),
        labels={i: str(i) for i in range(1, 5)},
    )
    net = _nnunet.UNet(plan, 1).eval().requires_grad_(requires_grad=False)
    for m in net.modules():
        if isinstance(m, torch.nn.InstanceNorm3d):
            m.weight.uniform_(0.5, 1.5)
            m.bias.normal_(0, 0.3)
    return net.cuda()


@pytest.mark.parametrize("network", ["plain", "resenc"])
@pytest.mark.parametrize("half_acc", [False, True])
@pytest.mark.parametrize("slab", [_nnunet_kernels._SLAB_BYTES, 0])
def test_network(monkeypatch: pytest.MonkeyPatch, network: str, slab: int, *, half_acc: bool) -> None:
    """As close to float32 as the portable blocks with fp32 / fp16 sums; whole maps and slabs, for two patches."""
    monkeypatch.setattr(_nnunet_kernels, "_SLAB_BYTES", slab)
    net = _net(network)
    half = copy.deepcopy(net).half().to(memory_format=_CL)
    fast = fuse_blocks(copy.deepcopy(half), half=True, half_acc=half_acc)
    if half_acc:
        for m in half.modules():
            m.__dict__["half_acc"] = isinstance(m, torch.nn.Conv3d) and m.in_channels >= 8
    x = torch.randn(2, 1, 32, 48, 48, device="cuda")
    with torch.inference_mode():
        want = net(x)
        xh = x.half().contiguous(memory_format=_CL)
        a, b = (float((f(xh).float() - want).abs().mean()) for f in (half, fast))
    print(f"{network} half_acc={half_acc}: {a:.3e} -> {b:.3e}")  # noqa: T201 - for the log
    # with JetPack's cuDNN the fastest of three takes each conv of the portable blocks, sometimes PyTorch's (fp32 sums)
    assert b < (1.3 if cudnn_hacc._instance()._tune_all else 1.05) * a
