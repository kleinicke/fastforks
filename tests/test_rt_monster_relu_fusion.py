"""RT-MonSter++ kernels: ReLUs in the conv / InstanceNorm epilogues and the motion encoders' in-place cat slices give
the bits of the standalone ReLU passes and `torch.cat` (`prepare_part(fuse_relu=False)`); the fused ConvGRU (merged z|r
conv, fp32 gate kernels) stays within fp16 rounding of the upstream one (`fuse_gru=False`)."""

import copy

import pytest
import torch
from torch import nn

from fastforks.stereo.models.rt_monster_plusplus.kernels.inference import prepare_part
from fastforks.stereo.models.rt_monster_plusplus.net import update

H, W, R = 12, 20, 2
PLANES = 9 * (2 * R + 1)


def _x(b: int, c: int, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    return torch.randn(b, c, H, W, device="cuda", dtype=dtype).contiguous(memory_format=torch.channels_last)


def _case(kind: str, b: int) -> tuple[nn.Module, tuple[torch.Tensor, ...]]:
    if kind == "disp_head":
        return update.DispHead(32, 64), (_x(b, 32),)
    if kind == "motion":  # disparities and lookups arrive in fp32
        f32 = torch.float32
        return update.BasicMotionEncoder(None, R), (_x(b, 1, f32) * 4, _x(b, 1, f32) * 4, _x(b, PLANES, f32))
    if kind == "motion_mix2":
        d, c = (_x(b, 1, torch.float32) * 4, _x(b, PLANES, torch.float32))
        return update.BasicMotionEncoder_mix2(None, R, None), (d, c, _x(b, 96), d * 0.7, c.flip(1), _x(b, 96))
    if kind == "conv_in_relu":
        return nn.Sequential(nn.Conv2d(16, 24, 3, padding=1), nn.InstanceNorm2d(24), nn.ReLU()), (_x(b, 16),)
    return nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True)), (_x(b, 16),)  # conv_relu


@pytest.mark.gpu
@pytest.mark.slow  # the first case loads the kernels (~28 s)
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("kind", ["disp_head", "motion", "motion_mix2", "conv_in_relu", "conv_relu"])
@torch.no_grad()
def test_relu_fusion_is_exact(kind: str, batch: int) -> None:
    torch.manual_seed(0)
    mod, inputs = _case(kind, batch)
    mod = mod.cuda().eval().half()
    for m in mod.modules():
        if isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
    ref, new = copy.deepcopy(mod), copy.deepcopy(mod)
    dev = torch.device("cuda")
    assert prepare_part(ref, dev, fuse_relu=False) == prepare_part(new, dev)
    expected, actual = ref(*inputs), new(*inputs)
    assert actual.shape == expected.shape
    assert torch.equal(actual.float(), expected.float())


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("hd", [32, 96])
@torch.no_grad()
def test_gru_fusion_matches_upstream(hd: int, batch: int) -> None:
    torch.manual_seed(0)
    mod = update.ConvGRU(hd, 128 + 64).cuda().eval().half()
    for m in mod.modules():
        if isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
    ref, new = copy.deepcopy(mod), copy.deepcopy(mod)
    dev = torch.device("cuda")
    prepare_part(ref, dev, fuse_gru=False)
    prepare_part(new, dev)
    h = torch.tanh(_x(batch, hd))
    ctx = _x(batch, 3 * hd).split(hd, 1)  # channel slices of the context conv output, as upstream
    xs = (_x(batch, 128), _x(batch, 64).contiguous())  # channels-last motion features, an NCHW interpolated state
    expected = ref(h.clone(), *ctx, *xs).float()
    actual = new(h.clone(), *ctx, *xs).float()
    assert (actual - expected).abs().max().item() < 4e-3
