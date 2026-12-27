"""RT-MonSter++ kernels: ReLUs in the conv / InstanceNorm epilogues and the motion encoders' in-place cat slices give
the bits of the standalone ReLU passes and `torch.cat` (the upstream forwards on the same convs, `prepare_generic`); the
fused ConvGRU (merged z|r conv, gates in the epilogues) and the update blocks filling the GRU input in place stay within
fp16 rounding of the upstream ones."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from fastforks.kernels.cudnn_hacc import pad8
from fastforks.shared.cnn_kernels import igev, prepare_generic
from fastforks.stereo.models.rt_monster_plusplus.kernels.inference import pad_lookup_convs, prepare_part
from fastforks.stereo.models.rt_monster_plusplus.net import update

H, W, R = 12, 20, 2
PLANES = 9 * (2 * R + 1)


def _x(b: int, c: int, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    return torch.randn(b, c, H, W, device="cuda", dtype=dtype).contiguous(memory_format=torch.channels_last)


def _fused(kind: str, mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """What the update blocks run for a prepared `mod`."""
    if kind == "disp_head":
        return igev.disp_head(mod, *inputs)
    if kind == "motion":
        disp, mono, corr = inputs
        branches = (
            (mod.convc1, mod.convc2, corr),
            (mod.convd1, mod.convd2, disp),
            (mod.convd1_mono, mod.convd2_mono, mono),
        )
        parts = [igev.motion_part(mod.conv, disp, *branches)]
    elif kind == "motion_mix2":
        d, c, flaw, d_mono, c_mono, flaw_mono = inputs
        parts = [
            igev.motion_fill(mod, d, torch.cat([c, flaw], 1)),
            igev.motion_fill(mod, d_mono, torch.cat([c_mono, flaw_mono], 1), "_mono"),
        ]
    else:
        return mod(*inputs)
    h = _x(inputs[0].shape[0], 8)
    return igev.gru_inputs(h, parts, copies=1)[0][:, 8:]


def _case(kind: str, b: int) -> tuple[nn.Module, tuple[torch.Tensor, ...]]:
    if kind == "disp_head":
        return update.DispHead(32, 64), (_x(b, 32),)
    if kind == "motion":  # disparities and lookups arrive in fp32
        f32 = torch.float32
        return update.BasicMotionEncoder(None, R), (_x(b, 1, f32) * 4, _x(b, 1, f32) * 4, _x(b, PLANES, f32))
    if kind == "motion_mix2":
        d, c = (_x(b, 1, torch.float32) * 4, pad8(_x(b, PLANES)))  # as the lookup kernel writes it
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
    pad_lookup_convs(ref)
    prepare_generic(ref, dev)
    prepare_part(new, dev)
    expected, actual = ref(*inputs), _fused(kind, new, inputs)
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
    prepare_generic(ref, dev)
    prepare_part(new, dev)
    h = torch.tanh(_x(batch, hd))
    ctx = _x(batch, 3 * hd)  # [cz | cr | cq], the context conv's output
    xs = (_x(batch, 128), _x(batch, 64).contiguous())  # channels-last motion features, an NCHW interpolated state
    expected = ref(h.clone(), *ctx.split(hd, 1), *xs).float()
    igev.conv_gru(new, h, ctx, xs)
    assert (h.float() - expected).abs().max().item() < 4e-3


@pytest.mark.gpu
@pytest.mark.slow
@torch.no_grad()
def test_gru_context_beyond_fp16_is_inf() -> None:
    """MonSter++'s context sums reach 1.6e5; as NaN they would spread over the GRU states."""
    torch.manual_seed(0)
    conv = nn.Conv2d(16, 48, 3, padding=1).cuda()
    nn.init.normal_(conv.weight, std=0.3)
    x = _x(1, 16) * 12000
    expected = nn.functional.conv2d(x.float().relu(), conv.weight.half().float(), conv.bias, padding=1)
    prepare_generic(conv, torch.device("cuda"))
    ctx = igev.gru_init([(x, x)], [conv])[1][0].float()
    assert expected.abs().max() > 1e5
    assert not ctx.isnan().any()
    big = ctx.isinf()
    assert (expected[big].abs() > 65000).all()
    assert (ctx - expected)[~big].abs().max() < 64  # two fp16 steps at 65504


def _block_inputs(b: int) -> tuple[list, list, list]:
    hw = [(H, W), (H // 2, W // 2), (H // 4, W // 4)]
    xs = [lambda c, s=s: torch.randn(b, c, *s, device="cuda").half().contiguous(memory_format=torch.channels_last)
          for s in hw]  # fmt: skip
    net = [torch.tanh(xs[i](c)) for i, c in enumerate((96, 64, 32))]
    inp = [xs[i](3 * c).split(c, 1) for i, c in enumerate((96, 64, 32))]
    return net, inp, xs


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("case", ["16", "08", "04", "mix2"])
@torch.no_grad()
def test_update_block_fill_matches_upstream(case: str, batch: int) -> None:
    """The update blocks' motion encoder + coarser-state interpolation written into the GRU input buffer."""
    torch.manual_seed(0)
    args = SimpleNamespace(corr_radius=[R, R, R], n_gru_layers=3, n_downsample=2)
    mix2 = case == "mix2"
    cls = update.BasicMultiUpdateBlock_mix2 if mix2 else update.BasicMultiUpdateBlock
    mod = cls(args, hidden_dims=[32, 64, 96], ndisps=[8, 8, 8]).cuda().eval().half()
    for m in mod.modules():
        if isinstance(m, nn.Conv2d):
            m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
    ref, new = copy.deepcopy(mod), copy.deepcopy(mod)
    dev = torch.device("cuda")
    prepare_generic(ref, dev)
    prepare_part(new, dev)
    net, inp, xs = _block_inputs(batch)
    joined = [torch.cat(c, 1) for c in inp]
    i = {"16": 2, "08": 1}.get(case, 0)
    f32 = torch.float32
    disp, corr = xs[i](1).to(f32) * 4, xs[i](PLANES).to(f32)
    if mix2:
        args_ = (disp, corr, xs[0](96), disp * 0.7, corr.flip(1), xs[0](96))  # flaw_stereo / mono: 96 channels
        expected = ref(
            [t.clone() for t in net], inp, args_[2], args_[0], args_[1], args_[5], args_[3], args_[4],
            iter16=False, iter08=False,
        )  # fmt: skip
        reads = [torch.cat((pad8(args_[k].half()), args_[k + 1]), 1) for k in (1, 4)]
        actual = new([t.clone() for t in net], joined, disp, reads[0], disp * 0.7, reads[1])
    else:
        flags = {"iter04": i == 0, "iter08": i <= 1, "iter16": True}
        expected = ref([t.clone() for t in net], inp, corr, disp, disp * 0.7, **flags)
        actual = new([t.clone() for t in net], joined, pad8(corr.half()), disp, disp * 0.7, **flags)
    for e, a in zip([*expected[0], *expected[1:]], [*actual[0], *actual[1:]], strict=True):
        assert a.shape == e.shape
        assert (a.float() - e.float()).abs().max().item() < 1e-2
