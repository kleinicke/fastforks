"""Bounds and error paths of the kernels (review 2026-10-31): conv_fused destinations, per-shape CUTLASS
fallback, fs_cutlass return codes, and the attn_d384 fp16 QK range."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from fastforks._core import kernels
from fastforks.kernels import (
    cfnet_volume,
    cudnn_hacc,
    fs_cutlass,
    image_normalize,
    locotrack_sample,
    msda,
    romav2,
    smish,
    vol_norm,
)
from fastforks.kernels import s2m2 as s2m2_kernels
from fastforks.shared import cnn_kernels
from fastforks.stereo.models.s2m2.kernels import inference as s2m2

CL = torch.channels_last


def _conv(k=128, c=16):
    m = nn.Conv2d(c, k, 3, padding=1, bias=False).half().to(memory_format=CL)
    m._fuse = True
    return m


def _x(h=8, w=8, c=16):
    return torch.zeros((1, c, h, w), dtype=torch.half).contiguous(memory_format=CL)


@pytest.mark.parametrize(
    ("shape", "dtype", "device"),
    [((1, 2, 4, 4), torch.float16, "cpu"), ((1, 4, 4, 4), torch.float32, "cpu"), ((1, 4, 4, 4), torch.float16, "meta")],
)
def test_cudnn_conv_into_validates_destination(shape, dtype, device):
    conv = cudnn_hacc.CudnnHalfConv.__new__(cudnn_hacc.CudnnHalfConv)
    x = torch.empty((1, 3, 4, 4), dtype=torch.float16)
    w = torch.empty((4, 3, 3, 3), dtype=torch.float16)
    y = torch.empty(shape, dtype=dtype, device=device)
    with pytest.raises(ValueError, match=r"conv_into destination must be \(1, 4, 4, 4\) torch\.float16 on cpu"):
        conv.conv_into(x, w, y, padding=1, stride=1)


@pytest.mark.parametrize("wide", [False, True])
def test_msda_sampler_uses_only_advertised_symbols(monkeypatch, wide):
    launched = []
    symbols = {"deform_sample"}
    if wide:
        symbols.add("deform_sample8")
    lib = SimpleNamespace(symbols=symbols, launch=lambda name, *_: launched.append(name))
    monkeypatch.setattr(msda, "load", lambda _: lib)
    value = torch.zeros((1, 6, 2, 8), dtype=torch.float16)
    locations = torch.zeros((1, 3, 2, 1, 4, 2), dtype=torch.float16)
    msda.sample(value, torch.tensor([[2, 3]]), [(2, 3)], torch.tensor([0]), locations, locations[..., 0], 1)
    assert launched == ["deform_sample8" if wide else "deform_sample"]


def test_msda_checks_level_indices_before_loading_the_kernel():
    value = torch.zeros((1, 6, 2, 8), dtype=torch.float16)
    locations = torch.zeros((1, 3, 2, 1, 4, 2), dtype=torch.float16)
    weights = locations[..., 0].contiguous()
    shapes = torch.tensor([[2, 3]])
    starts = torch.zeros(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="int64 spatial shapes"):
        msda.sample(value, shapes.int(), [(2, 3)], starts, locations, weights, 1)
    with pytest.raises(ValueError, match="value device"):
        msda.sample(value, shapes, [(2, 3)], starts.to("meta"), locations, weights, 1)
    assert msda.sample(value, shapes, [(2, 3)], starts, locations[:, :0], weights[:, :0], 1).shape == (1, 0, 16)


def test_kernel_boundaries_reject_unsupported_dtypes():
    grid = torch.empty((1, 1, 2, 2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="float32 or float16 feature grid"):
        locotrack_sample.neighborhood(grid, torch.zeros((1, 1, 1, 2)))
    plane = torch.empty((1, 4, 2, 2), dtype=torch.float16)
    with pytest.raises(ValueError, match="float16 or float32 output"):
        cfnet_volume.volume((plane, plane, plane, plane), 2, 4, torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA fp16 channels-last volume"):
        vol_norm.norm_act_(grid, torch.ones(8), torch.zeros(8), 1e-5, 0.01)


def test_romav1_kernel_rejects_unsupported_radius_and_skips_empty_batches():
    feature = torch.empty((0, 256, 2, 3), dtype=torch.float16)
    warp = torch.empty((0, 2, 3, 2))
    with pytest.raises(ValueError, match="256 channels with radius 7"):
        romav2.correlate_roma1(feature, feature, 7, warp)
    assert romav2.correlate_roma1(feature, feature, 2, warp).shape == (0, 25, 2, 3)


def test_image_kernels_check_the_tensor_device_before_dispatch(monkeypatch):
    x = torch.empty((1, 3, 4, 4), dtype=torch.float16)
    with pytest.raises(ValueError, match="statistics must be on the same device"):
        image_normalize.normalize(x, torch.zeros(3), torch.ones(3, device="meta"))

    device = torch.device("cuda:0")
    monkeypatch.setattr(smish, "load", lambda dev: SimpleNamespace(device=dev))
    with pytest.raises(ValueError, match="bound to cuda:0, got input on cpu"):
        smish.Activation(device)(x)


@pytest.fixture
def fake_cutlass(monkeypatch):
    """cnn_kernels.cutlass replaced by a stub that rejects the sizes in `reject` and records the accepted calls."""
    state = {"reject": set(), "ran": []}

    def run(cfg, x, w, hw, e, padding=None, stride=1):  # noqa: PLR0913, PLR0917
        if tuple(hw) in state["reject"]:
            return False
        state["ran"].append(tuple(hw))
        return True

    monkeypatch.setattr(cnn_kernels, "cutlass", run)
    monkeypatch.setattr(cnn_kernels, "fused_cfg", lambda p: 0)  # noqa: ARG005
    monkeypatch.setattr(cnn_kernels, "narrow_cfg", lambda p, k, dev: 0)  # noqa: ARG005
    return state


@pytest.mark.parametrize(
    ("c", "c0", "match"),
    [
        (256, 4, "multiple of 8"),
        (256, 136, r"136 \+ 128 <= 256"),
        (256, -8, "multiple of 8"),
        (120, 0, r"0 \+ 128 <= 120"),
    ],
)
def test_conv_fused_rejects_bad_channel_offset(fake_cutlass, c, c0, match):
    buf = torch.zeros((1, c, 8, 8), dtype=torch.half).contiguous(memory_format=CL)
    with pytest.raises(RuntimeError, match=match):
        cnn_kernels.conv_fused(_conv(), _x(), None, None, 0, out=(buf, c0))
    assert fake_cutlass["ran"] == []


def test_conv_fused_rejects_misfit_buffers(fake_cutlass):
    m, x = _conv(), _x()
    nchw = torch.zeros((1, 256, 8, 8), dtype=torch.half)
    with pytest.raises(RuntimeError, match="channels-last fp16"):
        cnn_kernels.conv_fused(m, x, None, None, 0, out=(nchw, 0))
    small = torch.zeros((1, 256, 4, 8), dtype=torch.half).contiguous(memory_format=CL)
    with pytest.raises(RuntimeError, match="channels-last fp16"):
        cnn_kernels.conv_fused(m, x, None, None, 0, out=(small, 0))
    buf = torch.zeros((1, 256, 8, 8), dtype=torch.half).contiguous(memory_format=CL)
    other = torch.zeros((1, 384, 8, 8), dtype=torch.half).contiguous(memory_format=CL)
    with pytest.raises(RuntimeError, match="out2"):
        cnn_kernels.conv_fused(m, x, None, None, 0, out=(buf, 0), out2=(other, 0))
    res = torch.zeros((1, 128, 8, 8), dtype=torch.half).contiguous(memory_format=CL)
    with pytest.raises(RuntimeError, match="`res` with `out`"):
        cnn_kernels.conv_fused(m, x, None, None, 3, out=(buf, 0), res=res)
    with pytest.raises(RuntimeError, match="res must be"):
        cnn_kernels.conv_fused(m, x, None, None, 3, res=res[:, :64])
    assert fake_cutlass["ran"] == []
    assert cnn_kernels.conv_fused(m, x, None, None, 0, out=(buf, 128)) is buf  # a valid offset runs


def test_conv_fused_fallback_is_per_shape(fake_cutlass):
    m = _conv()
    fake_cutlass["reject"].add((8, 8))
    assert cnn_kernels.conv_fused(m, _x(8, 8), None, None, 0) is None
    assert m._fuse  # the module stays marked for the kernel
    assert not cnn_kernels.fuse_ok(m, 8, 8)
    assert cnn_kernels.fuse_ok(m, 16, 8)
    assert cnn_kernels.conv_fused(m, _x(16, 8), None, None, 0) is not None  # another size keeps the kernel
    assert cnn_kernels.conv_fused(m, _x(8, 8), None, None, 0) is None  # the rejected size is not retried
    assert fake_cutlass["ran"] == [(16, 8)]


def test_conv_fused_runs_a_batch_one_launch_per_image(monkeypatch):
    """N images: N launches on `x[i]`, each writing image i of `y` / `out2` and reading image i of `res`."""
    calls = []

    def run(_cfg, x, _w, _hw, e, **_):
        calls.append((x, e.c, e.z, e.rh))
        return True

    monkeypatch.setattr(cnn_kernels, "cutlass", run)
    monkeypatch.setattr(cnn_kernels, "fused_cfg", lambda p: 0)  # noqa: ARG005
    m, x = _conv(), torch.zeros((3, 16, 8, 8), dtype=torch.half).contiguous(memory_format=CL)
    res = torch.zeros((3, 128, 8, 8), dtype=torch.half).contiguous(memory_format=CL)
    y = cnn_kernels.conv_fused(m, x, None, None, 3, res=res)
    assert y.shape == (3, 128, 8, 8)
    assert [(c[0].data_ptr(), c[1], c[2]) for c in calls] == [
        (x[i].data_ptr(), res[i].data_ptr(), y[i].data_ptr()) for i in range(3)
    ]
    calls.clear()
    buf, buf2 = (torch.zeros((3, 256, 8, 8), dtype=torch.half).contiguous(memory_format=CL) for _ in range(2))
    assert cnn_kernels.conv_fused(m, x, None, None, 0, out=(buf, 8), out2=(buf2, 8)) is buf
    assert [(c[2], c[3]) for c in calls] == [(buf[i, 8].data_ptr(), buf2[i, 8].data_ptr()) for i in range(3)]
    with pytest.raises(RuntimeError, match=r"\(3, C, 8, 8\)"):
        cnn_kernels.conv_fused(m, x, None, None, 0, out=(buf[:1], 8))
    with pytest.raises(RuntimeError, match=r"res must be"):
        cnn_kernels.conv_fused(m, x, None, None, 3, res=res[:1])


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize(("k", "stride"), [(64, 1), (128, 2)])
def test_conv_fused_batch_matches_single_images(k, stride):
    """A batch through cutlass_conv equals the images one at a time (act 1 and the residual tail act 3)."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda")
    cnn_kernels.load(dev)
    g = torch.Generator(device=dev).manual_seed(0)
    m = nn.Conv2d(32, k, 3, stride, 1).to(dev)
    m.weight.data = (torch.randn(m.weight.shape, device=dev, generator=g) / 17).half().contiguous(memory_format=CL)
    t = torch.randn(k, device=dev, generator=g) * 0.1
    x = torch.randn((2, 32, 37, 50), device=dev, generator=g).relu().half().contiguous(memory_format=CL)
    ho, wo = (37 - 1) // stride + 1, (50 - 1) // stride + 1
    res = torch.randn((2, k, ho, wo), device=dev, generator=g).half().contiguous(memory_format=CL)
    for act, r in ((1, None), (3, res)):
        got = cnn_kernels.conv_fused(m, x, None, t, act, res=r)
        one = [
            cnn_kernels.conv_fused(m, x[i : i + 1], None, t, act, res=None if r is None else r[i : i + 1])
            for i in (0, 1)
        ]
        assert got is not None
        assert all(o is not None for o in one)
        assert torch.equal(got, torch.cat(one))
        ref = F.conv2d(x.float(), m.weight.float(), t, stride, 1).relu()
        ref = ref if r is None else (ref + r.float()).relu()
        assert (got.float() - ref).abs().max() < 2e-2 * ref.abs().max()


def test_fs_cutlass_return_codes():
    kernels.reset_fallbacks()
    assert fs_cutlass._failed(1, "conv3d x", unsupported_ok=True) is False
    assert kernels.fallbacks() == {("fs_cutlass", "conv3d x"): 1}
    cases = [(1, "geometry not supported"), (-1, "unknown tile config"), (3, "CUDA launch error"), (7, "status 7")]
    for rc, match in cases:
        with pytest.raises(RuntimeError, match=f"fs_cutlass: conv x: {match}"):
            fs_cutlass._failed(rc, "conv x")
    with pytest.raises(RuntimeError, match="shared memory"):
        fs_cutlass._failed(2, "conv3d x", unsupported_ok=True)  # only "unsupported" may fall back
    kernels.reset_fallbacks()


@pytest.mark.gpu
@pytest.mark.parametrize("mag", [1.0, 40.0])
def test_attn_d384_large_qk_matches_fp32(mag):
    """q k^T rows above the fp16 range (|q k| up to ~1e5 at mag 40) stay finite and match an fp32 reference."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda")
    s2m2._K[0] = s2m2_kernels.load(dev)
    g = torch.Generator(device=dev).manual_seed(0)
    n, ln, d = 2, 200, 384
    qkv = torch.randn((n, ln, 3 * d), device=dev, generator=g) * mag
    qkv[:, :, :d] = qkv[:, :, d : 2 * d] + 0.1 * qkv[:, :, :d]  # q ~ k: large diagonal scores
    qkv = qkv.half()
    q, k, v = (qkv[:, None, :, i * d : (i + 1) * d] for i in range(3))
    k_sc = torch.einsum("nhld,nhmd->nhlm", q.float(), k.float())
    assert (k_sc.abs().max() > 65504) == (mag > 1)  # mag 40: the overflow regime of an unscaled fp16 sum
    o = s2m2._attn384(q, k, v)
    assert o is not False
    ref = torch.softmax(k_sc * d**-0.5, -1) @ v.float()
    assert torch.isfinite(o).all()
    err = (o.float() - ref).abs().max().item() / ref.abs().max().item()
    assert err < 2e-2, err


@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_instance_norm_normalises_each_sample(dev):
    """A batch of 2 (RT-MonSter++ stems: left and right) gets per-sample statistics (it used sample 0's for all)."""
    dt = torch.float32
    if dev == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        cnn_kernels.load(torch.device(dev))
        dt = torch.half
    g = torch.Generator().manual_seed(0)
    x = (
        torch.randn((2, 16, 12, 10), generator=g) * torch.tensor([1.0, 3.0]).view(2, 1, 1, 1)
        + torch.tensor([0, 2.0])[:, None, None, None]
    )
    ref = torch.nn.functional.instance_norm(x.to(dt).float(), eps=1e-5).relu()
    y = cnn_kernels.instance_norm(x.to(dev, dt).contiguous(memory_format=CL), 1e-5, cnn_kernels.ACT["relu"])
    assert (y.float().cpu() - ref).abs().max().item() < 1e-2


def test_hitnet_sampler_build_before_shared_cost_and_upsampling():
    from fastforks.stereo.models.hitnet.kernels import KernelsHITNet  # noqa: PLC0415
    from fastforks.stereo.models.hitnet.net.hitnet import upsample_hyp  # noqa: PLC0415

    launched = []
    lib = SimpleNamespace(symbols={"init_cost_f16"}, launch=lambda name, *_: launched.append(name))
    model = SimpleNamespace(k=lib)
    x = _x(c=16)
    KernelsHITNet.init_cost(model, x, x, 16)
    assert launched == ["init_cost_f16"]
    hyp = torch.rand(1, 16, 5, 11)
    assert torch.equal(KernelsHITNet.upsample_hyp(model, hyp, 2.0, 2.0), upsample_hyp(hyp, 2.0, 2.0))


@pytest.mark.parametrize(
    ("runs", "name", "blocks"), [(False, "flow_head_out_br", 20), (True, "flow_head_out_br_run", 2)]
)
def test_raft_stereo_flow_head_launch_geometry(runs, name, blocks):
    from fastforks.stereo.models.raft_stereo.kernels.engine import Engine  # noqa: PLC0415

    launched = []
    lib = SimpleNamespace(launch=lambda kernel, grid, *_: launched.append((kernel, grid)))
    weights = SimpleNamespace(t={"fh1": None}, fh2_w=None, fh2_b=None)
    model = SimpleNamespace(k=lib, W=weights, _flow_runs=runs, conv=lambda *_args, **_kwargs: None)
    x = torch.empty(5, 31, 16)
    Engine.flow_head(model, {"fh": x, "h0": x, "p2": 155, "h2": 5, "w2": 31, "coords": None})
    assert launched == [(name, (blocks, 1, 1))]


def test_segmentation_pruning_requires_both_exports(monkeypatch):
    from fastforks.kernels import seg_up  # noqa: PLC0415
    from fastforks.shared import seginfer  # noqa: PLC0415

    launched = []
    lib = SimpleNamespace(symbols={"up_prune_h"}, launch=lambda name, *_: launched.append(name))
    monkeypatch.setattr(seg_up, "load", lambda _: lib)
    monkeypatch.setattr(seginfer, "_prune", lambda _: True)
    seginfer._launch(torch.empty((1, 32, 4, 4), dtype=torch.float16), [(32, 32)], argmax=True)
    assert launched == ["up_argmax_h"]


def test_missing_kernel_reports_build_and_symbol():
    module = kernels.CubinModule.__new__(kernels.CubinModule)
    module.tag = "sample@abc:sm_120"
    module.signatures = {"existing": "p", "new": "pp"}
    module._funcs = {"existing": None}
    assert module.symbols == {"existing"}
    with pytest.raises(kernels.KernelUnavailableError, match="sample@abc:sm_120 does not export 'new'"):
        module.prepare("new")
