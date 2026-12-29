"""Bounds of the kernels: conv destinations and the attn_d384 fp16 QK range."""

from __future__ import annotations

import contextlib
import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastforks._core import kernels
from fastforks._optimize import conv_ops
from fastforks.kernels import (
    cfnet_volume,
    cfs,
    gru_conv,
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


def _map(c, h=8, w=8, n=1):
    return torch.zeros((n, c, h, w), dtype=torch.half).contiguous(memory_format=CL)


@pytest.fixture
def lib(monkeypatch):
    """The conv libraries replaced by a stub: nothing may be launched."""

    def fail(*_):
        raise AssertionError

    return SimpleNamespace(conv_fused=fail, deconv=fail, epilogue=fail, gru_conv=fail)


def test_convs_reject_misfit_destinations(monkeypatch, lib):
    """A slice that starts or ends off a multiple of 8 channels, another size, layout or type, two row strides."""
    monkeypatch.setattr(conv_ops, "_conv", lambda _: lib)
    monkeypatch.setattr(conv_ops, "current_stream", lambda: None)
    monkeypatch.setattr(conv_ops, "tile", lambda *_, **__: 0)
    x, wide = _map(16), _map(256)
    w = torch.zeros((128, 16, 3, 3), dtype=torch.half).contiguous(memory_format=CL)
    run = functools.partial(conv_ops.conv_fused, x, w, None, None, (1, 1), (1, 1), 0)
    nchw = torch.zeros((1, 128, 8, 8), dtype=torch.half)
    for out in (wide[:, 4:132], wide[:, 136:], nchw, _map(128, 4), wide[:, :128].float(), _map(132)[:, :128]):
        with pytest.raises(ValueError, match="out must be"):
            run(out=out)
    with pytest.raises(ValueError, match="same row stride"):
        run(out=wide[:, :128], copy=_map(384)[:, :128])
    for extra in ((128, torch.zeros(1, 8, 8)), (0, torch.zeros(1, 8, 7)), (0, torch.zeros(1, 8, 8).half())):
        with pytest.raises(ValueError, match="extra needs"):
            run(out=wide[:, :128], extra=extra)


def test_transposed_convs_reject_misfits(monkeypatch, lib):
    """Another number of channels, size, layout or type; a slice off the 8 channels; no output row."""
    monkeypatch.setattr(conv_ops, "_conv", lambda _: lib)
    monkeypatch.setattr(conv_ops, "current_stream", lambda: None)
    w, half = torch.zeros((16, 24, 4, 4), dtype=torch.half), torch.half
    conv, x, wide = conv_ops.Deconv(w, (1, 1), (2, 2)), _map(16), _map(48, 16, 16)
    for bad in (
        {"x": _map(8)},
        {"x": x.float()},
        {"x": _map(16, 0)},
        {"bias": torch.zeros(16, dtype=half)},
        {"bias": torch.zeros(24)},
        {"res": _map(24)},
        {"res": _map(24, 16, 16).float()},
        {"out": _map(24, 16, 15)},
        {"out": wide[:, 4:28]},
        {"out": wide[:, :24].float()},
        {"out": torch.zeros((1, 24, 16, 16), dtype=half)},
        {"scale": torch.zeros(16)},
        {"shift": torch.zeros(24, dtype=half)},
    ):
        with pytest.raises(ValueError, match=r"Deconv|scale and shift"):
            conv(**({"x": x} | bad))
    for c, pad, stride in ((12, 1, 2), (16, 4, 2), (16, 1, 0)):
        with pytest.raises(ValueError, match="do not fit"):
            conv_ops.Deconv(w[:c], (pad, pad), (stride, stride))


def test_gru_convs_reject_misfit_buffers(monkeypatch, lib):
    monkeypatch.setattr(gru_conv, "current_stream", lambda: None)
    conv = gru_conv.GruConv.__new__(gru_conv.GruConv)
    conv.lib = lib
    x, w, h = _map(64), torch.zeros((64, 64, 3, 3), dtype=torch.half).contiguous(memory_format=CL), _map(32)
    for bad in ({"h": _map(40)}, {"z": _map(32, 4)}, {"rh": _map(32).float()}, {"rh": _map(48)[:, 4:36]}):
        with pytest.raises(ValueError, match="gru_conv"):
            conv.gates(x, w, **({"h": h, "z": h, "rh": h} | bad))
    with pytest.raises(ValueError, match="gru_conv"):
        conv.gates(x, w, h, h, h, bias=torch.zeros(64, dtype=torch.half))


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


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1, 4])
def test_s2m2_convex_upsampling_of_a_channel_view(scale):
    """The mask is a 9-channel view of the fused convolution's 16: same result as softmax and 3x3 sum in float32."""
    dev = torch.device("cuda")
    s2m2._K[0] = s2m2_kernels.load(dev)
    g = torch.Generator(device=dev).manual_seed(0)
    h, w = 37, 53
    x = torch.rand((1, 3, h, w), device=dev, generator=g) * 100
    wide = torch.randn((1, 16, scale * h, scale * w), device=dev, generator=g).half().contiguous(memory_format=CL)
    near = F.unfold(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3).view(3, 9, h, w)
    near = near.repeat_interleave(scale, -2).repeat_interleave(scale, -1)
    want = (near * wide[:, :9].float().softmax(1)).sum(1)[None]
    torch.testing.assert_close(s2m2._convex_up(x, wide[:, :9], scale), want, rtol=1e-5, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("layout", [CL, torch.contiguous_format])
def test_instance_norm_normalises_each_sample(layout):
    """A batch of 2 (RT-MonSter++ stems: left and right) gets per-sample statistics (it used sample 0's for all)."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    cnn_kernels.load(torch.device("cuda"))
    g = torch.Generator().manual_seed(0)
    x = (
        torch.randn((2, 16, 12, 10), generator=g) * torch.tensor([1.0, 3.0]).view(2, 1, 1, 1)
        + torch.tensor([0, 2.0])[:, None, None, None]
    )
    ref = torch.nn.functional.instance_norm(x.half().float(), eps=1e-5).relu()
    x = x.to("cuda", torch.half).contiguous(memory_format=layout)
    y = cnn_kernels.instance_norm(x, 1e-5, cnn_kernels.ACT["relu"])
    assert (y.float().cpu() - ref).abs().max().item() < 1e-2


def test_missing_kernel_reports_build_and_symbol():
    module = kernels.CubinModule.__new__(kernels.CubinModule)
    module.tag = "sample@abc:sm_120"
    module.signatures = {"existing": "p", "new": "pp"}
    module._funcs = {"existing": None}
    assert module.symbols == {"existing"}
    with pytest.raises(kernels.KernelUnavailableError, match="sample@abc:sm_120 does not export 'new'"):
        kernels.PreparedLaunch(module, "new")


@pytest.mark.gpu
def test_large_arguments_never_reach_the_driver_in_a_capture() -> None:
    """A Jetson's driver crashes the process there: the launch raises, and the models do without a graph."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    device = torch.device("cuda:0")
    module = cfs.load(device)
    x = torch.zeros(1, 28, device=device, dtype=torch.half)
    qkv = torch.zeros(3, 1, 4, 1, 8, device=device, dtype=torch.half)
    args = (x, 1, *qkv, *[0.0] * (len(module.signatures["tao_qkv"]) - 5))
    module.launch("tao_qkv", (1, 1, 1), (128, 1, 1), *args)
    assert module.records("tao_qkv") != torch.cuda.get_device_properties(device).is_integrated
    refused = (
        contextlib.nullcontext() if module.records("tao_qkv") else pytest.raises(RuntimeError, match="cannot record")
    )
    with torch.cuda.stream(torch.cuda.Stream()):
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        x.zero_()  # PyTorch warns of an empty graph
        try:
            with refused:
                module.launch("tao_qkv", (1, 1, 1), (128, 1, 1), *args)
        finally:
            graph.capture_end()


def test_raft_stereo_flow_head_launch_geometry() -> None:
    """A warp takes 16 pixels of a row, a block 8 warps."""
    from fastforks.stereo.models.raft_stereo.kernels.engine import Engine  # noqa: PLC0415

    launched = []
    lib = SimpleNamespace(launch=lambda kernel, grid, *_: launched.append((kernel, grid)))
    weights = SimpleNamespace(fh1_b=None, fh2_w=None, fh2_b=None)
    model = SimpleNamespace(k=lib, W=weights, conv=lambda *_args, **_kwargs: None)
    x = torch.empty(5, 31, 16)
    Engine.flow_head(model, {"fh": x, "h0": x, "h2": 5, "w2": 31, "coords": None})
    assert launched == [("flow_head_out_br_run", (2, 1, 1))]
