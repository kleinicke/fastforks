"""RIFE: the card's variants, the network on random weights, padding of odd sizes, timestep checks, export."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from fastforks import interpolation
from fastforks._core import registry
from fastforks._core.bench import synthetic_pair
from fastforks._core.cards import ModelCard
from fastforks._core.errors import InputError
from fastforks.interpolation.models.rife import model as rife
from fastforks.interpolation.models.rife.model import _interpolate
from fastforks.interpolation.models.rife.net import IFNet

if TYPE_CHECKING:
    from pathlib import Path

VARIANTS = {"rife-4.25": 32, "rife-4.26": 32, "rife-4.25-lite": 24}  # id -> channels of the last block


def test_card_variants() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("interpolation").values() if c.family == "rife"}
    assert sorted(cards) == sorted(VARIANTS)
    for vid, c4 in VARIANTS.items():
        card, variant = cards[vid]
        assert {**card.params, **variant.params}["c4"] == c4, vid
    assert interpolation.list_models(family="rife")[0] == "rife-4.25"  # upstream's recommended release first


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A checkpoint with random weights in the releases' layout (`module.` prefix, unused teacher keys)."""
    torch.manual_seed(0)
    sd = {f"module.{k}": v for k, v in IFNet().state_dict().items()}
    sd["module.teacher.conv0.0.weight"] = torch.zeros(1)  # training-only keys the releases carry
    path = tmp_path_factory.mktemp("rife") / "flownet.pkl"
    torch.save(sd, path)
    return path


def test_odd_size_is_padded_and_exports(weights: Path) -> None:
    model = interpolation.load("rife-4.25", weights=weights, device="cpu")
    a, b = synthetic_pair(67, 93, torch.device("cpu"), shift=3)  # zero padded to 128 x 128, cropped again
    out = model(a, b).frame
    assert out.shape == (1, 3, 67, 93)
    assert torch.isfinite(out).all()
    with torch.inference_mode():
        exported = model.module()(a, b)  # export does what the call does (time 0.5)
    torch.testing.assert_close(exported, out, rtol=0, atol=1e-5)


@pytest.mark.parametrize("timestep", [-0.1, 1.5, float("nan"), "0.5"])
def test_bad_timestep_is_rejected(weights: Path, timestep: object) -> None:
    model = interpolation.load("rife-4.25", weights=weights, device="cpu")
    a, b = synthetic_pair(32, 32, torch.device("cpu"))
    with pytest.raises(InputError, match="timestep"):
        model(a, b, timestep=timestep)


@pytest.mark.parametrize(("scales", "timestep"), [([16, 8, 4, 2, 1], 0.5), ([32, 16, 8, 4, 1], 0.3)])  # 4.25, lite
def test_reordered_forward_matches_upstream(scales: list[int], timestep: float) -> None:
    """The runners' forward (warps and resizes only where the blocks read them) is upstream `IFNet.forward`."""
    torch.manual_seed(0)
    net = IFNet().eval()
    a, b = synthetic_pair(128, 256, torch.device("cpu"), shift=5)
    x = torch.cat((a, b), 1)
    with torch.inference_mode():
        want = net(x, timestep, scales)[2][-1]
        got = _interpolate(net, x, timestep, scales)
        got_t = _interpolate(net, x, torch.full((1, 1, 1, 1), timestep), scales)  # the time as a tensor (CUDA graphs)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)
    torch.testing.assert_close(got_t, got, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_kernels_captures_its_graph(weights: Path) -> None:
    """The kernels runner replays a CUDA graph (its warp once copied a CPU scalar: every capture failed, ran eager)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    model = interpolation.load("rife-4.25", weights=weights, mode="kernels", device="cuda")
    graphs = model._runner.graphs
    a, b = synthetic_pair(128, 128, torch.device("cuda"), shift=3)
    frames = [model(a, b).frame for _ in range(8)]  # eager until the capture, then replays
    assert len(graphs.graphs) == 1
    assert not graphs._failed
    assert torch.isfinite(frames[-1]).all()
    torch.testing.assert_close(frames[-1], frames[-2], rtol=0, atol=0)  # replays
    model.release_graphs()


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.usefixtures("graph_lifecycle")
def test_hitnet_conv_leaky_convs_match_cudnn(weights: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Card listing `hitnet_conv`: the IFBlock convs of >= 32 channels run conv + bias (+ residual) + leaky as one."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    a, b = synthetic_pair(256, 384, torch.device("cuda"), shift=3)
    want = interpolation.load("rife-4.25", weights=weights, mode="kernels", device="cuda")(a, b).frame
    libs = ModelCard.kernel_libs_on
    monkeypatch.setattr(ModelCard, "kernel_libs_on", lambda card, device: (*libs(card, device), "hitnet_conv"))
    model = interpolation.load("rife-4.25", weights=weights, mode="kernels", device="cuda")
    fused = [dict(getattr(type(m), "_fastforks_methods", ())).get("forward") for m in model._runner.net.modules()]
    assert fused.count(rife._hc_res) == sum(isinstance(m, rife.ResConv) for m in model._runner.net.modules())  # c4 32
    assert rife._hc_leaky in fused
    got = model(a, b).frame
    assert (got - want).abs().mean() < 1e-3  # fp16 accumulation in both; only the summation order differs


def test_folded_residual_scale_survives_reload() -> None:
    """The CUDA fold happens in float32 on CPU. Saving and folding again must not apply the scale twice."""
    block = rife.ResConv(4)
    x = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        block.beta.copy_(torch.tensor([0.0, -0.5, 1.25, 2.0]).view_as(block.beta))
        expected = block(x)
        rife._fold_res_convs(block)
        torch.testing.assert_close(block(x), expected)
        reloaded = rife.ResConv(4)
        reloaded.load_state_dict(block.state_dict())
        torch.testing.assert_close(reloaded(x), block(x), rtol=0, atol=0)
        rife._fold_res_convs(reloaded)
        torch.testing.assert_close(reloaded.state_dict(), block.state_dict(), rtol=0, atol=0)


def test_grid_cache_matches_dense_pixels_and_holds_only_axes() -> None:
    dev = torch.device("cpu")
    axes = rife._GridCache(dense=False)
    dense = rife._GridCache(dense=True)
    for scale in (1, 2, 4, 8, 16):
        h, w = 64, 128
        y, x = rife._points(h, scale, dev), rife._points(w, scale, dev)
        grid, resize, units = rife._grids(h, w, scale, dev, axes)
        gx = torch.linspace(-1, 1, w)[x.long()]
        gy = torch.linspace(-1, 1, h)[y.long()]
        assert torch.equal(grid, torch.stack(torch.meshgrid(gx, gy, indexing="xy"), -1))
        assert torch.equal(units, torch.tensor([(w - 1) / 2, (h - 1) / 2]))
        if scale > 2:
            yy, xx = torch.meshgrid((y + 0.5) * (2 / h) - 1, (x + 0.5) * (2 / w) - 1, indexing="ij")
            assert torch.equal(resize, torch.stack((xx, yy), -1))
        else:
            assert resize is None
        first = rife._grids(h, w, scale, dev, dense)
        assert rife._grids(h, w, scale, dev, dense) is first
        torch.testing.assert_close(first, rife._grids(h, w, scale, dev, axes), rtol=0, atol=0)
    assert axes.dense is None
    assert not dense.axes
    for warp, up, units in axes.axes.values():
        assert all(t.ndim == 1 for t in (*warp, *(up or ()), units))


@pytest.mark.gpu
def test_eager_grid_cache_tracks_stream_and_size(weights: Path) -> None:
    model = interpolation.load("rife-4.25", weights=weights, mode="kernels", device="cuda", cuda_graphs=False)
    runner = model._runner
    x = torch.empty(1, 6, 128, 128, device="cuda")
    first = runner._grid_cache(x)
    assert first is not None
    assert runner._grid_cache(x) is first
    with torch.cuda.stream(torch.cuda.Stream()):
        other = runner._grid_cache(x)
        assert other is not None
        assert other is not first
        assert runner._grid_cache(x[:, :, :, :64]) is not other
    model.release_graphs()
    assert runner._grids is None


def test_interpolate_many_preserves_time_order_and_batching(weights: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One feature extraction per chunk, including duplicate times. No reuse after the call."""
    model = interpolation.load("rife-4.25", weights=weights, device="cpu")
    a, b = torch.rand(2, 3, 67, 93), torch.rand(2, 3, 67, 93)
    times = (0.75, 0, 0.75, 0.25, 1)
    monkeypatch.setattr(model._runner, "batch", 1)
    expected = [model(a, b, timestep=t) for t in times]
    sources = rife._sources
    calls = []

    def counted(net: IFNet, x: torch.Tensor) -> torch.Tensor:
        calls.append(x.shape)
        return sources(net, x)

    monkeypatch.setattr(rife, "_sources", counted)
    frames = model.interpolate_many(a, b, timesteps=times)
    assert len(calls) == 2
    for actual, want in zip(frames, expected, strict=True):
        assert (actual.model, actual.backend, actual.options) == (want.model, want.backend, want.options)
        assert torch.equal(actual.frame, want.frame)
    assert frames[0].frame.data_ptr() != frames[2].frame.data_ptr()
    out = model.interpolate_many(b[0], a[0], timesteps=[0.1, 0.5], outputs="numpy")
    assert len(calls) == 3
    assert isinstance(out[0].frame, np.ndarray)
    np.testing.assert_array_equal(out[0].frame, model(b[0], a[0], timestep=0.1).frame.numpy())
    assert torch.equal(model.interpolate_many(a, b, timesteps=(0.5,))[0].frame, model(a, b).frame)


def test_interpolate_many_validates_before_reading(weights: Path) -> None:
    model = interpolation.load("rife-4.25", weights=weights, device="cpu")
    for times in ((), 0.5, "12", [0.5, float("nan")], [0.2, 2.0], [1, -0.1], [float("inf")]):
        with pytest.raises(InputError, match="timestep"):
            model.interpolate_many("absent.png", "absent.png", timesteps=times)
