"""RIFE: the card's variants, the network on random weights, padding of odd sizes, timestep checks, export."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from fastforks import interpolation
from fastforks._core import registry
from fastforks._core.bench import synthetic_pair
from fastforks._core.errors import InputError, OptionsError
from fastforks.interpolation.models.rife import model as rife
from fastforks.interpolation.models.rife.model import _interpolate
from fastforks.interpolation.models.rife.net import IFNet
from fastforks.kernels import cudnn_hacc, ema_warp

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


@pytest.mark.parametrize(
    ("scales", "timestep"),
    [([16, 8, 4, 2, 1], 0.5), ([32, 16, 8, 4, 1], 0.3), ([32, 16, 8, 4, 2], 0.5)],  # 4.25, lite, flow_scale=0.5
)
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
    eager = interpolation.load("rife-4.25", weights=weights, mode="kernels", device="cuda", cuda_graphs=False)
    for pair in ((b, a), (a, b)):  # the network overwrites its input: every replay needs the images of its own call
        torch.testing.assert_close(
            model(*pair, timestep=0.3).frame, eager(*pair, timestep=0.3).frame, rtol=0, atol=1e-3
        )
    model.release_graphs()


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.usefixtures("graph_lifecycle")
def test_fused_leaky_convs_match_portable(weights: Path) -> None:
    """The IFBlock convs run conv + bias (+ residual) + leaky as one kernel each."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    a, b = synthetic_pair(256, 384, torch.device("cuda"), shift=3)
    want = interpolation.load("rife-4.25", weights=weights, mode="portable", device="cuda")(a, b).frame
    model = interpolation.load("rife-4.25", weights=weights, mode="kernels", device="cuda")
    fused = [dict(getattr(type(m), "_fastforks_methods", ())).get("forward") for m in model._runner.net.modules()]
    assert fused.count(rife._leaky_res) == sum(isinstance(m, rife.ResConv) for m in model._runner.net.modules())
    assert cudnn_hacc._sequential in fused
    got = model(a, b).frame
    assert (got - want).abs().mean() < 1e-3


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


def test_grids_are_upstreams_at_the_pixels_a_block_reads() -> None:
    dev = torch.device("cpu")
    cache: rife.GridCache = {}
    for scale in (1, 2, 4, 8, 16):
        h, w = 64, 128
        y, x = rife._points(h, scale, dev), rife._points(w, scale, dev)
        grid, resize, units = rife._grids(h, w, scale, dev, cache)
        gx = torch.linspace(-1, 1, w)[x.long()]
        gy = torch.linspace(-1, 1, h)[y.long()]
        assert torch.equal(grid, torch.stack(torch.meshgrid(gx, gy, indexing="xy"), -1))
        assert torch.equal(units, torch.tensor([(w - 1) / 2, (h - 1) / 2]))
        if scale > 2:
            yy, xx = torch.meshgrid((y + 0.5) * (2 / h) - 1, (x + 0.5) * (2 / w) - 1, indexing="ij")
            assert torch.equal(resize, torch.stack((xx, yy), -1))
        else:
            assert resize is None
        assert rife._grids(h, w, scale, dev, cache) is cache[scale]


@pytest.mark.gpu
def test_eager_grid_cache_tracks_stream_and_size(weights: Path) -> None:
    model = interpolation.load("rife-4.25", weights=weights, mode="portable", device="cuda")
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


def _flow_block_case(scales: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, int]]]:
    """Two pairs of 64 x 384 frames, their times and predictions with flows across the border at `scales`."""
    rng = torch.Generator("cuda").manual_seed(5)
    frames = torch.rand(4, 8, 64, 384, device="cuda", generator=rng).half().to(memory_format=torch.channels_last)
    frames[:, 7] = float("nan")  # never read
    time = torch.tensor([0.25, 0.75], device="cuda", dtype=torch.float16).view(2, 1, 1, 1)
    predictions = []
    for s in scales:
        z = torch.randn(2, 208, 16 // s + 1, 96 // s + 1, device="cuda", generator=rng).half()
        predictions.append((ema_warp.flow_prediction(z.contiguous(memory_format=torch.channels_last)), s))
    return frames, time, predictions


def _full_flow(predictions: list[tuple[torch.Tensor, int]]) -> torch.Tensor:
    up = [
        torch.nn.functional.interpolate(p[:, :4].float(), scale_factor=s, mode="bilinear") * s for p, s in predictions
    ]
    return torch.stack(up).sum(0)


def _warped(frames: torch.Tensor, flow: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    grid, _, units = rife._grids(*frames.shape[-2:], 1, frames.device, None)
    first, second = rife._warp(frames[:, :7].float().contiguous(), flow, grid, units).chunk(2)
    return first, second


@pytest.mark.gpu
@pytest.mark.parametrize(("before", "scale"), [((), 8), ((16,), 8), ((16, 8), 4), ((8, 4), 1), ((16, 8, 4, 2), 2)])
def test_flow_input_is_the_staged_block_input(before: tuple[int, ...], scale: int) -> None:
    """The fused kernel is upstream's: resize the predictions, warp both frames, concatenate, downscale."""
    frames, time, predictions = _flow_block_case(before)
    got = ema_warp.flow_input(frames, time, predictions, scale)
    t = time.expand(2, 1, 64, 384).float()
    if predictions:
        flow = _full_flow(predictions)
        first, second = _warped(frames, flow)
        last, s = predictions[-1]
        state = torch.nn.functional.interpolate(last[:, 4:13].float(), scale_factor=s, mode="bilinear")
        full = torch.cat((first, t, second, state, flow / scale, torch.zeros_like(flow)), 1)
    else:
        full = torch.cat((frames[:2, :7].float(), t, frames[2:, :7].float(), torch.zeros_like(t)), 1)
    want = full if scale == 1 else torch.nn.functional.interpolate(full, scale_factor=1 / scale, mode="bilinear")
    assert got.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got, want.half(), rtol=2e-3, atol=1e-3)


@pytest.mark.gpu
def test_flow_prediction_and_blend_match_the_staged_output() -> None:
    """The gather of the four phases is `PixelShuffle(2)(deconv(x))`; the blend is upstream's warp and lerp."""
    frames, _, predictions = _flow_block_case((16, 8, 4, 2))
    rng = torch.Generator("cuda").manual_seed(6)
    deconv = torch.nn.ConvTranspose2d(8, 52, 4, 2, 1).cuda().half()
    x = torch.randn(2, 8, 16, 96, device="cuda", generator=rng).half().to(memory_format=torch.channels_last)
    with torch.inference_mode():
        z = torch.nn.functional.conv2d(x, rife._parity_weight(deconv.weight), deconv.bias.repeat(4), padding=1)
        want = torch.nn.functional.pixel_shuffle(deconv.float()(x.float()), 2)
        last = ema_warp.flow_prediction(z)
        torch.testing.assert_close(last[:, :13].float(), want, rtol=0, atol=2e-3)
        assert not last[:, 13:].any()
        first, second = _warped(frames, _full_flow([*predictions, (last, 1)]))
        blend = torch.lerp(second[:, :3], first[:, :3], last[:, 4:5].float().sigmoid())
        got = ema_warp.flow_blend(frames, z, predictions)
    torch.testing.assert_close(got.float(), blend, rtol=0, atol=1e-3)


def test_flow_kernels_reject_other_layouts() -> None:
    frames = torch.zeros(2, 8, 64, 64, dtype=torch.float16)
    with pytest.raises(ValueError, match="channels-last FP16 frames"):
        ema_warp.flow_input(frames, frames[:1, :1, :1, :1], [], 4)
    with pytest.raises(ValueError, match="parity conv output"):
        ema_warp.flow_prediction(frames)


@pytest.mark.gpu
@pytest.mark.parametrize("variant", ["rife-4.25", "rife-4.25-lite"])  # 16 ... 1; 32 ... 4, 1 and 24 channels
def test_fused_forward_matches_the_portable_one(variant: str, tmp_path: Path) -> None:
    """All blocks: reordered input lanes, padded weights, summed predictions against float32 `_interpolate`."""
    torch.manual_seed(0)
    sd = {f"module.{k}": v for k, v in IFNet(c4=VARIANTS[variant]).state_dict().items()}
    path = tmp_path / "flownet.pkl"
    torch.save(sd, path)
    a, b = synthetic_pair(256, 384, torch.device("cuda"), shift=3)
    a, b = torch.cat((a, b)), torch.cat((b, a))
    want = interpolation.load(variant, weights=path, mode="portable", dtype="float32", device="cuda")
    model = interpolation.load(variant, weights=path, mode="kernels", device="cuda", cuda_graphs=False)
    torch.testing.assert_close(model(a, b, timestep=0.3).frame, want(a, b, timestep=0.3).frame, rtol=0, atol=4e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("flow_scale", [0.5, 0.25])
def test_fused_forward_matches_the_portable_one_at_a_flow_scale(flow_scale: float, weights: Path) -> None:
    a, b = synthetic_pair(500, 700, torch.device("cuda"), shift=3)
    want = interpolation.load(
        "rife-4.25", weights=weights, mode="portable", dtype="float32", device="cuda", flow_scale=flow_scale
    )
    model = interpolation.load("rife-4.25", weights=weights, mode="kernels", device="cuda", flow_scale=flow_scale)
    torch.testing.assert_close(model(a, b).frame, want(a, b).frame, rtol=0, atol=4e-3)


def test_flow_scale_pads_to_a_larger_multiple(weights: Path) -> None:
    model = interpolation.load("rife-4.25", weights=weights, device="cpu", flow_scale=0.5)
    padded, _ = model._runner.pad(torch.zeros(1, 3, 130, 256))
    assert padded.shape[-2:] == (256, 256)
    frame = torch.rand(3, 130, 200)
    assert model(frame, frame).frame.shape == frame.shape
    with pytest.raises(InputError, match="at least 32 px"):
        model(frame[:, :20], frame[:, :20])
    with pytest.raises(OptionsError, match="flow_scale"):
        interpolation.load("rife-4.25", weights=weights, device="cpu", flow_scale=0.3)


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
