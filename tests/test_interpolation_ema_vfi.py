"""EMA-VFI: the card's variants, the forward against vendored upstream on random weights, TTA, padding, export."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from fastforks import interpolation
from fastforks._core import registry
from fastforks._core.bench import synthetic_pair
from fastforks.interpolation.models.ema_vfi import kernels as ema_kernels
from fastforks.interpolation.models.ema_vfi import model as ema
from fastforks.interpolation.models.ema_vfi.model import (
    Kernels,
    Params,
    _attention,
    _config,
    _constants,
    _depadded,
    _frame,
    _interpolate,
    _padded,
    _rolled,
    _warp,
    _warp_pair,
    _window_index,
)
from fastforks.interpolation.models.ema_vfi.net import MotionFormer, MultiScaleFlow
from fastforks.interpolation.models.ema_vfi.net.feature_extractor import (
    MotionFormerBlock,
    window_partition,
    window_reverse,
)
from fastforks.interpolation.models.ema_vfi.net.warplayer import warp
from fastforks.kernels import ema_vfi, ema_warp

if TYPE_CHECKING:
    from pathlib import Path

SMALL = Params(
    width=16, depths=(2, 2, 2, 2, 2), window=7, middle_only=True, tta=False, cuda_graphs=False, flow_scale=1.0
)


def test_card_variants() -> None:
    cards = {v.id for c, v in registry.cards("interpolation").values() if c.family == "ema_vfi"}
    assert cards == {"ema-vfi", "ema-vfi-small", "ema-vfi-t", "ema-vfi-small-t"}


@pytest.fixture(scope="module")
def net() -> MultiScaleFlow:
    torch.manual_seed(0)
    backbone, flow = _config(SMALL)
    return MultiScaleFlow(MotionFormer(**backbone), **flow).eval()


@pytest.mark.parametrize("size", [(64, 96), (96, 160)])  # 1/16: 4x6 (padded to 7x7 windows), 6x10 (+ shifts)
def test_forward_matches_upstream(net: MultiScaleFlow, size: tuple[int, int]) -> None:
    """`_interpolate` (masks per shape, one attention product, float32 flow) is the vendored upstream forward."""
    a, b = synthetic_pair(*size, torch.device("cpu"), shift=3)
    with torch.inference_mode():
        want = net(torch.cat((a, b), 1), timestep=0.3)[3]
        got = _interpolate(net, a, b, torch.full((1, 1, 1, 1), 0.3), {})
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.mark.parametrize("flow_scale", [0.5, 0.25])
def test_flow_scale_is_upstream_hr_inference(net: MultiScaleFlow, flow_scale: float) -> None:
    """The flow and mask of the resized pair, enlarged, with the features of the full-size one (`hr_inference`)."""
    a, b = synthetic_pair(128, 256, torch.device("cpu"), shift=3)
    imgs = torch.cat((a, b), 1)

    def resized(x: torch.Tensor, s: float) -> torch.Tensor:
        return torch.nn.functional.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)

    with torch.inference_mode():
        seen: list[tuple[torch.Tensor, ...]] = []
        hook = net.unet.register_forward_pre_hook(lambda _, args: seen.append(args))
        net(resized(imgs, flow_scale), 0.3)
        hook.remove()
        mask, flow = (resized(x, 1 / flow_scale) for x in seen[0][4:6])
        flow = flow / flow_scale
        warped = warp(a, flow[:, :2]), warp(b, flow[:, 2:4])
        refined = net.unet(a, b, *warped, mask, flow, *net.warp_features(net.feature_bone(a, b)[0], flow))
        merged = warped[0] * mask.sigmoid() + warped[1] * (1 - mask.sigmoid())
        want = (merged + refined[:, :3] * 2 - 1).clamp(0, 1)
        got = _interpolate(net, a, b, torch.full((1, 1, 1, 1), 0.3), {}, flow_scale=flow_scale)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


def test_tta_is_upstream_fast_tta(net: MultiScaleFlow) -> None:
    """`tta`: the mean of the pair and its 180-degree rotation (flipped back), as upstream `fast_TTA`."""
    a, b = synthetic_pair(64, 96, torch.device("cpu"), shift=3)
    t = torch.full((1, 1, 1, 1), 0.5)
    with torch.inference_mode():
        x = torch.cat((a.flip(1), b.flip(1)), 1)  # upstream BGR
        p = net(torch.cat((x, x.flip(2, 3))), timestep=0.5)[3]
        want = ((p[:1] + p[1:].flip(2, 3)) / 2).flip(1)
        got = _frame(net, (a, b), t, {}, tta=True)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory, net: MultiScaleFlow) -> Path:
    """A checkpoint with random weights in upstream's layout (DDP `module.` prefixes)."""
    path = tmp_path_factory.mktemp("ema") / "ema-vfi-ours_small.pkl"
    torch.save({f"module.{k}": v for k, v in net.state_dict().items()}, path)
    return path


def test_odd_size_is_padded_and_exports(weights: Path) -> None:
    model = interpolation.load("ema-vfi-small", weights=weights, device="cpu")
    a, b = synthetic_pair(71, 101, torch.device("cpu"), shift=3)  # replicate padded to 96 x 128 (centred), cropped
    out = model(a, b).frame
    assert out.shape == (1, 3, 71, 101)
    assert torch.isfinite(out).all()
    with torch.inference_mode():
        exported = model.module()(a, b)
    torch.testing.assert_close(exported, out, rtol=0, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(("dtype", "channels", "width"), [(torch.float32, 3, 31), (torch.float16, 16, 4099)])
def test_paired_warps_match_grid_sample(dtype: torch.dtype, channels: int, width: int) -> None:
    """Fractional motion, border clamping, batch offsets and odd widths match the staged float32 warp."""
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(341)
    frames = torch.randn(4, channels, 9, width, device=device, dtype=dtype, generator=rng)
    if dtype == torch.float32:
        frames = frames.contiguous(memory_format=torch.channels_last)
    # A noncontiguous slice matches the flow head's view of a tensor with a fifth (mask) channel.
    flow = torch.randn(2, 5, 9, width * 2, device=device, generator=rng).mul_(20)[:, :4, :, ::2]
    actual = ema_warp.pair(frames[:2], frames[2:], flow)
    joined = torch.full((2, 8 + 2 * channels, 9, width), 11, device=device, dtype=dtype)
    joined = joined.contiguous(memory_format=torch.channels_last)
    ema_warp.pair_into(frames[:2], frames[2:], flow, joined[:, 8:])
    reference = _warp_pair(frames[:2], frames[2:], flow)
    torch.testing.assert_close(joined[:, 8:], torch.cat(reference, 1).to(dtype), atol=0, rtol=0)
    assert (joined[:, :8] == 11).all()
    for a, r in zip(actual, reference, strict=True):
        assert a.is_contiguous(memory_format=torch.channels_last)
        torch.testing.assert_close(a, r.to(dtype), atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("dtype", "channels", "offset"),
    [
        (torch.float16, 32, 4),
        (torch.float16, 16, 2),
        (torch.float32, 7, 1),
    ],
)
def test_warp_into_output_rows(dtype: torch.dtype, channels: int, offset: int) -> None:
    """Check packed and scalar writes into a channel slice, including the neighbouring channels."""
    rng = torch.Generator("cuda").manual_seed(65)
    image = torch.randn(2, channels, 77, 91, device="cuda", dtype=dtype, generator=rng)
    image = image.contiguous(memory_format=torch.channels_last)
    flow = torch.randn(2, 2, 77, 91, device="cuda", generator=rng).mul_(10)
    out = torch.full((2, channels + 8, 23, 91), 11, device="cuda", dtype=torch.float16)
    out = out.contiguous(memory_format=torch.channels_last)
    destination = out[:, offset : offset + channels]
    ema_warp.write_rows(image, flow, destination, 13)
    expected = _warp(image, flow)[:, :, 13:36].half()
    torch.testing.assert_close(destination, expected, atol=0, rtol=0)
    assert (out[:, :offset] == 11).all()
    assert (out[:, offset + channels :] == 11).all()


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
@pytest.mark.parametrize("options", [{"tta": True}, {"flow_scale": 0.5}])
def test_replay_with_other_frames_matches_eager_and_portable(weights: Path, options: dict) -> None:
    """A replay with a new time and reversed frames equals the eager pass, and float32 PyTorch up to rounding."""
    model = interpolation.load("ema-vfi-small", weights=weights, device="cuda", mode="kernels", **options)
    exact = interpolation.load(
        "ema-vfi-small", weights=weights, device="cuda", mode="portable", dtype="float32", **options
    )
    runner = model._runner
    assert isinstance(runner, Kernels)
    assert runner.graphs is not None
    a, b = synthetic_pair(128, 192, torch.device("cuda"), shift=3)
    with torch.inference_mode():
        for _ in range(4):  # capture the graph on the initial pair
            model(a, b, timestep=0.5)
        assert runner.graphs.graphs
        t = torch.full((1, 1, 1, 1), 0.25, device=a.device)
        with model._session():  # the call's own layer norms; the model itself would halve the interval
            actual = runner(b, a, 0.25)["frame"]
            reference = runner._eager(b, a, t)
            both = runner.frames(b, a, (0.25, 0.5))
        want = exact._runner(b, a, 0.25)["frame"]
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    torch.testing.assert_close(both[0], reference, atol=0, rtol=0)
    torch.testing.assert_close(actual, want, atol=4e-3, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(("dim", "heads", "each"), [(64, 2, 8), (128, 4, 16)])
@pytest.mark.parametrize(("h", "w", "shift"), [(14, 21, 0), (14, 21, 3), (9, 12, 3), (4, 6, 0), (20, 34, 3)])
def test_attention_kernel_matches_the_block(dim: int, heads: int, each: int, h: int, w: int, shift: int) -> None:  # noqa: PLR0913, PLR0917
    """Padding, shift and masks inside of the kernel equal upstream's windows, frame by frame."""
    torch.manual_seed(0)
    blk = MotionFormerBlock(dim, heads * each, heads, window_size=7, shift_size=shift, qkv_bias=True).cuda().eval()
    x = torch.randn(4, h * w, dim, device="cuda")
    with torch.inference_mode():
        cor_win, mask = _constants(blk, (4, h, w), x, None)
        xw = window_partition(_rolled(_padded(x.view(4, h, w, dim), (7, 7)), (shift, shift), -1), (7, 7))
        xn = blk.norm1(xw)
        blk.attn.proj, blk.attn.motion_proj = torch.nn.Identity(), torch.nn.Identity()
        want = _attention(blk.attn, xn, xn.roll(len(xn) // 2, 0), cor_win, mask)
        size = -(-h // 7) * 7, -(-w // 7) * 7
        want = [_depadded(_rolled(window_reverse(y, (7, 7), *size), (shift, shift), 1), h, w, (7, 7)) for y in want]
        pad, xn = ema_kernels._padding_token(blk), blk.norm1(x)
        projections = blk.attn.q(xn), blk.attn.kv(xn), blk.attn.cor_embed(ema_kernels._positions(h, w, x, {})), pad
        got = ema_vfi.attention(*(p.half() for p in projections), (h, w), shift)
    for y, r in zip(got, want, strict=True):
        torch.testing.assert_close(y.float().view(r.shape), r, atol=4e-3, rtol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize(("scale", "first"), [(16, True), (8, True), (8, False), (4, False)])
def test_flow_kernels_match_the_head(net: MultiScaleFlow, scale: int, *, first: bool) -> None:
    """A head's input, the update of flow and mask and the warps, against `MultiScaleFlow.forward`'s operations."""
    rng = torch.Generator("cuda").manual_seed(0)

    def rand(*shape: int) -> torch.Tensor:
        fmt = torch.channels_last if len(shape) == 4 else torch.contiguous_format
        return torch.randn(shape, device="cuda", generator=rng).contiguous(memory_format=fmt)

    def resized(x: torch.Tensor, s: float) -> torch.Tensor:
        return torch.nn.functional.interpolate(x, scale_factor=s, mode="bilinear", align_corners=False)

    h, w = 6, 10
    full = h * scale, w * scale
    motions, features = [rand(4, h * w, 64).half() for _ in range(2)], rand(4, 128, h, w).half()
    frames, t = (rand(2, 3, *full), rand(2, 3, *full)), torch.tensor([0.25, 0.7], device="cuda").view(2, 1, 1, 1)
    old = (
        None if first else ema_vfi.Flow(rand(2, 4, *full) * 5, rand(2, 1, *full), rand(2, 3, *full), rand(2, 3, *full))
    )
    got = ema_vfi.head_input(motions, features, t, frames, old, scale)
    m = torch.cat([x.view(4, h, w, 64).permute(0, 3, 1, 2) for x in motions], 1).float()
    x = net.block[0].upsample(torch.cat((t * m[:2], (1 - t) * m[2:], features[:2].float(), features[2:].float()), 1))
    maps = [*frames] if old is None else [*frames, old.warped0, old.warped1, old.mask, old.flow * 4 / scale]
    want = torch.cat((x, *(resized(y, 4 / scale) if scale != 4 else y for y in maps)), 1)
    assert got.shape[1] % 8 == 0
    assert not got[:, want.shape[1] :].any()
    torch.testing.assert_close(got[:, : want.shape[1]].float(), want, atol=5e-3, rtol=1e-3)

    y = rand(2, 8, 4 * h, 4 * w).half()
    up = resized(y.float(), scale / 4) if scale != 4 else y.float()
    flow, mask = up[:, :4] * (scale / 4), up[:, 4:5]
    if old is not None:
        flow, mask = flow + old.flow, mask + old.mask
    new = ema_vfi.flow_step(y, frames, old)
    torch.testing.assert_close(new.flow, flow, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(new.mask, mask, atol=1e-5, rtol=1e-5)
    for warped, r in zip((new.warped0, new.warped1), _warp_pair(*frames, new.flow), strict=True):
        torch.testing.assert_close(warped, r, atol=1e-5, rtol=1e-5)

    f = rand(4, 16, *full).half()
    got = ema_vfi.refine_input(frames, new, f)
    zeros = torch.zeros(2, ema_vfi.REFINE_PAD, *full, device="cuda")
    parts = *frames, new.warped0, new.warped1, new.mask, zeros, new.flow, *_warp_pair(f[:2], f[2:], new.flow)
    torch.testing.assert_close(got, torch.cat(parts, 1).half(), atol=0, rtol=1e-3)

    residual = rand(2, 3, *full).half()
    want = torch.lerp(new.warped1, new.warped0, new.mask.sigmoid()) + 2 * residual.float().sigmoid() - 1
    torch.testing.assert_close(ema_vfi.blend(residual, new), want.clamp(0, 1), atol=1e-5, rtol=0, check_stride=False)


@pytest.mark.parametrize(("channels", "at"), [(49, 13), (49, 49), (70, 0), (64, 5)])
def test_pad_input_inserts_zero_channels(channels: int, at: int) -> None:
    """A conv padded at `at` on an input with zeros inserted there gives the original conv's output."""
    torch.manual_seed(0)
    conv = torch.nn.Conv2d(channels, 16, 3, 2, 1)
    x = torch.randn(1, channels, 12, 10)
    with torch.no_grad():
        want = conv(x)
        ema_kernels.pad_input(conv, at)
        got = conv(torch.cat((x[:, :at], x.new_zeros(1, conv.in_channels - channels, 12, 10), x[:, at:]), 1))
    assert conv.in_channels % 8 == 0
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    ("h", "w", "window", "shift"),
    [
        (14, 21, (7, 7), (0, 0)),
        (14, 21, (7, 7), (3, 3)),
        (9, 12, (7, 7), (3, 3)),
        (4, 6, (7, 7), (0, 0)),
        (10, 13, (4, 4), (2, 2)),
    ],
)
def test_window_gathers_match_partition(h: int, w: int, window: tuple[int, int], shift: tuple[int, int]) -> None:
    """The CUDA path's token gathers equal pad + roll + window_partition and window_reverse + roll + crop."""
    x = torch.randn(2, h, w, 5)
    src, pad, inv = _window_index(h, w, window, shift)
    got = x.view(2, h * w, 5).index_select(1, src)
    if pad is not None:
        got.index_fill_(1, pad, 0)
    xp = _rolled(_padded(x, window), shift, -1)
    want = window_partition(xp, window)
    assert torch.equal(got.view(want.shape), want)
    back = _depadded(_rolled(window_reverse(want, window, *xp.shape[1:3]), shift, 1), h, w, window)
    assert torch.equal(got.view(2, -1, 5).index_select(1, inv).view(x.shape), back)
    assert torch.equal(back, x)


@pytest.mark.parametrize("tta", [True, False])
def test_many_with_augmentation(weights: Path, *, tta: bool) -> None:
    model = interpolation.load("ema-vfi-small", weights=weights, device="cpu", tta=tta)
    a, b = synthetic_pair(71, 101, torch.device("cpu"))
    times = (0.7, 0.5, 0.1)
    for result, t in zip(model.interpolate_many(a, b, timesteps=times), times, strict=True):
        assert torch.equal(result.frame, model(a, b, timestep=t).frame)


def test_tables_of_many_sizes_do_not_pile_up() -> None:
    cache: dict = {}
    built = []
    for size in range(100):
        ema._cached(cache, (size,), lambda: built.append(1) or (torch.zeros(1), None))
    assert len(cache) == ema._TABLES
    ema._cached(cache, (99,), lambda: pytest.fail("the newest one is kept"))
    assert len(built) == 100
