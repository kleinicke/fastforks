"""SeedVR2: the card, the NF4 quantiser, the frame-wise causal convolution and its chunked memory (CPU)."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import fastforks.restoration
from fastforks._core import registry
from fastforks._core.errors import InputError
from fastforks.restoration.models.seedvr2.model import Noise, _clip_noise, _match_colours
from fastforks.restoration.models.seedvr2.net import dit, vae
from fastforks.restoration.models.seedvr2.net.fused_vae import ClipVAE, FusedVAE, upsample_weight, upsample_weights
from fastforks.restoration.models.seedvr2.net.vae import CausalConv3d, State
from fastforks.shared import host_blocks, nf4


def test_card_variants() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("restoration").values() if c.family == "seedvr2"}
    assert sorted(cards) == ["seedvr2-3b", "seedvr2-7b"]
    for vid, (card, variant) in cards.items():
        p = {**card.params, **variant.params}
        assert (p["scale"], p["variant"]) == (2, vid.removeprefix("seedvr2-"))
        assert 16 % p["scale"] == 0
        assert card.io.pad_multiple * p["scale"] % 16 == 0  # the padded, scaled frame is a multiple of 16


def test_nf4_quantize_picks_the_nearest_code() -> None:
    torch.manual_seed(0)
    w = torch.randn(48, 256).bfloat16()
    q, absmax = nf4.quantize(w, rows=20)  # several row chunks
    assert q.dtype == torch.uint8
    assert q.shape == (48 * 256 // 2,)
    assert absmax.shape == (48, 4)
    lut = nf4.pair_lut(nf4.code(torch.device("cpu")))
    got = nf4.dequant_lut(q, absmax, lut, 48).float()
    blocks = w.float().view(48, 4, 64)
    torch.testing.assert_close(absmax.float(), blocks.abs().amax(-1).bfloat16().float())
    cand = (nf4.code(torch.device("cpu")) * absmax.float()[..., None, None]).bfloat16().float()  # [48, 4, 1, 16]
    best = (blocks[..., None] - cand).abs().amin(-1).view(48, 256)
    assert torch.allclose((got - w.float()).abs(), best, atol=1e-2 * float(absmax.float().max()))
    exact = (nf4.code(torch.device("cpu"))[torch.randint(16, (8, 64))] * 2.0).bfloat16()  # code values x absmax 2
    exact[:, 0] = 2.0  # each block's absmax
    q, absmax = nf4.quantize(exact)
    assert torch.equal(nf4.dequant_lut(q, absmax, lut, 8), exact)


def test_nf4_quantize_needs_blocks_of_64() -> None:
    with pytest.raises(ValueError, match="multiple of 64"):
        nf4.quantize(torch.zeros(4, 96))


def _conv(kernel: int, stride: int, padding: int) -> CausalConv3d:
    torch.manual_seed(1)
    c = CausalConv3d(3, 5, kernel, stride, padding).to_empty(device="cpu")
    torch.nn.init.normal_(c.weight, std=0.2)
    torch.nn.init.normal_(c.bias)
    return c


@pytest.mark.parametrize(("kernel", "stride", "padding"), [(3, 1, 1), (3, 2, 0), (1, 1, 0)])
def test_causal_conv_framewise_and_chunked(kernel: int, stride: int, padding: int) -> None:
    """Frame-by-frame = one Conv3d over the replicate-padded clip; chunks with memory = the whole clip."""
    c = _conv(kernel, stride, padding)
    x = torch.randn(1, 3, 9, 6, 7)
    head = x[:, :, :1].expand(-1, -1, 2 * padding, -1, -1)
    want = F.conv3d(torch.cat([head, x], 2), c.weight, c.bias, (stride,) * 3, (0, padding, padding))
    with torch.no_grad():
        whole = c(x, State.DISABLED)
        first = c(x[:, :, :5], State.INITIALIZING)
        rest = c(x[:, :, 5:], State.ACTIVE)
    torch.testing.assert_close(whole, want)
    if stride == 1:
        torch.testing.assert_close(torch.cat([first, rest], 2), want)


def test_stream_and_resident_ram_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Streaming pins host RAM: a clearly too small free RAM is an error at load, not an OOM kill (CPU)."""
    monkeypatch.setattr(host_blocks, "available_host_bytes", lambda: 2**30)
    with pytest.raises(MemoryError, match="stream=False"):
        host_blocks.require_host_ram(8 * 2**30, "seedvr2-3b")
    monkeypatch.setattr(host_blocks, "available_host_bytes", lambda: 40 * 2**30)
    host_blocks.require_host_ram(8 * 2**30, "seedvr2-3b")
    monkeypatch.setattr(host_blocks, "available_host_bytes", lambda: None)  # unreadable: no check
    host_blocks.require_host_ram(8 * 2**30, "seedvr2-3b")


def test_windows_cudart_uses_a_loaded_handle_outside_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    handle = Mock(side_effect=[None, 42])
    runtime = Mock()
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(
        host_blocks.ctypes, "windll", SimpleNamespace(kernel32=SimpleNamespace(GetModuleHandleW=handle)), raising=False
    )
    monkeypatch.setattr(host_blocks.ctypes, "CDLL", runtime)
    assert host_blocks._windows_runtime() is runtime.return_value
    dll_name = "cudart64_13.dll"
    assert handle.call_args_list[-1] == call(dll_name)
    runtime.assert_called_once_with(dll_name, handle=42)


def test_choose_kept_takes_unpinned_blocks_then_spreads_the_rest() -> None:
    sizes = [10] * 8
    starts = [10 * i for i in range(8)]
    assert host_blocks.choose_kept(sizes, starts, 80, 0) == []
    assert host_blocks.choose_kept(sizes, starts, 80, 9) == []
    assert host_blocks.choose_kept(sizes, starts, 80, 40) == [1, 3, 5, 7]  # every other block
    assert host_blocks.choose_kept(sizes, starts, 80, 25) == [3, 7]
    assert host_blocks.choose_kept(sizes, starts, 80, 1000) == list(range(8))
    assert host_blocks.choose_kept(sizes, starts, 60, 20) == [6, 7]  # the pageable tail first
    assert host_blocks.choose_kept(sizes, starts, 60, 50) == [1, 3, 5, 6, 7]


@pytest.mark.gpu
def test_kept_blocks_match_the_streamed_ones() -> None:
    torch.manual_seed(0)
    specs = [
        {f"{i}.w": (torch.bfloat16, torch.Size((64, 32))), f"{i}.b": (torch.float32, torch.Size((7,)))}
        for i in range(5)
    ]
    data = {k: torch.randn(shape).to(dt) for spec in specs for k, (dt, shape) in spec.items()}
    hb = host_blocks.HostBlocks(specs, lambda k, dst: dst.copy_(data[k]), workers=3)  # filled from 3 threads
    device = torch.device("cuda")
    streams = (torch.cuda.current_stream(device), torch.cuda.Stream(device))
    for budget in (0, hb.sizes[0] * 2, hb.sizes[0] * 5, 0):
        kept = hb.keep(budget)
        assert kept == sum(hb.sizes[i] for i in hb.kept) <= budget
        for stream in streams:  # reuse the upload buffers and kept blocks from a second inference stream
            with torch.cuda.stream(stream):
                got = {k: v.cpu() for block in hb.run(device) for k, v in block.items()}
            assert got.keys() == data.keys()
            assert all(torch.equal(got[k], data[k]) for k in data)


def test_register_prefix_pins_what_the_os_allows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The OS page-locks at most `limit` bytes (Windows: about half of the RAM): the longest block prefix is pinned."""

    class Cudart:
        def __init__(self, limit: int) -> None:
            self.limit, self.held = limit, 0

        def cudaHostRegister(self, ptr: int, n: int, flags: int) -> int:  # noqa: ARG002, N802 - cudart's names
            if self.held or n > self.limit:
                return 2  # cudaErrorMemoryAllocation
            self.held = n
            return 0

        def cudaHostUnregister(self, ptr: int) -> int:  # noqa: ARG002, N802
            self.held = 0
            return 0

    ends = [10, 20, 30, 40, 50]
    for limit, pinned in ((60, 50), (50, 50), (49, 40), (35, 30), (10, 10), (9, 0)):
        fake = Cudart(limit)
        monkeypatch.setattr(host_blocks.torch.cuda, "cudart", lambda fake=fake: fake)
        monkeypatch.setattr(host_blocks, "_clear_last_error", lambda: None)
        assert host_blocks._register_prefix(0, ends) == pinned, limit
        assert fake.held == pinned  # exactly one registration left


@pytest.mark.gpu
def test_a_refused_registration_leaves_no_error() -> None:
    torch.cuda.init()
    buf = torch.empty(1 << 20, dtype=torch.uint8)
    cudart = torch.cuda.cudart()
    assert int(cudart.cudaHostRegister(buf.data_ptr(), buf.numel(), 0)) == 0
    try:
        assert int(cudart.cudaHostRegister(buf.data_ptr(), buf.numel(), 0)) != 0  # registered already
        host_blocks._clear_last_error()
        torch.cuda.empty_cache()
        assert torch.ones(1 << 20, device="cuda").sum().item() == 1 << 20
    finally:
        cudart.cudaHostUnregister(buf.data_ptr())


@pytest.mark.gpu
@pytest.mark.slow
def test_stream_false_is_bit_identical() -> None:
    """The resident path (`stream=False`) gives the streamed default's output bit for bit (3 B, small frame)."""
    x = torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(0)).mul(255).byte().permute(1, 2, 0).numpy()
    out = []
    for s in (True, False):
        model = fastforks.restoration.load("seedvr2-3b", mode="portable", device="cuda", stream=s)
        out.append(torch.as_tensor(model(x).image).clone())
        del model
        torch.cuda.empty_cache()
    assert torch.equal(*out)


@pytest.mark.gpu
def test_nf4_portable_tiles_preserve_scale_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nf4, "_PACKED_TILE", 256)
    q = torch.arange(13 * 64, device="cuda").to(torch.uint8).view(13, 64).t()
    scales = torch.linspace(0, 9, q.numel() // nf4.BLOCK * 2, device="cuda")
    lut = nf4.pair_lut(nf4.code(q.device))
    decoded = torch.nn.functional.embedding(q.int(), lut).reshape(-1, nf4.BLOCK)
    expected = (decoded * scales[:, None]).bfloat16().view(13, -1)
    torch.testing.assert_close(nf4.dequant_lut(q, scales, lut, 13), expected, atol=0, rtol=0)


def test_window_tables_of_the_last_sizes_only_are_kept() -> None:
    net = SimpleNamespace(plans={}, txt=torch.zeros(58, 1), cfg=SimpleNamespace(mm_rope=True))
    cpu = torch.device("cpu")
    for h in range(8, 20):
        last = dit.Transformer._plans(net, (1, h, 9), cpu)
        assert dit.Transformer._plans(net, (1, h, 9), cpu) is last
    assert [k[1] for k in net.plans] == [16, 17, 18, 19]


@pytest.mark.parametrize("temporal", [False, True])
def test_upsampler_of_one_frame_is_one_transposed_convolution(*, temporal: bool) -> None:
    torch.manual_seed(53)
    up = vae.Upsample3D(16, temporal=temporal).to_empty(device="cpu").float()
    up.upscale_conv.reset_parameters()
    up.conv.reset_parameters()
    x = torch.randn(1, 16, 1, 5, 7)
    weight = upsample_weight(up.upscale_conv.weight.sum(2), up.upscale_conv.bias, up.conv.weight.sum(2))
    ones = torch.ones(1, 8, 5, 7)
    with torch.inference_mode():
        got = F.conv_transpose2d(torch.cat((x[:, :, 0], ones), 1), weight, up.conv.bias, stride=2, padding=1)
        torch.testing.assert_close(got, up(x, State.DISABLED)[:, :, 0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("temporal", [False, True])
def test_upsampler_of_a_clip_is_one_transposed_convolution(*, temporal: bool) -> None:
    """After the first frame: the frames before it and the new one as a volume, padded by 2 in time."""
    torch.manual_seed(54)
    up = vae.Upsample3D(16, temporal=temporal).to_empty(device="cpu").float()
    up.upscale_conv.reset_parameters()
    up.conv.reset_parameters()
    x = torch.randn(1, 16, 4, 5, 7)
    t = 1 + temporal
    rest, second = upsample_weights(up.upscale_conv.weight, up.upscale_conv.bias, up.conv.weight)
    volume = torch.cat((x, torch.ones(1, 8, 4, 5, 7)), 1)
    with torch.inference_mode():
        want = up(x, State.DISABLED)
        for weight, a, b in ((rest, 1, 4), (second, 0, 2)) if temporal else ((rest, 0, 4),):
            got = F.conv_transpose3d(volume[:, :, a:b], weight, up.conv.bias, stride=(t, 2, 2), padding=(2, 1, 1))
            start = 1 + 2 * a if temporal else 2
            torch.testing.assert_close(got, want[:, :, start : start + got.shape[2]], atol=1e-5, rtol=1e-5)


def _random_vae(device: str) -> vae.VAE:
    torch.manual_seed(5)
    net = torch.nn.ModuleDict({"encoder": vae.Encoder(), "decoder": vae.Decoder()}).to_empty(device=device)
    for m in net.modules():
        if isinstance(m, torch.nn.Conv3d | torch.nn.Linear | torch.nn.GroupNorm):
            m.reset_parameters()
    return vae.VAE(net.state_dict())


def test_vae_of_a_clip_streams_the_whole_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Encoding in pieces and decoding frame by frame give the layers' result on the whole clip."""
    monkeypatch.setattr(vae, "CHANNELS", (32, 32, 32, 32))
    net = _random_vae("cpu")
    x, z = torch.rand(1, 3, 9, 16, 24) * 2 - 1, torch.randn(3, 2, 3, 16)
    with torch.inference_mode():
        for got, whole in (
            (net.encode(x, torch.zeros(1, 16, 3, 2, 3)) / vae.SCALE, net.encoder(x, State.DISABLED)[0, :16]),
            (net.decode(z)[0], net.decoder((z / vae.SCALE).permute(3, 0, 1, 2)[None], State.DISABLED)[0]),
        ):
            want = whole.permute(1, 2, 3, 0) if got.shape[-1] == 16 else whole
            torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.gpu
def test_fused_vae_of_a_clip_matches_the_plain_one() -> None:
    plain = _random_vae("cuda")
    fused = ClipVAE(plain)
    x = torch.rand(1, 3, 9, 80, 112, device="cuda") * 2 - 1
    eps = torch.randn(1, 16, 3, 10, 14, device="cuda")

    def relative_rms(got: torch.Tensor, want: torch.Tensor) -> float:
        """Every frame's error (bf16 against float16) relative to the result's spread; the largest."""
        dims = [d for d in range(want.ndim) if d != (2 if want.ndim == 5 else 0)]
        return float(((got.float() - want.float()).square().mean(dims).sqrt() / want.float().std()).max())

    with torch.inference_mode():
        z = plain.encode(x, eps)
        assert relative_rms(fused.encode(x, eps), z) < 0.01
        want = plain.decode(z)
        for _ in range(2):  # a clip leaves nothing behind for the next one
            assert relative_rms(fused.decode(z), want) < 0.01


def test_windows_share_the_noise_of_their_common_latents() -> None:
    noise, size, cpu = Noise(666), (2, 3), torch.device("cpu")
    first = _clip_noise(noise, 0, 21, 21, size, cpu)
    assert all(torch.equal(a, b) for a, b in zip(first, Noise(666)((6, *size), cpu), strict=True))
    second = _clip_noise(noise, 16, 21, 21, size, cpu)  # latents 4 ... 9
    third = _clip_noise(noise, 32, 9, 21, size, cpu)  # 8 ... 10
    for (a, b, c), time in zip(zip(first, second, third, strict=True), (2, 0), strict=True):
        assert (a.shape[time], b.shape[time], c.shape[time]) == (6, 6, 3)
        assert torch.equal(a.narrow(time, 4, 2), b.narrow(time, 0, 2))
        assert torch.equal(b.narrow(time, 4, 2), c.narrow(time, 0, 2))
        assert not torch.equal(b.narrow(time, 4, 1), b.narrow(time, 5, 1))


def test_colours_follow_the_input() -> None:
    source = torch.full((1, 3, 96, 160), 0.5)
    detail = torch.rand(1, 3, 96, 160) * 0.1
    frame = 0.3 + detail
    _match_colours(frame, source)
    assert float((frame.mean((2, 3)) - 0.5).abs().max()) < 2e-3
    assert float((frame - frame.mean()).std()) > 0.8 * float(detail.std())


@pytest.mark.parametrize(("frames", "starts"), [(1, [0]), (9, [0]), (10, [0, 4]), (13, [0, 4]), (14, [0, 4, 8])])
def test_video_blends_overlapping_windows(frames: int, starts: list[int]) -> None:
    """A stub that returns its input plus the window's start: every frame once, in order, ramps between windows."""
    model = object.__new__(fastforks.restoration.RestorationModel)
    model.device = torch.device("cpu")
    model.variant = SimpleNamespace(ref="stub@1")
    model.backend, model.options = None, {}
    model._check_size = lambda _: None
    model._session = contextlib.nullcontext
    calls = []

    def run(x: torch.Tensor, *, tile: int | None, clip: tuple[int, int]) -> dict[str, torch.Tensor]:
        assert tile is None
        calls.append((clip, len(x)))
        return {"image": x * 255 + 100 * clip[0]}

    model._run = run
    model._runner = SimpleNamespace(clip_step=4, mask=None)
    clip = [np.full((4, 6, 3), i, np.uint8) for i in range(frames)]
    out = [float(r.image.mean()) for r in model.video(clip, window=9, overlap=5)]
    assert calls == [((s, 9), min(9, frames - s)) for s in starts]
    assert len(out) == frames
    if frames > 9:
        want = [i + (0 if i < 4 else 400 * min(1, (i - 3) / 6)) for i in range(8)]
        np.testing.assert_allclose(out[:8], want, rtol=1e-5)
    else:
        np.testing.assert_allclose(out, range(frames), atol=1e-4)
    for bad in ({"window": 8}, {"window": 1}, {"overlap": 4}, {"overlap": 0}, {"window": 9, "overlap": 9}):
        with pytest.raises(InputError, match=r"overlap|window"):
            model.video(clip, **bad)
    with pytest.raises(InputError, match="frame 1 is"):
        next(model.video([clip[0], np.zeros((5, 6, 3), np.uint8)]))


@pytest.mark.gpu
def test_fused_vae_matches_the_plain_one_on_one_frame() -> None:
    torch.manual_seed(5)
    net = torch.nn.ModuleDict({"encoder": vae.Encoder(), "decoder": vae.Decoder()}).to_empty(device="cuda")
    for m in net.modules():
        if isinstance(m, torch.nn.Conv3d | torch.nn.Linear | torch.nn.GroupNorm):
            m.reset_parameters()
    plain = vae.VAE(net.state_dict())
    fused = FusedVAE(plain)
    x = torch.rand(1, 3, 1, 80, 112, device="cuda") * 2 - 1
    eps = torch.randn(1, 16, 1, 10, 14, device="cuda")
    with torch.inference_mode():
        z = plain.encode(x, eps)
        torch.testing.assert_close(fused.encode(x, eps).float(), z, atol=0.02 * float(z.std()), rtol=0.02)
        want = plain.decode(z)
        off = (fused.decode(z).float() - want) / want.std()
    assert off.abs().max() <= 0.06  # measured 0.04 to 0.05; the bf16 network 0.19 to 0.24
    assert off.square().mean().sqrt() <= 0.01


@pytest.mark.gpu
@pytest.mark.parametrize("frames", [1, 3])
def test_group_norm_in_bf16_matches_the_float32_norm_rounded(frames: int) -> None:
    torch.manual_seed(2)
    x = torch.randn(2, 28, frames, 19, 17, device="cuda", dtype=torch.bfloat16) * 3 + 1
    norm = torch.nn.GroupNorm(7, 28, device="cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        norm.weight.copy_(torch.randn_like(norm.weight))
        norm.bias.copy_(torch.randn_like(norm.bias))
        actual = vae.group_norm(norm, x, upcast=True, silu=True)
        frame = [
            F.group_norm(x[:, :, i].float(), 7, norm.weight.float(), norm.bias.float(), norm.eps).bfloat16()
            for i in range(frames)
        ]
        expected = F.silu(torch.stack(frame, 2))
    # one bf16 rounding; an Orin's norm is 0.036 off the exact one, 0.029 rounded once (values up to 8.5)
    atol = 2**-5 if torch.cuda.get_device_properties(0).is_integrated else 1e-6
    torch.testing.assert_close(actual, expected, atol=atol, rtol=2**-7)


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("pixels", [None, 2 * 64 * 64, 1])
def test_shared_tile_groups_keep_order(batch: int, pixels: int | None) -> None:
    """Edge tiles retain their shape and row-major blending order."""
    x = torch.arange(batch * 3 * 101 * 225).reshape(batch, 3, 101, 225)
    groups = []

    def run(tiles):
        groups.append([tuple(t.shape) for t in tiles])
        return tiles

    class Tiles:
        _runner = SimpleNamespace(tile_batch=4, batch_pixels=pixels, run_tiles=run)
        _tiles = fastforks.restoration.RestorationModel._tiles

        def _pass(self, part):
            return part

        def _prepare_pass(self, part):
            return part, lambda y: y

    packed = list(Tiles()._tiles(x, 64))
    if batch == 1 and pixels != 1:
        assert any(len(set(g)) > 1 for g in groups)
        assert all(len(g) <= 4 and (not pixels or sum(h * w for _, _, h, w in g) <= pixels) for g in groups)
    else:
        assert not groups
    Tiles._runner.tile_batch = 1
    serial = list(Tiles()._tiles(x, 64))
    for (a, b, y), (i, j, expected) in zip(packed, serial, strict=True):
        assert (a, b) == (i, j)
        assert torch.equal(y, expected)


def test_seedvr2_groups_bound_padded_pixels() -> None:
    """Pack a pair that benefits from reuse, respect exact capacity and isolate oversized tiles."""
    from fastforks.restoration.models.seedvr2.model import Kernels  # noqa: PLC0415

    sizes = [(384, 640), (384, 640), (384, 768), (1024, 1024), *[(32, 32)] * 9]
    tiles = [torch.empty(1, 3, h, w, device="meta") for h, w in sizes]
    groups = []

    class Recorder:
        tile_batch = 8
        run_tiles = Kernels.run_tiles

        def _group(self, parts):
            groups.append(len(parts))
            return parts

    assert Kernels.batch_pixels == 2 * 384 * 640 + 384 * 768
    result = Recorder().run_tiles(tiles)
    assert groups == [3, 1, 8, 1]
    assert all(x is y for x, y in zip(tiles, result, strict=True))


@pytest.mark.gpu
@pytest.mark.slow
def test_independent_images_share_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Independent images and tiles use the same noise and attention as one public call per image."""
    model = fastforks.restoration.load("seedvr2-3b", mode="kernels", device="cuda", stream=True)
    x = torch.rand(3, 3, 55, 71, generator=torch.Generator().manual_seed(7))
    serial = torch.stack([model(image).image for image in x])
    count = 0
    upload = host_blocks.HostBlocks._upload

    def track(group: host_blocks.HostBlocks, i: int, j: int) -> None:
        nonlocal count
        count += 1
        upload(group, i, j)

    monkeypatch.setattr(host_blocks.HostBlocks, "_upload", track)
    assert torch.equal(serial, model(x).image)
    assert count == len(model._streamed_blocks[0])
    wide = torch.cat(list(x), dim=-1)
    tiled = model(wide, tile=64).image
    monkeypatch.setattr(model._runner, "tile_batch", 1)
    assert torch.equal(tiled, model(wide, tile=64).image)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize(("variant", "stream"), [("seedvr2-3b", True), ("seedvr2-7b", False)])
def test_nf4_group_reuses_expansions(variant: str, *, stream: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the public batch and uneven tiles to individual NF4 calls, including a nondefault seed."""
    from fastforks.kernels import nf4 as cuda_nf4  # noqa: PLC0415

    model = fastforks.restoration.load(variant, mode="kernels", device="cuda", stream=stream, quant="nf4", seed=17)
    x = torch.rand(3, 3, 55, 71, generator=torch.Generator().manual_seed(7))
    calls = 0
    expand = cuda_nf4.dequant

    def track(q: torch.Tensor, absmax: torch.Tensor, code: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return expand(q, absmax, code, out)

    monkeypatch.setattr(cuda_nf4, "dequant", track)
    grouped = model(x).image
    count = calls
    calls = 0
    with monkeypatch.context() as serial:
        serial.setattr(model._runner, "_share_single", lambda: False)
        expected = torch.stack([model(image).image for image in x])
    assert 0 < count < calls
    torch.testing.assert_close(grouped, expected, rtol=0, atol=0)
    wide = torch.cat(list(x), dim=-1)
    tiled = model(wide, tile=64).image
    monkeypatch.setattr(model._runner, "tile_batch", 1)
    monkeypatch.setattr(model._runner, "_share_single", lambda: False)
    torch.testing.assert_close(tiled, model(wide, tile=64).image, rtol=0, atol=0)
