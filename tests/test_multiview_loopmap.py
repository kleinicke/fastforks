"""LoopMap fixed-step inference and camera reordering on a small architecture."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from fastforks import BackendUnavailableError, multiview
from fastforks.kernels import flash_hacc, key_sampling
from fastforks.multiview._weights import assign_inference_weights, pack_autocast_projections
from fastforks.multiview.models.loopmap import model as port
from fastforks.multiview.models.loopmap.net.layers.attention import LinearKMaskedBias
from fastforks.multiview.models.loopmap.sampled import Sampler


@pytest.mark.parametrize(("steps", "chunk_tokens"), [(1, 0), (3, 0), (3, 8192)])
def test_fixed_step_outputs_match_the_upstream_loop(tmp_path, monkeypatch, steps, chunk_tokens):
    build = partial(
        port.LoopMap,
        patch_size=16,
        embed_dim=64,
        depth=4,
        num_heads=4,
        register_attention_block_indices=[1],
        cached_layer_indices=(0, 1, 2, 3),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        reference = build().eval()
        with torch.no_grad():
            for name, parameter in reference.named_parameters():
                if name.endswith(".gamma"):
                    parameter.fill_(0.1)
            reference.token_fusion.weight.add_(0.05 * torch.randn_like(reference.token_fusion.weight))
            camera_out = [layer for layer in reference.camera_head.modules() if isinstance(layer, torch.nn.Linear)][-1]
            camera_out.bias[3] += 1
            camera_out.bias[7:9] += 1
        images = torch.rand(3, 3, 32, 48)
    path = tmp_path / "weights.safetensors"
    save_file(reference.state_dict(), path)
    monkeypatch.setattr(port, "LoopMap", build)
    model = multiview.load(
        "loopmap", device="cpu", weights=path, long_side=48, max_steps=steps, cutoff=0.0, chunk_tokens=chunk_tokens
    )
    if chunk_tokens:
        reference.memory_efficient_inference = port.MemoryEfficientInference(chunk_tokens=chunk_tokens)
        assert model._runner.encoded_scene is None
        assert model._runner.encoded_video_window is None
    order = [2, 0, 1]
    result = model(images, reference=2)
    with torch.inference_mode():
        expected = reference(images[order][None], stopping=port.AdaptiveStoppingConfig(max_steps=steps, cutoff=0.0))
    torch.testing.assert_close(result.depth[order], expected.depth[0])
    torch.testing.assert_close(result.cam_to_world[2], torch.eye(4), atol=1e-5, rtol=0)

    # Reordering the same views reuses patches but must rebuild the camera and register tokens.
    groups = [(0, 1, 2), (2, 0, 1), (2, 1, 0)]
    with torch.inference_mode():
        uncached = model.reconstruct_groups(images, groups, cache_mb=0)
        cached = model.reconstruct_groups(images, groups, cache_mb=1)
        for actual, baseline in zip(cached, uncached, strict=True):
            for name in ("depth", "intrinsics", "cam_to_world"):
                torch.testing.assert_close(getattr(actual, name), getattr(baseline, name), atol=0, rtol=0)

    if chunk_tokens:
        return

    # Image-only patch tokens can be stored in input order. Rebuild the first-view camera and register
    # tokens when the same images are used in another order, in both fixed and adaptive refinement.
    runner = model._runner
    assert isinstance(runner, port.Portable)
    with torch.inference_mode():
        patches = runner.net.image_encoder(images[None])
        for cutoff in (0.0, 0.25):
            runner.stopping = port.AdaptiveStoppingConfig(max_steps=steps, cutoff=cutoff)
            normal = runner(images[order])
            cached = runner._predict(images[order], encode=lambda _batch: patches[order])
            for key, value in normal.items():
                torch.testing.assert_close(cached[key], value, atol=0, rtol=0)


def test_packing_preserves_masked_bias_arithmetic_and_norm_precision():
    def network():
        return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8), LinearKMaskedBias(8, 24))

    source = network().state_dict()
    source["2.bias_mask"].fill_(0.75)
    with torch.device("meta"):
        target = network()
    pack_autocast_projections(target)
    assign_inference_weights(target, source.copy(), torch.device("cpu"), ())
    for name, actual in target.state_dict().items():
        dtype = torch.bfloat16 if name in {"0.weight", "0.bias", "2.weight"} else torch.float32
        assert torch.equal(actual, source[name].to(dtype))
        assert actual.dtype == dtype


def test_offload_retains_requested_decodes_before_stopping_is_possible(monkeypatch):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(307)
        net = port.LoopMap(
            embed_dim=64, depth=4, num_heads=4, register_attention_block_indices=[1], cached_layer_indices=(0, 1, 2, 3)
        ).eval()
    net.memory_efficient_inference = port.MemoryEfficientInference(host_offload_above_patches=0)
    images = torch.rand(1, 2, 3, 32, 48, generator=torch.Generator().manual_seed(307))
    cfg = port.AdaptiveStoppingConfig(max_steps=4, cutoff=100.0, patience=2)
    modes = []
    refine = net.refine_latent_once

    def observe(*args, retained_outputs="dense"):
        modes.append(retained_outputs)
        return refine(*args, retained_outputs=retained_outputs)

    with torch.inference_mode():
        monkeypatch.setattr(net, "refine_latent_once", observe)
        actual = net(images, stopping=cfg, decode_steps=[1])
        assert modes[:3] == ["dense", "none", "dense"]
        monkeypatch.setattr(net, "refine_latent_once", lambda *args, **_kwargs: refine(*args, retained_outputs="dense"))
        baseline = net(images, stopping=cfg, decode_steps=[1])
    assert actual.stop_steps == baseline.stop_steps
    for a, b in zip(
        (actual.depth, actual.pose_enc, actual.signals, *actual.decoded[1]),
        (baseline.depth, baseline.pose_enc, baseline.signals, *baseline.decoded[1]),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.gpu
def test_offloaded_step_preserves_cached_prefix_and_latent():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(127)
        net = port.LoopMap(
            embed_dim=64, depth=4, num_heads=4, register_attention_block_indices=[1], cached_layer_indices=(0, 1, 2, 3)
        ).eval()
    net.memory_efficient_inference = port.MemoryEfficientInference(host_offload_above_patches=0)
    net.cuda()
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        images = torch.rand(1, 2, 3, 32, 48, device="cuda")
        replay = net.initialize_latent_state(images)
        original = replay.original_tokens.clone()
        latent = None
        for keep in ("none", "dense", "camera"):
            expected, start, reference = net.refine_latent_once(images, replay, latent, retained_outputs=keep)
            actual, prefix, latent = port._offloaded_step(net, images, replay, latent, retained_outputs=keep)
            assert prefix == start
            assert latent.device.type == "cpu"
            torch.testing.assert_close(latent, reference, rtol=0, atol=0)
            for x, y in zip(actual, expected, strict=True):
                if y is None:
                    assert x is None
                else:
                    assert x is not None
                    assert x.device == y.device
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
            assert torch.equal(original, replay.original_tokens)


@pytest.mark.parametrize(("steps", "cutoff"), [(1, 0.2), (4, 0.0), (8, 0.2), (3, 0.2)])
def test_kernels_loop_stops_where_upstream_stops(monkeypatch, steps, cutoff):
    """The kernels runner has its own loop: as many passes as upstream's, and it decodes the last one."""
    net = port.LoopMap(
        embed_dim=64, depth=4, num_heads=4, register_attention_block_indices=[], cached_layer_indices=(0, 1, 2, 3)
    )
    start = net.patch_token_start
    images = torch.zeros(1, 2, 3, 32, 48)
    replay = port.LatentReplayInputs(torch.ones(1, 2, start + 6, 64))
    cfg = port.AdaptiveStoppingConfig(max_steps=steps, cutoff=cutoff)

    def latent(previous):
        """1, 1.5, 1.75, ...: the rule (twice the change) fires below 0.2 at the fifth pass."""
        return replay.original_tokens if previous is None else previous / 2 + 1

    def decoded(value):
        return value.expand(1, 2, 9), value.expand(1, 2, 32, 48)

    monkeypatch.setattr(net, "refine_latent_once", lambda _i, _r, z, **_k: ([latent(z).mean()], start, latent(z)))
    monkeypatch.setattr(net, "decode_refinement", lambda _i, out, _s: decoded(out[0]))
    expected = net(images, stopping=cfg, replay_inputs=replay)
    passes = []

    def alternate(z, rows, cols, *, dense):
        assert (rows, cols) == (2, 3)
        passes.append(dense)
        return ([z.mean().log()] if dense else [None]), z[:, :, :start], z

    runner = SimpleNamespace(
        stopping=cfg,
        net=SimpleNamespace(
            patch_size=16,
            patch_token_start=start,
            _fuse_tokens=lambda _original, z: latent(z),
            camera_head=lambda tokens, **_kw: tokens[0].mean().expand(1, 2, 9),
        ),
        blocks=SimpleNamespace(
            alternate=alternate, dense_chunk=1, dense_logits=lambda out, a, b, h, w: out[0].expand(b - a, 1, h, w)
        ),
    )
    pose, depth = port.Kernels._refine(runner, images, replay)
    assert len(passes) == expected.executed_steps
    assert passes[-1]
    torch.testing.assert_close(pose, expected.pose_enc)
    torch.testing.assert_close(depth, expected.depth)


@pytest.mark.parametrize("option", [{"offload": True}, {"chunk_tokens": 8192}])
def test_kernels_leave_the_memory_schedules_to_portable(option):
    params = port.Params(long_side=512, max_steps=4, cutoff=0.2, **{"offload": False, "chunk_tokens": 0, **option})
    with pytest.raises(BackendUnavailableError, match="portable"):
        port.Kernels(SimpleNamespace(params=params))


def test_loopmap_memory_schedules() -> None:
    base = (512, 32, 0.2)
    assert port.Params(*base, offload=False, chunk_tokens=0).schedule() is None
    for offload in (False, True):
        for chunk in (8192, 16384, 65536):
            config = port.Params(*base, offload=offload, chunk_tokens=chunk).schedule()
            assert config is not None
            assert config.chunk_tokens == chunk
            assert config.offloads(1) == offload
        with pytest.raises(port.OptionsError, match="8192"):
            port.Params(*base, offload=offload, chunk_tokens=8191).schedule()
    assert port.Params(*base, offload=True, chunk_tokens=0).schedule() == port.MemoryEfficientInference(
        host_offload_above_patches=0
    )


@pytest.mark.gpu
@pytest.mark.parametrize("offload", [False, True])
def test_chunked_step_reuses_first_projection(*, offload: bool) -> None:
    from fastforks.multiview.models.loopmap.net.layers.aggregator import Aggregator  # noqa: PLC0415

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 required")
    with torch.device("meta"):
        net = port.LoopMap()
    # Only the aggregator and token fusion participate in a replay step. Keep real block
    # widths and a partial second query chunk, including a cached register layer.
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        net.aggregator = Aggregator(depth=2, register_attention_block_indices=[1], cached_layer_indices=(0, 1)).cuda()
        net.aggregator.use_bf16 = True
        pack_autocast_projections(net.aggregator)
        net.token_fusion = torch.nn.Linear(2048, 1024, device="cuda")
        net.memory_efficient_inference = port.MemoryEfficientInference(
            chunk_tokens=8192, host_offload_above_patches=0 if offload else None
        )
        net.eval()
        for name, parameter in net.aggregator.named_parameters():
            if name.endswith(".gamma"):
                parameter.fill_(0.1)
        images = torch.empty(1, 16, 3, 256, 512, device="cuda")
        tokens = torch.randn(1, 16, 512 + net.patch_token_start, 1024, device="cpu" if offload else "cuda")
        original = tokens.clone()
        replay = port.LatentReplayInputs(tokens)
        latent = None
        for keep in ("none", "dense"):
            expected, start, reference = net.refine_latent_once(images, replay, latent, retained_outputs=keep)
            calls = []
            qkv = net.aggregator.inter_frame_blocks[0].attn.qkv
            hook = qkv.register_forward_hook(lambda _layer, args, _out, target=calls: target.append(args[0].shape[1]))
            try:
                actual, prefix, latent = port._chunked_step(net, images, replay, latent, retained_outputs=keep)
            finally:
                hook.remove()
            assert calls == [272, 8192, 272]
            assert start == prefix
            torch.testing.assert_close(latent, reference, rtol=0, atol=0)
            for x, y in zip(actual, expected, strict=True):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            assert torch.equal(original, tokens)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rotate_disposable_suffix(dtype):
    """Independent sine halves, noncontiguous storage and untouched prefix tokens."""
    x = torch.randn(2, 67, 4, 64, dtype=dtype).transpose(1, 2)
    prefix = 3
    before = x.clone()
    sin, cos = torch.randn(2, 64, 64, dtype=dtype)
    left, right = before[:, :, prefix:].chunk(2, -1)
    target = before[:, :, prefix:] * cos + torch.cat((-right, left), -1) * sin
    port.rotate_halves_(x[:, :, prefix:], sin, cos)
    torch.testing.assert_close(x[:, :, :prefix], before[:, :, :prefix], rtol=0, atol=0)
    torch.testing.assert_close(x[:, :, prefix:], target, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("dtype", [None, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_portable_attention_prepares_bf16_without_changing_projections(dtype, *, norm):
    """The SDPA inputs match ordinary autocast with and without normalization or patch rotation."""
    if not torch.cuda.is_bf16_supported():
        pytest.skip("requires BF16")
    layer = port.SelfAttention(256, 4, use_qk_norm=norm, device="cuda").cuda().eval()
    packed = torch.randn(3, 197, 3, 4, 64, dtype=torch.bfloat16, device="cuda")
    original = packed.clone()
    q, k, _ = packed.permute(2, 0, 3, 1, 4).unbind()
    rope = tuple(torch.randn(2, 192, 64, dtype=dtype, device="cuda")) if dtype is not None else None
    with torch.autocast("cuda", dtype=torch.bfloat16):
        want = layer.attention_qk(q, k, rope)
        got = port._portable_qk(layer, q, k, rope)
    torch.testing.assert_close(packed, original, rtol=0, atol=0)
    for x, y in zip(want, got, strict=True):
        torch.testing.assert_close(y, x.bfloat16(), rtol=0, atol=0)


def _clustered_tokens(views: int, tokens: int, heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = torch.Generator("cuda").manual_seed(0)
    n = views * tokens
    base = torch.randn(40, heads, 64, device="cuda", generator=rng)[torch.arange(n, device="cuda") * 7919 % 40]
    q, k, v = (torch.randn(n, heads, 64, device="cuda", generator=rng) for _ in range(3))
    return ((base + 0.6 * q) * 0.35).half(), (base + 0.6 * k).half(), (v + base).half()


@pytest.mark.gpu
def test_attend_equals_the_softmax_over_the_drawn_keys():
    q, k, v = (t[:, 0].contiguous() for t in _clustered_tokens(6, 50, 1))
    sizes = torch.tensor([130, 0, 1, 64, 105], device="cuda", dtype=torch.int32)
    order = torch.randperm(len(q), device="cuda").int()
    first = (sizes.cumsum(0) - sizes).int()
    counts = [1, 5, 64, 65, 200]
    index, weight = torch.zeros(5, 210, device="cuda", dtype=torch.int32), torch.zeros(5, 210, device="cuda")
    for row, n in enumerate(counts):
        index[row, :n] = torch.randperm(len(k), device="cuda")[:n].sort().values
        weight[row, : n // 2] = 3 * torch.rand(n // 2, device="cuda")
    stats = torch.tensor([[n, n // 2, 0] for n in counts], device="cuda", dtype=torch.float32)
    mass, shift = 0.1 * torch.rand(5, device="cuda"), 0.1 * torch.randn(5, 64, device="cuda")
    out = torch.full_like(q, torch.nan)
    key_sampling.attend(q, k, v, out, order, first, sizes, 130, (index, weight, stats), mass, shift)
    want = torch.empty_like(q, dtype=torch.float64)
    for row, n in enumerate(counts):
        at, keys = order[first[row] : first[row] + sizes[row]].long(), index[row, :n].long()
        p = torch.exp(q[at].double() @ k[keys].double().T) * torch.exp2(weight[row, :n].double())
        uncertain = (p * (weight[row, :n] > 0)).sum(1, keepdim=True)
        total = p.sum(1, keepdim=True) + uncertain * mass[row]
        want[at] = (p @ v[keys].double() + uncertain * shift[row]) / total
    torch.testing.assert_close(out.double(), want, rtol=0, atol=0.03)
    assert (out.double() - want).norm() < 0.005 * want.norm()


@pytest.mark.gpu
def test_sampled_attention_approximates_the_dense_one():
    views, tokens, heads, special = 90, 600, 2, 17
    q, k, v = _clustered_tokens(views, tokens, heads)
    dense = flash_hacc.attention(*(t.transpose(0, 1)[None] for t in (q, k, v)), scale=1.0)[0].transpose(0, 1)
    sampler = Sampler(views, tokens, special, 1)
    results = [
        sampler(q, k, v)[0].view_as(dense) for _ in range(3)
    ]  # the later ones start from the first one's centres
    for out in results:
        assert (out.float() - dense.float()).norm() < 0.03 * dense.float().norm()
    again = Sampler(views, tokens, special, 1)(q, k, v)[0].view_as(dense)
    assert (again.float() - results[0].float()).norm() < 1e-3 * dense.float().norm()  # seeded


@pytest.mark.parametrize(("views", "samples"), [(64, False), (65, True)])
def test_only_many_views_are_sampled_and_the_centres_are_released(views, samples):
    tokens = port.DENSE_TOKENS // 64
    kinds = ["global", "register", "global"]
    net = SimpleNamespace(aggregator=SimpleNamespace(inter_frame_attention_types=kinds), patch_token_start=17)
    seen = []
    runner = SimpleNamespace(net=net, _refine=lambda *_: seen.append(port._sampler.get()))
    replay = SimpleNamespace(original_tokens=torch.empty(1, views, tokens, 1))
    port.Kernels._endpoint(runner, torch.empty(1), replay)
    assert (seen[0] is not None) == samples
    assert not samples or (seen[0].count, seen[0].views, seen[0].layers) == (views, (tokens, 17), 2)
    assert port._sampler.get() is None
