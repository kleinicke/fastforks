"""MEMFOF: the card's variants, the network on random weights (batch, odd sizes, 2x scale), the kernel lookup."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from fastforks import flow
from fastforks._core import registry
from fastforks._core.bench import synthetic_pair
from fastforks.flow.models.memfof import model as memfof
from fastforks.flow.models.memfof.model import _compact_lookup, _kernel_lookup
from fastforks.flow.models.memfof.net import gma
from fastforks.flow.models.memfof.net.corr import CorrBlock
from fastforks.flow.models.memfof.net.model import MEMFOF

if TYPE_CHECKING:
    from pathlib import Path

TSKH = ["tartanair", "sceneflow", "sintel-flow", "kitti", "hd1k"]
VARIANTS = {
    "memfof": (0, TSKH),
    "memfof-kitti": (1, TSKH),
    "memfof-sintel": (1, TSKH),
    "memfof-spring": (0, [*TSKH, "spring"]),
}


def _pair(height: int, width: int, batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """A textured pair in [0, 1] on the CPU; item `i` of a batch moves by `4 * (i + 1)` px."""
    pairs = [synthetic_pair(height, width, torch.device("cpu"), shift=4 * (i + 1)) for i in range(batch)]
    return torch.cat([a for a, _ in pairs]), torch.cat([b for _, b in pairs])


def test_card_variants() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("flow").values() if c.family == "memfof"}
    assert sorted(cards) == sorted(VARIANTS)
    for vid, (scale, data) in VARIANTS.items():
        card, variant = cards[vid]
        assert list(variant.licence.get("training_data", card.licence.training_data)) == data, vid
        assert card.options["iters"] == 8, vid
        assert {**card.params, **variant.params}["scale"] == scale, vid
    assert set(flow.list_models()) >= set(VARIANTS)


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A checkpoint with random weights, as `load(weights=...)` takes it."""
    from safetensors.torch import save_file  # noqa: PLC0415

    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("memfof") / "random.safetensors"
    save_file({k: v.contiguous() for k, v in MEMFOF().state_dict().items()}, path)  # the authors' file layout
    return path


@pytest.mark.slow
def test_batch_odd_size_scale_and_export(weights: Path) -> None:
    model = flow.load("memfof", weights=weights, device="cpu", iters=1)
    a, b = _pair(259, 275, batch=2)  # the 256 px minimum, neither a multiple of 16: replicate padding, cropped again
    out = model(a, b).flow
    assert out.shape == (2, 2, 259, 275)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[1:], model(a[1:], b[1:]).flow, rtol=0, atol=1e-4)  # the items do not mix
    a, b = _pair(256, 288)
    with torch.inference_mode():
        exported = model.module()(a, b)  # export does what the call does
    torch.testing.assert_close(exported, model(a, b).flow, rtol=0, atol=1e-5)
    up = flow.load("memfof-kitti", weights=weights, device="cpu", iters=1)  # frames upsampled 2x
    assert up(a, b).flow.shape == (1, 2, 256, 288)


@pytest.mark.slow
def test_adjacent_frames_reuse_only_the_feature_encoder(weights: Path) -> None:
    """A second call using the same storage must read the images again."""
    model = flow.load("memfof", weights=weights, device="cpu", iters=1)
    a, b = _pair(259, 275, batch=2)
    frames = torch.cat((a, b))
    expected = model(frames[:-1].clone(), frames[1:]).flow
    seen: list[tuple[int, ...]] = []
    encoder = model._runner.net.fnet

    def count(_module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        seen.append(tuple(args[0].shape))

    with encoder.register_forward_pre_hook(count):
        actual = model(frames[:-1], frames[1:]).flow
        assert len(seen) == len(frames)
        frames.copy_(frames.flip(0))
        changed = model(frames[:-1], frames[1:]).flow
        assert len(seen) == 2 * len(frames)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(changed, model(frames[:-1].clone(), frames[1:]).flow, rtol=0, atol=0)


@pytest.mark.gpu
def test_attention_softmax_reuses_odd_cuda_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The contiguous attention matrix can be normalized in place even with odd rows."""
    attention = gma.Attention(16, 1, 16).eval().cuda().half()
    features = torch.randn(1, 16, 7, 147, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        expected = attention(features)
        monkeypatch.setattr(gma, "_SOFTMAX_MIN_BYTES", 1)
        softmax = gma.softmax_rows_
        calls = 0

        def checked_softmax(scores: torch.Tensor) -> torch.Tensor:
            nonlocal calls
            result = softmax(scores)
            assert result is scores
            calls += 1
            return result

        monkeypatch.setattr(gma, "softmax_rows_", checked_softmax)
        actual = attention(features)
    assert calls == 1
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(("height", "width", "batch"), [(17, 21, 2), (68, 120, 1)])  # odd cells; the 1080p cells
def test_kernel_lookup_matches_portable(height: int, width: int, batch: int) -> None:
    """The on-the-fly windows equal upstream's volume lookup (fp32) up to fp16 operands and output rounding."""
    from fastforks.kernels import raft_flow  # noqa: PLC0415

    torch.manual_seed(0)
    f1, f2 = (torch.randn(batch, 1024, height, width, device="cuda").half() for _ in range(2))
    coords = torch.randn(batch, 2, height, width, device="cuda") * 20  # windows far off and over the border
    coords += torch.stack(torch.meshgrid(torch.arange(width), torch.arange(height), indexing="xy")).cuda()
    want = CorrBlock(f1.float(), f2.float(), 4, 4)(coords)
    got = _kernel_lookup(raft_flow.load(torch.device("cuda")), f1, f2)(coords)
    assert got.shape == want.shape
    torch.testing.assert_close(got.float(), want, rtol=0, atol=4e-3)  # fp16 pooling and output of |corr| < 8


@pytest.mark.gpu
def test_cuda_upsample_forward_flow() -> None:
    from fastforks.kernels.flow_upsample import convex  # noqa: PLC0415

    flow_field = torch.randn(2, 2, 5, 7, device="cuda")
    info = torch.randn(2, 4, 5, 7, device="cuda")
    mask = torch.randn(2, 9 * 16**2, 5, 7, device="cuda", dtype=torch.float16)
    expected, _ = MEMFOF._upsample_data(None, flow_field, info, mask.float())
    torch.testing.assert_close(convex(flow_field, mask, 16), expected, rtol=1e-5, atol=4e-6)


def test_compact_lookup_keeps_fractional_coordinates() -> None:
    """Only pyramid storage rounds to half. Preserve the float32 grid, borders and offset order."""

    generator = torch.Generator().manual_seed(7)
    a, b = (torch.randn(2, 32, 17, 21, generator=generator).half() for _ in range(2))
    coords = torch.randn(2, 2, 17, 21, generator=generator) * 11 + 8
    block = CorrBlock(a.float(), b.float(), 4, 4)
    block.corr_pyramid = [x.half().float() for x in block.corr_pyramid]
    actual = _compact_lookup(4, 4, a, b)(coords)
    torch.testing.assert_close(actual, block(coords), rtol=0, atol=1e-5)


@pytest.mark.slow
def test_compact_lookup_uses_scaled_public_export(weights: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check dispatch after scaling without allocating either volume."""
    module = flow.load("memfof-kitti", weights=weights, device="cpu", iters=1).module()
    calls = []

    def record(_net, first, _second, _iters, corr_fn=None, **_kwargs):
        calls.append(getattr(corr_fn, "func", None))
        return first[:, :2]

    monkeypatch.setattr(MEMFOF, "forward_pair", record)
    monkeypatch.setattr(module._runner, "fp16", True)
    monkeypatch.setattr(memfof, "fixed_onnx_shape", lambda *_: True)
    # A 256 x 256 pair becomes 512 x 512. Its first correlation level grows from 256 KiB to 4 MiB.
    monkeypatch.setattr(memfof, "_CORR_EXPORT_BYTES", 4 << 20)
    pair = _pair(256, 256)
    module(*pair)
    monkeypatch.setattr(memfof, "fixed_onnx_shape", lambda *_: False)
    module(*pair)
    assert calls == [memfof._compact_lookup, None]


@torch.inference_mode()
def test_split_attention_preserves_key_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each key group contributes to every query, including the first and last column of each block."""
    monkeypatch.setattr(memfof, "_GMA_PIXELS", 120)
    monkeypatch.setattr(memfof, "_GMA_ROWS", 37)
    agg = gma.Aggregate(16, 1, 16).half().eval()
    agg.gamma.fill_(1)
    rng = torch.Generator().manual_seed(7)
    fmap = torch.randn(1, 16, 10, 12, generator=rng).half().contiguous(memory_format=torch.channels_last)
    attn = torch.randn(1, 1, 120, 120, generator=rng).softmax(-1).half()
    torch.testing.assert_close(memfof._aggregate_split(agg, attn, fmap), agg(attn, fmap), rtol=0, atol=0.002)
    other = attn.transpose(-1, -2)
    torch.testing.assert_close(memfof._aggregate_split(agg, other, fmap), agg(other, fmap), rtol=0, atol=0)


@torch.inference_mode()
def test_refine_motion_packs_only_after_full_precision_aggregation() -> None:
    from fastforks.flow.models.memfof.net.update import GMAUpdateBlock  # noqa: PLC0415

    class Aggregate(torch.nn.Module):
        def forward(self, attention, motion):
            assert motion.dtype == torch.float32
            return motion + attention

    class Refine(torch.nn.Module):
        def forward(self, packed):
            hidden, context, local, aggregated = packed.half().chunk(4, dim=1)
            return hidden * context + local - aggregated

    block = GMAUpdateBlock(2, 4, hdim=8, cdim=8)
    block.aggregator = Aggregate()
    block.refine = torch.nn.ModuleList([Refine(), Refine()])
    rng = torch.Generator().manual_seed(7)
    state, context, motion, attention = (torch.randn(2, 8, 7, 11, generator=rng) for _ in range(4))
    state, context = state.half(), context.half()
    expected = block.refine_motion(state, context, motion, attention)
    actual = memfof._refine_motion(block, state, context, motion, attention)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.is_contiguous(memory_format=torch.channels_last)
