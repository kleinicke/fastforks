"""MemFlow: the card's variants, the network on random weights (batch, odd sizes, export)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from fastforks import flow
from fastforks._core import registry
from fastforks._core.bench import synthetic_pair
from fastforks.flow.models.memflow import kernels
from fastforks.flow.models.memflow.net import MemFlowNet, PCBlock
from fastforks.kernels import dw_conv15, kept_attention

if TYPE_CHECKING:
    from pathlib import Path

CT = ["flyingchairs", "sceneflow"]
CTSKH = [*CT, "sintel-flow", "kitti", "hd1k"]
VARIANTS = {"memflow": (6750.0, CT), "memflow-sintel": (6624.0, CTSKH), "memflow-kitti": (6480.0, CTSKH)}


def _pair(height: int, width: int, batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """A textured pair in [0, 1] on the CPU; item `i` of a batch moves by `4 * (i + 1)` px."""
    pairs = [synthetic_pair(height, width, torch.device("cpu"), shift=4 * (i + 1)) for i in range(batch)]
    return torch.cat([a for a, _ in pairs]), torch.cat([b for _, b in pairs])


def test_card_variants() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("flow").values() if c.family == "memflow"}
    assert sorted(cards) == sorted(VARIANTS)
    for vid, (length, data) in VARIANTS.items():
        card, variant = cards[vid]
        assert list(variant.licence.get("training_data", card.licence.training_data)) == data, vid
        assert card.options["iters"] == 15, vid
        assert {**card.params, **variant.params}["train_avg_length"] == length, vid
    assert set(flow.list_models()) >= set(VARIANTS)


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A checkpoint with random weights in the authors' layout (`{"model": ...}` with the unused position embedding)."""
    torch.manual_seed(0)
    sd = {k: v.contiguous() for k, v in MemFlowNet(6750.0).state_dict().items()}
    sd["att.pos_emb.rel_height.weight"] = torch.zeros(1)  # dropped by `convert`
    path = tmp_path_factory.mktemp("memflow") / "random.pth"
    torch.save({"model": sd}, path)
    return path


@pytest.mark.slow
def test_batch_odd_size_and_export(weights: Path) -> None:
    model = flow.load("memflow", weights=weights, device="cpu", iters=2)
    a, b = _pair(131, 141, batch=2)  # above the 128 px minimum, not multiples of 8: replicate padding, cropped again
    out = model(a, b).flow
    assert out.shape == (2, 2, 131, 141)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[1:], model(a[1:], b[1:]).flow, rtol=0, atol=1e-4)  # the items do not mix
    a, b = _pair(128, 160)
    with torch.inference_mode():
        exported = model.module()(a, b)  # export does what the call does
    torch.testing.assert_close(exported, model(a, b).flow, rtol=0, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("sizes", [(1, 7), (1, 15)])
def test_pcblock_matches_float32(sizes: tuple[int, ...]) -> None:
    """The block on our convolutions (fp16, padded to multiples of 8 channels) against PyTorch in float32."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    block = PCBlock(70, 44, sizes).cuda()
    x = torch.randn(2, 70, 19, 23, device="cuda")
    with torch.inference_mode():
        want = block(x)
        for conv in block.conv_list:
            kernels.prepare_depthwise(conv)
        got = kernels.pcblock(block.half().to(memory_format=torch.channels_last), x.half())
    assert got.shape == want.shape
    torch.testing.assert_close(got.float(), want, rtol=0, atol=5e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(1, 8, 1, 1), (2, 24, 33, 17), (3, 8, 5, 47)])
def test_dw_conv15_matches_conv2d(shape: tuple[int, ...]) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    c = shape[1]
    x, weight, bias = (torch.randn(s, device="cuda").half() for s in (shape, (c, 15, 15), (c,)))
    want = F.gelu(F.conv2d(x.float(), weight.float()[:, None] / 8, bias.float(), padding=7, groups=c))
    got = dw_conv15.gelu_conv(x.contiguous(memory_format=torch.channels_last), dw_conv15.order(weight / 8), bias)
    torch.testing.assert_close(got.float(), want, rtol=1e-3, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("shape", "budget", "rows", "dtype"),
    [
        ((1, 1, 1), 32, 1, torch.float16),
        ((1, 1, 1), 31, 1, torch.uint8),
        ((2, 77, 130), 160, 77, torch.float16),
        ((2, 77, 130), 80, 77, torch.uint8),
        ((2, 200, 65), 63, 48, torch.uint8),
        ((1, 3000, 99), 1 << 20, 3000, torch.float16),
    ],
)
def test_kept_attention_matches_softmax(
    shape: tuple[int, int, int], budget: int, rows: int, dtype: torch.dtype
) -> None:
    """A budget of so many rows of bytes; read twice, from and into slices of wider maps."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    batch, n, m = shape
    q, k, v = (torch.randn(batch, s, 128, device="cuda").half() for s in (n, m, m))
    wide, gamma = torch.randn(batch, n, 384, device="cuda").half(), torch.tensor([0.5], device="cuda").half()
    before = wide.clone()
    base, out = wide[..., :128], wide[..., 128:256]
    weights = kept_attention.keep(q, k, 0.15, batch * (m + -m % 64) * budget)
    assert (weights.rows, weights.kept.dtype) == (rows, dtype)
    for values in (v, -v):
        kept_attention.readout(weights, values, base, gamma, out)
        attention = torch.softmax(0.15 * q.float() @ k.float().mT, -1)[:, :rows]
        want = base[:, :rows].float() + 0.5 * attention @ values.float()
        torch.testing.assert_close(out[:, :rows].float(), want, rtol=0, atol=1.5e-2 if dtype == torch.uint8 else 3e-3)
    before[:, :rows, 128:256] = out[:, :rows]
    assert torch.equal(wide, before)  # nothing else is written


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [0, 96, 320, 640])
def test_kernels_match_float32(rows: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The network on our kernels, a batch of two, with room for the attention weights of so many queries in bytes."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    net = MemFlowNet(6750.0).eval().requires_grad_(False).cuda()  # noqa: FBT003 - torch's API
    a, b = (2 * x.cuda() - 1 for x in _pair(128, 160, batch=2))  # 16 x 20 = 320 queries per image
    monkeypatch.setattr(kernels, "READOUT_BYTES", 2 * 320 * rows)  # 640: of all in 16 bits
    with torch.inference_mode():
        want = net.forward_pair(a, b, 2)
        net.to(memory_format=torch.channels_last)
        kernels.prepare(net, a.device)
        half = [x.half().contiguous(memory_format=torch.channels_last) for x in (a, b)]
        got = kernels.forward_pair(net, half[0], half[1], 2)
    torch.testing.assert_close(got, want, rtol=0, atol=2e-2)
