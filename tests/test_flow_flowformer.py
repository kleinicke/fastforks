"""FlowFormer Small: local tensor rearrangements, batch isolation and flow module parity."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import pytest
import torch

from fastforks import flow
from fastforks.flow.models.flowformer.model import Params
from fastforks.flow.models.flowformer.net.ffops import rearrange

if TYPE_CHECKING:
    from pathlib import Path


def test_rearrange_matches_explicit_axes() -> None:
    """The torch-only replacement keeps grouped axes and inserted singleton dimensions."""
    tensor = torch.arange(2 * 12 * 3 * 5).reshape(2, 12, 3, 5)
    expected = tensor.reshape(2, 3, 4, 3, 5).permute(0, 1, 3, 4, 2).reshape(2, 3, 15, 4)
    torch.testing.assert_close(rearrange(tensor, "b (heads d) h w -> b heads (h w) d", heads=3), expected)
    tensor = torch.arange(24).reshape(6, 4)
    torch.testing.assert_close(rearrange(tensor, "(x u) d -> x u () d", x=2), tensor.reshape(2, 3, 1, 4))


def test_released_variants() -> None:
    """The three checkpoints use the Small CNN configuration."""
    for stage in ("chairs", "things", "sintel"):
        card = flow.model_card(f"flowformer-small-{stage}")
        assert card.family == "flowformer"
        assert card.params["cnet"] == card.params["fnet"] == "basicencoder"
        assert card.options["iters"] == 32


@pytest.mark.gpu
def test_attention_softmax_reuses_odd_cuda_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """The half-precision decoder can normalize its full attention matrix in place."""
    from fastforks.flow.models.flowformer.net.FlowFormer.LatentCostFormer import gma  # noqa: PLC0415

    attention = gma.Attention(args=None, dim=16, max_pos_size=7, heads=1, dim_head=16).eval().cuda().half()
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


@pytest.mark.slow
def test_batched_network_is_independent() -> None:
    """Each batch member is independent through latent cost memory and recurrent decoding."""
    pytest.importorskip("timm")
    from fastforks.flow.models.flowformer.net.FlowFormer.LatentCostFormer.transformer import FlowFormer  # noqa: PLC0415

    card = flow.model_card("flowformer-small-things")
    params = Params(**card.params, iters=2)
    torch.manual_seed(0)
    net = FlowFormer(params).eval()
    net.memory_decoder.update_block.gru.fuse()  # the runner fuses z and r after loading
    a, b = torch.rand(2, 3, 64, 96) * 255, torch.rand(2, 3, 64, 96) * 255
    with torch.inference_mode():
        batch = net(a, b)[0]
        single = net(a[1:], b[1:])[0]
    assert batch.shape == (2, 2, 64, 96)
    assert bool(torch.isfinite(batch).all())
    torch.testing.assert_close(batch[1:], single, rtol=0, atol=1e-3)


def test_kernels_windows_match_the_volume_lookup() -> None:
    """Kernels' gathered windows are upstream's bilinear lookup of the stored volume, also off the map's edges."""
    from fastforks.flow.models.flowformer import model  # noqa: PLC0415
    from fastforks.flow.models.flowformer.net.FlowFormer.LatentCostFormer.decoder import MemoryDecoder  # noqa: PLC0415

    torch.manual_seed(0)
    b, c, h, w = 2, 16, 7, 11
    f1, f2 = torch.randn(b, c, h, w, dtype=torch.float64), torch.randn(b, c, h, w, dtype=torch.float64)
    cost_maps = torch.einsum("bci,bcj->bij", f1.flatten(2), f2.flatten(2)).reshape(b * h * w, 1, h, w)
    grid = torch.stack(torch.meshgrid(torch.arange(w), torch.arange(h), indexing="xy"), 0).to(torch.float64)
    coords = grid + torch.randn(b, 2, h, w, dtype=torch.float64) * 4  # many windows reach past the borders
    want = MemoryDecoder.encode_flow_token(None, cost_maps, coords)  # ty: ignore[invalid-argument-type]  # no self use
    got = model._windows(None, model._Volume(f1, f2), coords)  # ty: ignore[invalid-argument-type]
    torch.testing.assert_close(got, want.float(), rtol=0, atol=1e-4)


def test_kernels_chunked_encoder_matches_upstream(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kernels' encoder (cost maps per chunk of query pixels, never the volume) gives upstream's cost memory."""
    pytest.importorskip("timm")
    from fastforks._core.patch import override  # noqa: PLC0415
    from fastforks.flow.models.flowformer import model  # noqa: PLC0415
    from fastforks.flow.models.flowformer.net.FlowFormer.LatentCostFormer.transformer import FlowFormer  # noqa: PLC0415

    card = flow.model_card("flowformer-small-things")
    torch.manual_seed(0)
    net = FlowFormer(Params(**card.params, iters=2)).eval()
    a, b = torch.rand(1, 3, 64, 96) * 255, torch.rand(1, 3, 64, 96) * 255
    enc = net.memory_encoder
    with torch.inference_mode():
        want = enc(a, b, data := {})
        override(enc, model._corr, "corr")
        override(enc.cost_perceiver_encoder, model._encode)
        monkeypatch.setattr(enc.cost_perceiver_encoder.patch_embed, "chunk", 7)  # several chunks, a ragged last one
        got = enc(a, b, mine := {})
    assert mine["H3W3"] == data["H3W3"]
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("export", [False, True])
def test_patch_embed_projects_each_chunk(monkeypatch: pytest.MonkeyPatch, *, export: bool) -> None:
    """The traced / CPU patch embedding applies the latent projection per chunk, as on the whole batch."""
    pytest.importorskip("timm")
    from fastforks.flow.models.flowformer.net.FlowFormer.LatentCostFormer.transformer import FlowFormer  # noqa: PLC0415

    card = flow.model_card("flowformer-small-things")
    torch.manual_seed(0)
    m = FlowFormer(Params(**card.params, iters=2)).eval().memory_encoder.cost_perceiver_encoder
    maps = torch.randn(20, 1, 9, 13)
    project = lambda x: m.input_layer(m.latent_tokens, x)  # noqa: E731
    with torch.inference_mode():
        whole, size = m.patch_embed(maps)
        want = project(whole)
        monkeypatch.setattr(m.patch_embed, "chunk", 7)  # several chunks, a ragged last one
        if export:
            from fastforks.flow.models.flowformer.net.FlowFormer.LatentCostFormer import encoder  # noqa: PLC0415

            monkeypatch.setattr(encoder, "fixed_onnx_shape", lambda *_: True)
            monkeypatch.setattr(encoder, "_EXPORT_MAPS", 7)
        got, got_size = m.patch_embed(maps, after_embed=project)
    assert got_size == size
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("rows", [1, 7])
def test_cuda_cost_maps_pad_the_final_rows(rows: int) -> None:
    """The strided GEMM writes the same half products and zeros the entire padded fringe."""
    from fastforks.flow.models.flowformer.model import _padded_cost_maps  # noqa: PLC0415

    torch.manual_seed(12)
    h, w = 25, 40
    left = torch.randn((256, 37), device="cuda", dtype=torch.float16).t()  # last chunk can be ragged
    right = torch.randn((256, h * w), device="cuda", dtype=torch.float16)
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        expected = torch.nn.functional.pad((left @ right).view(37, 1, h, w), (0, 0, 0, rows))
        actual = _padded_cost_maps(left, right, h, w, rows)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
def test_kernels_gma_matrix_rows_and_fused_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cached and fused CUDA attention rows agree with caching the complete matrix."""
    from fastforks.flow.models.flowformer import model  # noqa: PLC0415
    from fastforks.flow.models.flowformer.net.FlowFormer.LatentCostFormer import gma  # noqa: PLC0415
    from fastforks.shared import cnn_kernels  # noqa: PLC0415

    torch.manual_seed(0)
    att = gma.Attention(args=None, dim=16, max_pos_size=7, heads=1, dim_head=16).eval().cuda()
    agg = gma.Aggregate(args=None, dim=16, heads=1, dim_head=16).eval().cuda()
    agg.gamma.data.fill_(1.0)
    cnn_kernels.load(torch.device("cuda", 0))
    cnn_kernels.prepare_convs(agg.to_v)
    fmap = torch.randn(2, 16, 5, 6, device="cuda")
    with torch.inference_mode():
        whole = model._gma_attention(att, fmap)
        monkeypatch.setattr(model, "GMA_CUDA_MATRIX_BYTES", 2 * 30 * 2 * 7)  # 7 of 30 rows per image
        split = model._gma_attention(att, fmap)
        assert len(whole) == 1
        assert len(split) == 3
        assert split[0].shape[1] == 7
        want, got = model._gma_aggregate(agg, whole, fmap), model._gma_aggregate(agg, split, fmap)
    torch.testing.assert_close(got, want, rtol=0, atol=2e-3)


@pytest.mark.parametrize(("batch", "shape", "blocks"), [(8, (16, 32), [2] * 4), (7, (16, 32), [7]), (8, (8, 8), [8])])
def test_patch_blocks_preserve_latent_batch(
    monkeypatch: pytest.MonkeyPatch, batch: int, shape: tuple[int, int], blocks: list[int]
) -> None:
    """Only large, complete batches split. The latent layer still sees every map in the original order."""
    from fastforks.flow.models.flowformer import model  # noqa: PLC0415

    calls = []

    def embed(_pe, maps, *, share_position):
        assert share_position
        calls.append(len(maps))
        return maps.flatten(2).transpose(1, 2), shape

    monkeypatch.setattr(model, "_patch_embed", embed)
    monkeypatch.setattr(model, "_PATCH_BATCH", 8)
    monkeypatch.setattr(model, "_PATCH_MAPS", 2)
    monkeypatch.setattr(model, "_PATCH_PIXELS", 512)
    maps = torch.randn(batch, 1, *shape)
    tokens, grid = model._blocked_embed(None, maps, share_position=True)  # ty: ignore[invalid-argument-type]
    assert grid == shape
    assert calls == blocks
    torch.testing.assert_close(tokens, maps.flatten(2).transpose(1, 2), rtol=0, atol=0)


def test_export_attention_keeps_all_keys() -> None:
    """A partial final chunk must see the same keys and use the same non-default scale."""
    from fastforks._core.export_attention import export_attention  # noqa: PLC0415

    q = torch.randn(2, 3, 11, 8)
    k = torch.randn(2, 3, 7, 8)
    v = torch.randn(2, 3, 7, 4)
    want = ((q @ k.transpose(-2, -1)) * 0.125).softmax(-1) @ v
    for budget in (1, 2 * 3 * 7 * 4 * 5, 1 << 20):
        torch.testing.assert_close(export_attention(q, k, v, scale=0.125, score_bytes=budget), want)


def test_broadcast_attention_onnx(tmp_path: Path) -> None:
    """TensorRT 11.4 accepts a rank-mismatched Einsum here but computes incorrect scores."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from fastforks.flow.models.flowformer.net.FlowFormer.LatentCostFormer.attention import (  # noqa: PLC0415
        BroadMultiHeadAttention,
    )

    model = BroadMultiHeadAttention(32, 8).eval()
    args = (torch.randn(1, 4, 32), torch.randn(5, 13, 32), torch.randn(5, 13, 32))
    path = tmp_path / "broadcast.onnx"
    with torch.no_grad():
        torch.onnx.export(model, args, path, dynamo=True)
    graph = onnx.load(path).graph
    assert any(node.op_type == "MatMul" for node in graph.node)
    assert not any(
        attr.name == "equation" and attr.s.replace(b" ", b"") == b"hid,bhjd->bhij"
        for node in graph.node
        for attr in node.attribute
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {i.name: t.numpy() for i, t in zip(session.get_inputs(), args, strict=True)}
    torch.testing.assert_close(torch.from_numpy(session.run(None, feed)[0]), model(*args))


@pytest.mark.parametrize("size", [(432, 960), (480, 640), (376, 1248), (1080, 1920), (1920, 1080), (2160, 3840)])
def test_large_images_run_in_overlapping_tiles_of_the_training_size(size: tuple[int, int]) -> None:
    from fastforks.flow.models.flowformer.tiles import OVERLAP, TILE, spans, tiled  # noqa: PLC0415

    for n, tile in zip(size, TILE, strict=True):
        s = spans(n, tile)
        assert s[0].start == 0
        assert s[-1].stop == n
        assert all(a.stop - b.start >= OVERLAP - 8 and b.start % 8 == 0 for a, b in itertools.pairwise(s))
    seen = []

    def run(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        seen.append(tuple(a.shape[-2:]))
        return a[:, :2] + b[:, 1:]

    a, b = torch.rand(2, 1, 3, *size, generator=torch.Generator().manual_seed(0))
    want = a[:, :2] + b[:, 1:]
    torch.testing.assert_close(tiled(run, a, b), want)
    torch.testing.assert_close(torch.from_numpy(tiled(run, a.numpy(), b.numpy())), want)
    assert max(h for h, _ in seen) <= 486
    assert max(w for _, w in seen) <= 1080
    assert len(seen) == 2 * len(spans(size[0], TILE[0])) * len(spans(size[1], TILE[1]))
