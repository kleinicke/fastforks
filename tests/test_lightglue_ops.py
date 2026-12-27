"""`lightglue_ops`: LightGlue's packed float16 matcher steps, bit-equal to the PyTorch ops they replace."""

from __future__ import annotations

import itertools

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import lightglue_ops
from fastforks.shared.lightglue import assignment
from fastforks.shared.lightglue.net.lightglue import MatchAssignment, rotate_half


@pytest.mark.gpu
@pytest.mark.parametrize("tokens", [0, 1, 37, 4099])
@torch.inference_mode()
def test_qkv_rope_bits(tokens: int) -> None:
    heads = 4
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    qkv = torch.randn(tokens, heads * 192, device="cuda", generator=gen) * 3
    bias = torch.randn(heads * 192, device="cuda", generator=gen)
    proj = torch.randn(tokens, 32, device="cuda", generator=gen) * 5
    cos, sin = (f(proj).repeat_interleave(2, -1)[:, None] for f in (torch.cos, torch.sin))
    q, k, v = lightglue_ops.qkv_rope(qkv, bias, cos, sin, heads)
    view = (qkv + bias).view(tokens, heads, 64, 3)
    qk = view[..., :2].movedim(-1, 0).contiguous()
    rq, rk = (qk * cos + rotate_half(qk) * sin).half()
    for got, want in ((q, rq), (k, rk), (v, view[..., 2].half())):
        assert got.shape == (tokens, heads, 64)
        assert torch.equal(got, want)


@pytest.mark.gpu
@pytest.mark.parametrize("half", [False, True], ids=["f32", "f16"])
@pytest.mark.parametrize("tokens", [0, 1, 37, 4099])
@torch.inference_mode()
def test_ln_gelu_bits(tokens: int, *, half: bool) -> None:
    """float32 input + bias, or a float16 input with its bias added (the fp16-accumulate GEMM's product)."""
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    h = torch.randn(tokens, 512, device="cuda", generator=gen) * 4 + 1
    h_bias, weight, bias = torch.randn(3, 512, device="cuda", generator=gen).unbind()
    if half:
        h = h.half()
        got = lightglue_ops.ln_gelu(h, None, weight, bias, 1e-5)
        assert torch.equal(got, F.gelu(F.layer_norm(h.float(), (512,), weight, bias, 1e-5)).half())
    else:
        got = lightglue_ops.ln_gelu(h, h_bias, weight, bias, 1e-5)
        assert torch.equal(got, F.gelu(F.layer_norm(h + h_bias, (512,), weight, bias, 1e-5)).half())


@pytest.mark.gpu
@pytest.mark.parametrize("half", [False, True], ids=["f32", "f16"])
@pytest.mark.parametrize("tokens", [0, 1, 37, 4099])
@torch.inference_mode()
def test_residual_bits(tokens: int, *, half: bool) -> None:
    gen = torch.Generator(device="cuda").manual_seed(tokens)
    x, y = torch.randn(2, tokens, 256, device="cuda", generator=gen).unbind()
    x = x.contiguous()
    y_bias = torch.randn(256, device="cuda", generator=gen)
    shadow = torch.randn(tokens, 512, device="cuda", generator=gen).half()
    message = shadow[:, 256:].clone()
    if half:
        y = y.half()
        want = x + y.float()
        lightglue_ops.residual(x, y.contiguous(), None, shadow)
    else:
        want = x + (y + y_bias)
        lightglue_ops.residual(x, y.contiguous(), y_bias, shadow)
    assert torch.equal(x, want)
    assert torch.equal(shadow[:, :256], want.half())
    assert torch.equal(shadow[:, 256:], message)  # the message half is untouched


def test_rejects_other_layouts() -> None:
    x = torch.zeros(4, 256)
    with pytest.raises(ValueError, match="qkv_rope"):
        lightglue_ops.qkv_rope(torch.zeros(4, 768), torch.zeros(768), torch.zeros(4, 64), torch.zeros(4, 64), 4)  # CPU
    with pytest.raises(ValueError, match="ln_gelu"):
        lightglue_ops.ln_gelu(torch.zeros(4, 256), *torch.zeros(3, 256), 1e-5)  # width
    with pytest.raises(ValueError, match="residual"):
        lightglue_ops.residual(x, x, torch.zeros(256), torch.zeros(4, 512, dtype=torch.float16))  # CPU
    cu = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(ValueError, match="adapt"):
        lightglue_ops.adapt(torch.zeros(4, 2), cu, torch.ones(1, dtype=torch.int32), 1, 0.5, 0.01, early=True)  # CPU
    with pytest.raises(ValueError, match="assign"):
        lightglue_ops.assign(torch.zeros(4, 3), torch.zeros(3, 4), torch.zeros(4), torch.zeros(3), 0.1)  # CPU
    with pytest.raises(ValueError, match="compact"):
        lightglue_ops.compact(torch.ones(4, dtype=torch.uint8), cu, cu[:1, None], x, x, x, torch.arange(4), 4)  # CPU


def _segments(lens: list[int]) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Segment starts (int32 CUDA), each token's segment and the chunks per segment."""
    cu = torch.tensor([0, *lens], device="cuda").cumsum(0).int()
    seg = torch.arange(len(lens), device="cuda").repeat_interleave(torch.tensor(lens, device="cuda"))
    return cu, seg, -(-max(lens) // lightglue_ops.CHUNK)


@pytest.mark.gpu
@pytest.mark.parametrize("early", [False, True])
@torch.inference_mode()
def test_adapt_bits(*, early: bool) -> None:
    lens = [300, 1, 700, 513, 256]
    cu, seg, chunks = _segments(lens)
    gen = torch.Generator(device="cuda").manual_seed(int(early))
    logits = torch.randn(sum(lens), 2, device="cuda", generator=gen) * 2
    prune = torch.tensor([1, 0, 1, 0, 1], device="cuda", dtype=torch.int32)
    token, matchability = logits.sigmoid().unbind(1)
    # thresholds equal to values in the data: `<` and `<=` differ on those tokens, a bit off flips them
    threshold, min_match = token[700].item(), matchability[33].item()
    keep, counts = lightglue_ops.adapt(logits, cu, prune, chunks, threshold, min_match, early=early)
    want = matchability > min_match
    if early:
        want |= token <= threshold
    want |= (prune == 0)[seg]
    assert torch.equal(keep.bool(), want)
    low = token < threshold
    for s, (a, b) in enumerate(itertools.pairwise(cu.tolist())):
        for c in range(chunks):
            span = slice(min(a + c * lightglue_ops.CHUNK, b), min(a + (c + 1) * lightglue_ops.CHUNK, b))
            assert counts[s, c].tolist() == [int(low[span].sum()), int(want[span].sum())], (s, c)


@pytest.mark.gpu
@pytest.mark.parametrize("tables", [2, 1])
@torch.inference_mode()
def test_compact_gathers_the_kept_rows(tables: int) -> None:
    """cos and sin tables, or one table (`vit_gemm`'s `[T, 2, 32]` cos | sin as `[T, 1, 64]`, no sin)."""
    lens = [300, 1, 700, 513]
    cu, seg, chunks = _segments(lens)
    t = sum(lens)
    gen = torch.Generator(device="cuda").manual_seed(0)
    keep = torch.rand(t, device="cuda", generator=gen) < 0.6
    going = torch.tensor([True, False, True, True], device="cuda")  # segment 1 dropped
    x = torch.randn(t, 256, device="cuda", generator=gen)
    cos, sin = torch.randn(2, t, 1, 64, device="cuda", generator=gen).unbind()
    ind = torch.randperm(t, device="cuda", generator=gen)
    kept = (keep & going[seg]).nonzero()[:, 0]
    dst, row = [], 0
    for s, (a, b) in enumerate(itertools.pairwise(cu.tolist())):
        for c in range(chunks):
            span = keep[min(a + c * lightglue_ops.CHUNK, b) : min(a + (c + 1) * lightglue_ops.CHUNK, b)]
            dst.append(row if going[s] else -1)
            row += int(span.sum()) if going[s] else 0
    dst_t = torch.tensor(dst, device="cuda", dtype=torch.int32).view(len(lens), chunks)
    one = tables == 1
    x2, shadow2, cos2, sin2, ind2 = lightglue_ops.compact(
        keep.byte(), cu, dst_t, x, cos, None if one else sin, ind, row
    )
    assert row == kept.numel()
    assert torch.equal(x2, x[kept])
    assert torch.equal(shadow2[:, :256], x[kept].half())
    assert torch.equal(cos2, cos[kept])
    assert sin2 is None if one else torch.equal(sin2, sin[kept])
    assert torch.equal(ind2, ind[kept])


@pytest.mark.gpu
@torch.inference_mode()
def test_assign_equals_the_buffered_filter() -> None:
    torch.manual_seed(0)
    head = MatchAssignment(256).cuda()
    d0, d1 = torch.randn(1, 333, 256, device="cuda"), torch.randn(1, 1100, 256, device="cuda")  # both softmax kernels
    d0[0, 5], d1[0, 7] = d0[0, 2], d1[0, 3]  # tied rows and columns: torch.max takes the lower index
    m0_ref, _, s_ref, _ = assignment.buffered(head, d0, d1, 0.0)
    threshold = s_ref[0][s_ref[0] > 0].median().item()  # a score in the data: `>` vs `>=` matters
    m0_ref, _, s_ref, _ = assignment.buffered(head, d0, d1, threshold)
    rows = assignment.similarity(head.final_proj, d0, d1)[0]
    z0, z1 = (F.logsigmoid(head.matchability(d)).view(-1) for d in (d0, d1))
    cols = torch.log_softmax(rows.t().contiguous(), 1)
    rows = torch.log_softmax(rows, 1)
    m0, score, valid = lightglue_ops.assign(rows, cols, z0, z1, threshold)
    assert 0 < int(valid.sum()) < valid.numel()
    assert torch.equal(torch.where(valid, m0, -1), m0_ref[0])
    assert torch.equal(score, s_ref[0])
