"""flash_hacc: fp16-accumulate flash attention agrees with SDPA (head dims 64, 40, 80, 72, 96, 56, padded 32; ragged).

The default kernels accumulate the scores in fp32: raw scores beyond the fp16 range (SD2.1 UNets: |q.k| ~ 3e5) must
stay exact, there and in every caller.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import flash_hacc
from fastforks.shared.midas_beit.net.beit import gen_relative_position_index


@pytest.mark.gpu
@pytest.mark.parametrize("d", [64, 40, 80, 72, 96, 56, 32])
@pytest.mark.parametrize(("nq", "nk"), [(1000, 1000), (333, 77)])
@pytest.mark.parametrize("tiles", [1, 2])
@pytest.mark.parametrize("scores", ["fp32", "fp16"])
def test_matches_sdpa(d: int, nq: int, nk: int, tiles: int, scores: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(d + nq)
    h = 3
    qkv = [torch.randn(1, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for n in (nq, nk, nk)]
    try:
        o = flash_hacc.attention(*qkv, tiles=tiles, fp16_scores=scores == "fp16")
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    ref = F.scaled_dot_product_attention(*qkv)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3


@pytest.mark.gpu
@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("tiles", [1, 2])
@pytest.mark.parametrize("scores", ["fp32", "fp16"])
def test_varlen_equals_per_segment_attention(*, cross: bool, tiles: int, scores: str) -> None:
    """Packed segments (LightGlue's sides `[m_0, n_0, m_1, n_1, ...]`), strided q / k / v: each segment's queries
    over its own keys or (`cross`) its partner's give the bits of `attention` on that segment alone."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    lens = [300, 1, 700, 513, 64, 130]
    cu = [0, *itertools.accumulate(lens)]
    keys = [j ^ 1 if cross else j for j in range(len(lens))]
    g = torch.Generator("cuda").manual_seed(tiles + 2 * cross)
    qkv = torch.randn(cu[-1], 3, 4, 64, device="cuda", generator=g).half() * 2
    q, k, v = qkv.unbind(1)  # row stride 768
    layout = [
        torch.tensor(t, device="cuda", dtype=torch.int32) for t in (cu, [cu[j] for j in keys], [lens[j] for j in keys])
    ]
    fp16 = scores == "fp16"
    try:
        out = flash_hacc.varlen(q, k, v, *layout, max(lens), tiles=tiles, fp16_scores=fp16)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    for s, j in enumerate(keys):
        a, b, c, e = cu[s], cu[s + 1], cu[j], cu[j + 1]
        ref = flash_hacc.attention(
            *(t[None].transpose(1, 2) for t in (q[a:b], k[c:e], v[c:e])), tiles=tiles, fp16_scores=fp16
        )
        assert torch.equal(out[a:b], ref[0].transpose(0, 1)), s


def _layout(**change: torch.Tensor) -> dict[str, torch.Tensor]:
    """A valid `varlen` call (CPU tensors: two segments of 4 and 6 rows, row stride 768) with `change` applied."""
    q, k, v = torch.zeros(10, 3, 4, 64, dtype=torch.float16).unbind(1)
    i32 = {"dtype": torch.int32}
    call = {"q": q, "k": k, "v": v, "cu": torch.tensor([0, 4, 10], **i32), "kstart": torch.tensor([0, 4], **i32)}
    return {**call, "klen": torch.tensor([4, 6], **i32), **change}


@pytest.mark.parametrize(
    "change",
    [
        {"q": torch.zeros(10, 4, 32, dtype=torch.float16)},  # head dim
        {"k": torch.zeros(10, 2, 64, dtype=torch.float16)},  # heads
        {"v": torch.zeros(10, 4, 64)},  # dtype
        {"q": torch.zeros(10, 4, 128, dtype=torch.float16)[..., ::2]},  # head-dim stride
        {"k": torch.zeros(2568, dtype=torch.float16)[1:2561].view(10, 4, 64)},  # 2-byte aligned
        {"v": torch.zeros(10, 260, dtype=torch.float16)[:, :256].view(10, 4, 64)},  # row stride 260
        {"cu": torch.tensor([0, 4], dtype=torch.int32)},  # S + 1 starts
        {"kstart": torch.tensor([0, 4])},  # int64
        {"klen": torch.tensor([4, 0, 6, 0], dtype=torch.int32)[::2]},  # not contiguous
    ],
)
def test_varlen_rejects_other_layouts(change: dict[str, torch.Tensor]) -> None:
    with pytest.raises(ValueError, match=r"flash_hacc\.varlen"):
        flash_hacc.varlen(**_layout(**change), max_len=6)


@pytest.mark.gpu
@pytest.mark.parametrize(("kh", "kw"), [(17, 24), (8, 10)])
@pytest.mark.parametrize("tiles", [1, 2])
@pytest.mark.parametrize("scores", ["fp32", "fp16"])
def test_rel_pos_matches_dense_bias(kh: int, kw: int, tiles: int, scores: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(kh * kw)
    b, h, d, n = 1, 3, 64, kh * kw
    q, k, v = (torch.randn(b, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for _ in range(3))
    rel_h = (torch.randn(b, h, n, kh, device="cuda", generator=g) * 0.5).half()
    rel_w = (torch.randn(b, h, n, kw, device="cuda", generator=g) * 0.5).half()
    try:
        o = flash_hacc.attention_rp(q, k, v, rel_h, rel_w, kw, tiles=tiles, fp16_scores=scores == "fp16")
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    keys = torch.arange(n, device="cuda")
    bias = rel_h[..., keys // kw] + rel_w[..., keys % kw]
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3


@pytest.mark.gpu
@pytest.mark.parametrize(("gh", "gw"), [(3, 5), (17, 24), (24, 17), (9, 1)])
def test_bias_table_matches_dense_bias(gh: int, gw: int) -> None:
    """BEiT's relative position bias, looked up in the kernel, equals the gathered `[H, N, N]` mask."""
    g = torch.Generator("cuda").manual_seed(gh * gw)
    b, h, d, n = 2, 3, 64, gh * gw + 1
    q, k, v = (torch.randn(b, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for _ in range(3))
    table = torch.randn(h, (2 * gh - 1) * (2 * gw - 1) + 3, device="cuda", generator=g).half()
    o = flash_hacc.attention_table(q, k, v, table, gw)
    index = gen_relative_position_index((gh, gw), device="cuda")
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=table[:, index.flatten()].view(1, h, n, n))
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3
    with pytest.raises(ValueError, match="bias table"):
        flash_hacc.attention_table(q, k, v, table, gw + 1)


def _large_qkv(n: int, d: int) -> list[torch.Tensor]:
    """q, k with raw scores |q.k| up to ~1e5 (beyond fp16), as in SD2.1 UNets."""
    g = torch.Generator("cuda").manual_seed(n)
    q, k, v = (torch.randn(1, n, 2, d, device="cuda", generator=g).transpose(1, 2) for _ in range(3))
    return [(q * 60).half(), (k * 8).half(), v.half()]


@pytest.mark.gpu
@pytest.mark.parametrize("d", [64, 40, 80])
def test_large_scores_stay_exact(d: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    q, k, v = _large_qkv(700, d)
    try:
        o = flash_hacc.attention(q, k, v)
        orp = flash_hacc.attention_rp(
            *_large_qkv(700, 64),
            torch.zeros(1, 2, 700, 35, device="cuda").half(),
            torch.zeros(1, 2, 700, 20, device="cuda").half(),
            20,
        )
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    assert (o.float() - F.scaled_dot_product_attention(q, k, v).float()).abs().max().item() < 5e-3
    assert (orp.float() - F.scaled_dot_product_attention(*_large_qkv(700, 64)).float()).abs().max().item() < 5e-3


@pytest.mark.gpu
def test_sd2_self_attention_large_scores() -> None:
    """The SD2 fast path (flash from FLASH_MIN_TOKENS tokens) equals the module's own SDPA attention at SD2.1 scales."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks.shared.sd2.net import fast, unet  # noqa: PLC0415 - GPU-only test

    torch.manual_seed(0)
    a = unet.Attention(320, 8).cuda().half()
    with torch.no_grad():
        a.to_q.weight.mul_(60)
        a.to_k.weight.mul_(8)
    x = torch.randn(2, fast.FLASH_MIN_TOKENS + 512, 320, device="cuda").half()
    try:
        with torch.inference_mode():
            o = fast.Fast.self_attention(SimpleNamespace(gemm=None), SimpleNamespace(attn1=a), x)
            o, ref = a.to_out[0](o), a(x)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    assert torch.isfinite(o).all()
    assert (o.float() - ref.float()).abs().max().item() < 2e-2 * ref.abs().max().item()
