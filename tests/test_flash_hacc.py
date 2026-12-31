"""flash_hacc: fp16-accumulate flash attention agrees with SDPA (head dims 8 to 256, masks, packed segments).

The default kernels accumulate the scores in fp32: raw scores beyond the fp16 range (SD2.1 UNets: |q.k| ~ 3e5) must
stay exact, there and in every caller. P V accumulates in fp16 and must not overflow either.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.torch_ops import ops_of, swapped
from fastforks.kernels import flash_hacc
from fastforks.shared.midas_beit.net.beit import gen_relative_position_index


@pytest.mark.gpu
@pytest.mark.parametrize("d", flash_hacc.DIMS)
@pytest.mark.parametrize(("nq", "nk"), [(1000, 1000), (333, 77)])
@pytest.mark.parametrize("scores", ["fp32", "fp16"])
def test_matches_sdpa(d: int, nq: int, nk: int, scores: str) -> None:
    if scores == "fp16" and d > flash_hacc.HEAD_DIM:
        pytest.skip("fp32 scores only")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    g = torch.Generator("cuda").manual_seed(d + nq)
    h = 3
    qkv = [torch.randn(1, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for n in (nq, nk, nk)]
    try:
        o = flash_hacc.attention(*qkv, fp16_scores=scores == "fp16")
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    ref = F.scaled_dot_product_attention(*qkv)
    assert o.shape == ref.shape
    assert (o.float() - ref.float()).abs().max().item() < 5e-3


@pytest.mark.gpu
@pytest.mark.parametrize("d", [16, 48, 64])
def test_attention_into_views(d: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Tokens `[S, B, H, d]` attended over S, written in the same layout, in blocks of the largest launch."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    monkeypatch.setattr(flash_hacc, "_MAX_GRID", 7)
    q, k, v = (torch.randn(s, 17, 3, d, device="cuda").half().permute(1, 2, 0, 3) for s in (70, 9, 9))
    out = torch.full((70, 17, 3, d + 8), 5.0, dtype=torch.float16, device="cuda")
    flash_hacc.attention_into(out[..., :d].permute(1, 2, 0, 3), q, k, v, 0.2)
    want = F.scaled_dot_product_attention(q, k, v, scale=0.2)
    assert (out[..., :d].permute(1, 2, 0, 3).float() - want.float()).abs().max().item() < 5e-3
    assert (out[..., d:] == 5).all()
    with pytest.raises(ValueError, match="Expected fp16"):
        flash_hacc.attention_into(out[..., : d - 4].permute(1, 2, 0, 3), q, k, v, 0.2)


def _launched(
    monkeypatch: pytest.MonkeyPatch, *args: Any, every: bool = False, **kwargs: Any
) -> tuple[list[str], torch.Tensor]:
    """The kernels an SDPA call of a model runs, and its result."""
    names, launch = [], flash_hacc._launch
    with monkeypatch.context() as m, torch.inference_mode(), swapped(ops_of(["flash_hacc"], every=every)):
        m.setattr(flash_hacc, "_launch", lambda name, *a, **k: (names.append(name), launch(name, *a, **k))[1])
        return names, F.scaled_dot_product_attention(*args, **kwargs)


def _masks(b: int, h: int, nq: int, nk: int) -> dict[str, torch.Tensor | None]:
    keep = torch.rand(b, 1, nq, nk, device="cuda") > 0.3
    keep[..., 0] = True
    bias = torch.randn(b, h, nq, nk, device="cuda") * 2
    return {
        "none": None,
        "bool": keep,
        "keys": keep[:, :, :1],
        "queries": bias[..., :1].half(),
        "float32": bias,
        "heads": bias[:1].half(),
        "2-D": bias[0, 0].half(),
        "-inf": bias.masked_fill(~keep, -torch.inf).half(),
        "strided": bias.transpose(0, 1).contiguous().transpose(0, 1).half(),
    }


@pytest.mark.gpu
@pytest.mark.parametrize("d", range(8, 257, 8))
def test_a_models_attention(d: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every head dim, mask form and tile count of `F.scaled_dot_product_attention` in a `kernels` call."""
    torch.manual_seed(d)
    for b, h, nq, nk in ((2, 3, 70, 77), (1, 2, 1, 8), (90, 3, 130, 65)):
        q, k, v = (torch.randn(b, n, h, d, device="cuda").half().transpose(1, 2) for n in (nq, nk, nk))
        for name, mask in _masks(b, h, nq, nk).items():
            launched, out = _launched(monkeypatch, q, k, v, mask, scale=0.2, every=True)
            floats = mask if mask is None or mask.dtype is torch.bool else mask.float()
            with sdpa_kernel(SDPBackend.MATH):
                want = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), floats, scale=0.2)
            assert len(launched) == 1, name
            assert out.shape == want.shape
            assert (out.float() - want).abs().max() < 2e-3 * v.abs().max(), (name, b)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.version.hip, reason="kernels of AMD GPUs")
@pytest.mark.parametrize(("d", "tiles", "waves"), flash_hacc._AMD_GROUPS)
@pytest.mark.parametrize("nk", [1, 16, 17, 65, 127, 128, 300])
def test_waves_that_share_their_keys(d: int, tiles: int, waves: int, nk: int) -> None:
    """Key counts that do not fill a block's share, heads interleaved with others, and nothing written beyond them."""
    torch.manual_seed(nk)
    for nq in (1, 129, 300):
        q, k, v = (torch.randn(2, n, 3, 3, d, device="cuda").half()[:, :, 1].transpose(1, 2) for n in (nq, nk, nk))
        out = torch.full((2, nq, 3, d + 8), 5.0, dtype=torch.float16, device="cuda")
        view = out[..., :d].transpose(1, 2)
        name, rows = f"{d}s_{tiles}x{waves}", 16 * tiles * waves
        flash_hacc._launch(name, q, k, v, scale=0.2, rows=rows, threads=32 * waves, out=view)
        with sdpa_kernel(SDPBackend.MATH):
            want = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), scale=0.2)
        assert (view.float() - want).abs().max() < 2e-3 * v.abs().max(), nq
        assert (out[..., d:] == 5).all()


@pytest.mark.gpu
@pytest.mark.usefixtures("desktop")
def test_which_calls_the_kernels_take(monkeypatch: pytest.MonkeyPatch) -> None:
    """fp16 inference calls; PyTorch's function for all others, with its results."""
    q = torch.randn(2, 8, 2048, 64, device="cuda").half()

    def launched(*args: Any, every: bool = False, **kwargs: Any) -> bool:
        names, out = _launched(monkeypatch, *args, every=every, **kwargs)
        with sdpa_kernel(SDPBackend.MATH):  # the others fault on unaligned tensors
            want = F.scaled_dot_product_attention(*args, **kwargs)
        assert (out.float() - want.float()).abs().max() < 2e-3 * args[2].abs().max()  # as above
        assert (out.shape, out.dtype) == (want.shape, want.dtype)
        return bool(names)

    assert launched(q, q, q)
    assert launched(q[0], q[0], q[0], torch.ones(2048, 2048, device="cuda", dtype=torch.bool))  # 3-D, a 2-D mask
    assert launched(*(torch.randn(8193, device="cuda").half()[1:].view(1, 1, 128, 64).expand(64, 8, -1, -1),) * 3)
    assert not launched(q.float(), q.float(), q.float())
    assert not launched(q, q, q, is_causal=True)
    assert not launched(q[:1, :, :64], q[:1, :, :64], q[:1, :, :64])  # a short call
    assert launched(q[:1, :, :64], q[:1, :, :64], q[:1, :, :64], every=True)
    assert not launched(q[:1, :, :1], q[:1], q[:1])  # few queries, long keys: PyTorch splits the keys
    assert not launched(q[..., :60], q[..., :60], q[..., :60])
    more = torch.ones(2, 1, 2048, 2048, device="cuda", dtype=torch.bool)
    with swapped(flash_hacc.TORCH_OPS), pytest.raises(RuntimeError, match="must match"):  # as PyTorch
        F.scaled_dot_product_attention(q[:1], q[:1], q[:1], more)
    with torch.autocast("cuda"):
        assert launched(q.float(), q.float(), q.float())
    x = torch.randn(1, 8, 2048, 64, device="cuda", requires_grad=True)
    with torch.enable_grad(), swapped(flash_hacc.TORCH_OPS), torch.autocast("cuda"):
        assert F.scaled_dot_product_attention(x, x, x).requires_grad
    with torch.inference_mode(), swapped(flash_hacc.TORCH_OPS):
        assert F.scaled_dot_product_attention(q[:0], q[:0], q[:0]).shape == (0, 8, 2048, 64)
        assert F.scaled_dot_product_attention(q[:, :, :0], q, q).shape == (2, 8, 0, 64)
        assert not F.scaled_dot_product_attention(q, q[:, :, :0], q[:, :, :0]).any()


@pytest.mark.gpu
@pytest.mark.parametrize(("nq", "nk", "few"), [(8, 4096, True), (1024, 8, True), (8, 100, False), (600, 600, False)])
def test_float32_attention_of_few_rows(nq: int, nk: int, few: bool) -> None:  # noqa: FBT001
    q, k, v = (torch.randn(2, 8, n, 16, device="cuda") for n in (nq, nk, nk))
    with torch.inference_mode():
        assert flash_hacc._few(q, k, every=True) == few
        for scale in (None, 0.5):
            ref = F.scaled_dot_product_attention(q, k, v, scale=scale)
            got = flash_hacc.scaled_dot_product_attention(q, k, v, scale=scale, every=True)
            torch.testing.assert_close(got, ref, rtol=0, atol=2e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("d", [8, 40, 64, 72, 128, 192, 256])
def test_large_values_do_not_overflow(d: int) -> None:
    """Equal scores and v ~ 6e3: the plain sum over a tile of 64 keys is 6 times the fp16 range."""
    q = torch.ones(2, 3, 300, d, device="cuda").half()
    v = (5e3 + 2e3 * torch.rand(2, 3, 300, d, device="cuda")).half()
    ref = F.scaled_dot_product_attention(*map(torch.Tensor.float, (q, q, v)))
    torch.testing.assert_close(flash_hacc.attention(q, q, v).float(), ref, rtol=2e-3, atol=0)


@pytest.mark.gpu
def test_a_query_without_keys_is_zero() -> None:
    q = torch.randn(1, 2, 100, 64, device="cuda").half()
    keep = torch.ones(1, 1, 100, 100, dtype=torch.bool, device="cuda")
    keep[:, :, 7] = False
    keep[:, :, 9, :64] = False
    out = flash_hacc.attention(q, q, q, bias=flash_hacc._rows(keep, 100))
    ref = F.scaled_dot_product_attention(q.float(), q.float(), q.float(), attn_mask=keep)
    assert not out[:, :, 7].any()
    torch.testing.assert_close(out.float(), ref, rtol=0, atol=5e-3)


@pytest.mark.gpu
@pytest.mark.usefixtures("desktop")
@pytest.mark.parametrize("cross", [False, True])
def test_varlen_equals_per_segment_attention(monkeypatch: pytest.MonkeyPatch, *, cross: bool) -> None:
    """Packed segments (LightGlue's sides `[m_0, n_0, m_1, n_1, ...]`), strided q / k / v: each segment's queries
    over its own keys or (`cross`) its partner's give the bits of `attention` on that segment alone."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    monkeypatch.setattr(flash_hacc, "_is_wide", lambda *_, **__: False)  # `varlen` has 64 queries per block only
    lens = [300, 1, 700, 513, 64, 130]
    cu = [0, *itertools.accumulate(lens)]
    keys = [j ^ 1 if cross else j for j in range(len(lens))]
    g = torch.Generator("cuda").manual_seed(1 + 2 * cross)
    qkv = torch.randn(cu[-1], 3, 4, 64, device="cuda", generator=g).half() * 2
    q, k, v = qkv.unbind(1)  # row stride 768
    layout = [
        torch.tensor(t, device="cuda", dtype=torch.int32) for t in (cu, [cu[j] for j in keys], [lens[j] for j in keys])
    ]
    try:
        out = flash_hacc.varlen(q, k, v, *layout, max(lens))
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    for s, j in enumerate(keys):
        a, b, c, e = cu[s], cu[s + 1], cu[j], cu[j + 1]
        ref = flash_hacc.attention(*(t[None].transpose(1, 2) for t in (q[a:b], k[c:e], v[c:e])))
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
@pytest.mark.parametrize(("kh", "kw"), [(17, 24), (8, 10), (5, 6), (32, 32), (64, 64), (45, 80)])
@pytest.mark.parametrize("d", [64, 80])
@pytest.mark.parametrize("scores", ["fp32", "fp16"])
def test_rel_pos_matches_dense_bias(kh: int, kw: int, d: int, scores: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if d not in flash_hacc.RP_DIMS:
        pytest.skip("a head dim of AMD GPUs")
    g = torch.Generator("cuda").manual_seed(kh * kw)
    b, h, n = 1, 3, kh * kw
    q, k, v = (torch.randn(b, n, h, d, device="cuda", generator=g).half().transpose(1, 2) for _ in range(3))
    rel_h = (torch.randn(b, h, n, kh, device="cuda", generator=g) * 0.5).half()
    rel_w = (torch.randn(b, h, n, kw, device="cuda", generator=g) * 0.5).half()
    try:
        o = flash_hacc.attention_rp(q, k, v, rel_h, rel_w, kw, fp16_scores=scores == "fp16")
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
    """The SD2 fast path during a `kernels` call equals the module's own SDPA attention at SD2.1 scales."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks.shared.sd2.net import fast, unet  # noqa: PLC0415 - GPU-only test

    torch.manual_seed(0)
    a = unet.Attention(320, 8).cuda().half()
    with torch.no_grad():
        a.to_q.weight.mul_(60)
        a.to_k.weight.mul_(8)
    x = torch.randn(2, 1536, 320, device="cuda").half()
    try:
        with torch.inference_mode():
            with swapped(flash_hacc.TORCH_OPS):
                o = fast.Fast.self_attention(SimpleNamespace(gemm=None), SimpleNamespace(attn1=a), x)
            o, ref = a.to_out[0](o), a(x)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    assert torch.isfinite(o).all()
    assert (o.float() - ref.float()).abs().max().item() < 2e-2 * ref.abs().max().item()


@pytest.mark.gpu
@pytest.mark.parametrize(("keys", "d"), [(49, 32), (64, 48), (196, 40), (256, 128)])
def test_window_attention_rounds_like_pytorch(keys: int, d: int) -> None:
    """Few keys and a bias: the partial sum of 64 keys is the output, so it must not round in fp16."""
    torch.manual_seed(keys)
    q, k, v = (torch.randn(16, 4, keys, d, device="cuda").half() for _ in range(3))
    bias = torch.randn(1, 4, keys, keys, device="cuda").half()
    exact = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=bias.double())
    ours = flash_hacc.attention(q, k, v, bias=flash_hacc._rows(bias, keys))
    theirs = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    assert (ours - exact).norm() < 1.05 * (theirs - exact).norm()


@pytest.mark.gpu
@pytest.mark.parametrize("keys", [49, 196])
def test_a_bias_with_room_after_its_rows_is_not_copied(keys: int) -> None:
    """Rows longer than the keys are read in place, whatever is there; a table that ends with its last key is not."""
    torch.manual_seed(keys)
    q, k, v = (torch.randn(6, 4, keys, 32, device="cuda").half() for _ in range(3))
    table = torch.randn(1, 4, keys, keys, device="cuda").half()
    wide = torch.full((1, 4, keys, -(-keys // 16) * 16), float("nan"), device="cuda", dtype=torch.float16)
    wide[..., :keys] = table
    assert flash_hacc._rows(wide[..., :keys], keys).data_ptr() == wide.data_ptr()
    assert flash_hacc._rows(table, keys).data_ptr() != table.data_ptr()
    same = [flash_hacc.attention(q, k, v, bias=flash_hacc._rows(b, keys)) for b in (wide[..., :keys], table)]
    assert torch.equal(*same)
