"""Captured decoder blocks must use their own query and key norm parameters."""

import importlib
import weakref

import pytest
import torch
from torch import nn

from fastforks._core.half import fp16_accumulate
from fastforks.shared.pi3.net.rope import RotaryPositionEmbedding2D
from fastforks.shared.qk_affine import FusedRotary, cached_qk_affine, qk_rotate, rope_swap, rotary_block
from fastforks.shared.rope2d import add_swapped_, rope_forward


class _NormPair(nn.Module):
    def __init__(self, value: int) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(8)
        self.k_norm = nn.LayerNorm(8)
        with torch.no_grad():
            self.q_norm.weight.fill_(value)
            self.k_norm.weight.fill_(value + 1)
            self.q_norm.bias.fill_(-value)
            self.k_norm.bias.fill_(1 - value)


class _Decoder(nn.Module):
    def __init__(self, family: str) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_NormPair(2 * i) for i in range(1, 13)])
        module = importlib.import_module(f"fastforks.{family}.model")
        self.runner = object.__new__(module._Fast)
        self.runner._aff = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([x * weight + bias for weight, bias in map(self.runner.qk_affine, self.blocks)])


@pytest.mark.parametrize(
    "family", ["flow.models.megaflow", "multiview.models.anysplat", "multiview.models.pi3", "multiview.models.vggt"]
)
def test_export_uses_each_blocks_qk_norm(family: str) -> None:
    model = _Decoder(family).eval()
    x = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)
    cache = model.runner._aff
    with torch.no_grad():
        expected = model(x)
        assert len(cache) == len(model.blocks)
        # A compiler trace must read the parameters from each block, independently of the eager cache.
        wrong_affine = cached_qk_affine(model.blocks[0], cache)
        for key in cache:
            cache[key] = wrong_affine
        got = torch.export.export(model, (x,), strict=False).module()(x)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_qk_rotate_is_layernorm_affine_then_rope() -> None:
    """`qk_rotate` = LayerNorm affine, then upstream's rotate-half 2D RoPE per 32-wide (y, x) half, `sin` signed."""
    g = torch.Generator().manual_seed(0)
    nrm, w, bb = (torch.randn(s, generator=g, dtype=torch.float64) for s in ((2, 5, 2, 3, 64), (2, 1, 64), (2, 1, 64)))
    cos = torch.randn(2, 5, 1, 1, 64, generator=g, dtype=torch.float64)
    half = torch.randn(2, 5, 1, 1, 64, generator=g, dtype=torch.float64)
    sgn = torch.tensor(([-1.0] * 16 + [1.0] * 16) * 2, dtype=torch.float64)
    t = nrm * w + bb
    # upstream RoPE2D: per 32-wide half, `t * cos + rotate_half(t) * sin` with rotate_half(a, b) = (-b, a)
    rot = torch.cat([torch.cat([-u[..., 16:], u[..., :16]], -1) for u in t.split(32, -1)], -1)
    torch.testing.assert_close(qk_rotate(nrm, w, bb, cos, half * sgn), t * cos + rot * half)
    assert torch.equal(rope_swap(rope_swap(t)), t)


def test_no_family_copies_rope_swap() -> None:
    """The q/k-affine RoPE families use the shared `rope_swap` / `qk_rotate`, not their own copies."""
    from pathlib import Path  # noqa: PLC0415

    import fastforks  # noqa: PLC0415

    root = Path(fastforks.__file__).parent
    copies = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*.py")
        if "def _swap_index(" in p.read_text(encoding="utf-8")
    )
    assert copies == ["shared/qk_affine.py"], f"use `fastforks.shared.qk_affine.rope_swap` / `qk_rotate`: {copies}"


@pytest.mark.parametrize("sign", [1, -1])
def test_add_swapped_independent_scale_halves(sign: int) -> None:
    x = torch.randn(2, 7, 3, 2, 32)
    scale = torch.randn(2, 7, 1, 2, 32)
    out = torch.randn_like(x)
    a, b = x.chunk(2, -1)
    expected = torch.addcmul(out, torch.cat((sign * b, a), -1), scale)
    add_swapped_(out, x, scale, first_sign=sign)
    assert torch.equal(out, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_rotary_grid_exact_addcmul(dtype: torch.dtype) -> None:
    layer = RotaryPositionEmbedding2D(frequency=100)
    x = torch.randn(2, 1031, 3, 64, device="cuda", dtype=dtype).transpose(1, 2)
    positions = torch.randint(0, 40, (2, 1031, 2), device="cuda")
    original = x.clone()
    cos, sin = layer._compute_frequency_components(32, 1032, x.device, x.dtype)
    sin = torch.cat((-sin[:, :16], sin[:, 16:]), -1)
    c, s = (table[positions].flatten(-2)[:, None] for table in (cos, sin))
    expected = torch.addcmul(x * c, rope_swap(x), s)
    actual = rope_forward(layer, x, positions)
    assert torch.equal(actual, expected)
    assert torch.equal(x, original)


@pytest.mark.gpu
@torch.inference_mode()
def test_affine_keeps_signed_addcmul() -> None:
    nrm, w, b, cos, sin = (
        torch.randn(shape, device="cuda", dtype=torch.float16)
        for shape in ((2, 1025, 2, 5, 64), (2, 1, 64), (2, 1, 64), (2, 1025, 1, 1, 64), (2, 1025, 1, 1, 64))
    )
    y = torch.addcmul(b * cos, rope_swap(b), sin)
    expected = torch.addcmul(y, nrm, w * cos).addcmul_(rope_swap(nrm), rope_swap(w) * sin)
    assert torch.equal(qk_rotate(nrm, w, b, cos, sin), expected)


class _LayerScale(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.rand(width))


def _rotary_module(width: int, heads: int, *, norm: bool, scale: bool) -> nn.Module:
    """A block with the attribute names of the vendored VGGT / Pi3 blocks."""
    blk, a, m = nn.Module(), nn.Module(), nn.Module()
    a.num_heads, a.scale = heads, 64**-0.5
    a.qkv, a.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
    a.q_norm, a.k_norm = (nn.LayerNorm(64) if norm else nn.Identity() for _ in range(2))
    m.fc1, m.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)
    blk.attn, blk.mlp = a, m
    blk.norm1, blk.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
    blk.ls1, blk.ls2 = (_LayerScale(width) if scale else nn.Identity() for _ in range(2))
    return blk


def test_fused_rotary_scale_follows_the_module() -> None:
    """A block built where a freed one was (same `id`) gets its own LayerScale."""
    kernels = object.__new__(FusedRotary)  # without the CUDA libraries
    kernels._scales = weakref.WeakKeyDictionary()
    for _ in range(20):
        ls = _LayerScale(8)
        assert torch.equal(kernels._scale(ls), ls.gamma)
        del ls
    assert not kernels._scales


@pytest.mark.gpu
@pytest.mark.parametrize(("norm", "scale"), [(True, True), (False, False)])  # aggregator / Pi3 output head blocks
@pytest.mark.parametrize(("batch", "tokens"), [(1, 700), (3, 37)])
def test_fused_rotary_block_matches_pytorch(batch: int, tokens: int, *, norm: bool, scale: bool) -> None:
    """The fused passes are as close to the fp32 block as fp16 PyTorch with the runners' GEMM accumulation.

    They only read the input.
    """
    torch.manual_seed(0)
    heads, width = 4, 256
    blk32 = _rotary_module(width, heads, norm=norm, scale=scale).cuda()
    x = torch.randn(batch, tokens, width, device="cuda")
    angle = torch.rand(batch, tokens, 1, 1, 64, device="cuda") * 6
    tab = angle.cos(), angle.sin()

    def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, s: float) -> torch.Tensor:
        o = nn.functional.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v)), scale=s)
        return o.transpose(1, 2).reshape(batch, tokens, width)

    def run(blk: nn.Module, x: torch.Tensor, fused: FusedRotary | None) -> torch.Tensor:
        t = (tab[0].to(x.dtype), tab[1].to(x.dtype))
        return rotary_block(blk, x, t, attention=attention, affine=lambda a: cached_qk_affine(a, {}), fused=fused)

    kernels = FusedRotary(torch.device("cuda"))
    with torch.no_grad():
        want = run(blk32, x, None)
        blk16, x16 = blk32.half(), x.half()
        keep = x16.clone()
        with fp16_accumulate():
            plain = run(blk16, x16, None).float()
        fused = run(blk16, x16, kernels).float()
    assert torch.equal(x16, keep)
    assert (fused - want).abs().mean() <= 1.1 * (plain - want).abs().mean()
    with torch.enable_grad():  # autograd takes the PyTorch path: gradients reach the q / k projection
        run(blk16, x16, kernels).float().sum().backward()
    assert blk16.attn.qkv.weight.grad[: 2 * width].abs().sum() > 0
