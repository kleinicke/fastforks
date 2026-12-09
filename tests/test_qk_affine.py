"""Captured decoder blocks must use their own query and key norm parameters."""

import importlib

import pytest
import torch
from torch import nn

from fastforks.shared.qk_affine import cached_qk_affine, qk_rotate, rope_swap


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
    copies = sorted(str(p.relative_to(root)) for p in root.rglob("*.py") if "def _swap_index(" in p.read_text())
    assert copies == ["shared/qk_affine.py"], f"use `fastforks.shared.qk_affine.rope_swap` / `qk_rotate`: {copies}"
