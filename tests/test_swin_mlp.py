"""`swin_mlp` / `fused_mlp.residual_mlp_`: the Swin MLP half in one kernel, for every width and both norm orders, as
close to the fp32 reference as the module path in fp16 (fp16-accumulate GEMMs), row tails and the fallbacks."""

import pytest
import torch
from torch import nn

from fastforks._core.half import fp16_accumulate
from fastforks.shared.swin_sr import fused_mlp


class _Mlp(nn.Module):
    def __init__(self, c: int, h: int) -> None:
        super().__init__()
        self.fc1, self.act, self.fc2, self.drop = nn.Linear(c, h), nn.GELU(), nn.Linear(h, c), nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class _Block(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.norm2, self.mlp, self.drop_path = nn.LayerNorm(c), _Mlp(c, 2 * c), nn.Identity()
        g = torch.Generator().manual_seed(c)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * (0.1 if p.ndim > 1 else 0.3))
            self.norm2.weight.add_(1)


def _reference(block: _Block, x: torch.Tensor, *, post: bool) -> torch.Tensor:
    b = _Block(x.shape[-1]).cuda()
    b.load_state_dict(block.state_dict())
    x = x.float()
    return x + (b.norm2(b.mlp(x)) if post else b.mlp(b.norm2(x)))


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("c", "post"),
    [(144, False), (180, False), (212, False), (240, False), (244, False), (276, False), (308, False), (180, True)],
)
@torch.inference_mode()
def test_fused_mlp_matches_module_path(c: int, post: bool) -> None:  # noqa: FBT001 - parametrized
    torch.manual_seed(c)
    block = _Block(c).cuda().half().eval()
    x = torch.randn(2, 1037, c, device="cuda").half()  # 2074 rows: not a multiple of any block's rows
    ref = _reference(block, x, post=post)
    with fp16_accumulate():
        plain = fused_mlp.residual_mlp_(block, x.clone(), post=post)
        assert fused_mlp.attach(block, post=post)
        fused = fused_mlp.residual_mlp_(block, x.clone(), post=post)
    err_plain, err_fused = (plain.float() - ref).abs(), (fused.float() - ref).abs()
    assert err_fused.max() <= 1.25 * err_plain.max() + 1e-3
    assert err_fused.mean() <= 1.25 * err_plain.mean()
    strided, expected = x.clone().transpose(0, 1), x.clone().transpose(0, 1)  # not contiguous: the module path
    with fp16_accumulate():
        fused_mlp.residual_mlp_(block, strided, post=post)
        expected.add_(block.norm2(block.mlp(expected)) if post else block.mlp(block.norm2(expected)))
    assert torch.equal(strided, expected)


@pytest.mark.gpu
@torch.inference_mode()
def test_attach_declines_uncovered_blocks() -> None:
    assert not fused_mlp.attach(_Block(96).cuda().half())  # no kernel for C = 96
    assert not fused_mlp.attach(_Block(180).cuda())  # float32 weights
    block = _Block(180).cuda().half()
    block.mlp.act = nn.GELU(approximate="tanh")
    assert not fused_mlp.attach(block)
    assert not fused_mlp.attached(block)


@pytest.mark.gpu
@torch.inference_mode()
def test_block_without_drop_path() -> None:
    """HAT's OCAB has no `drop_path`: the module-call fallback and the kernel both run it."""
    block = _Block(180).cuda().half().eval()
    del block.drop_path
    x = torch.randn(300, 180, device="cuda").half()
    with fp16_accumulate():
        expected = x + block.mlp(block.norm2(x))
        assert torch.equal(fused_mlp.residual_mlp_(block, x.clone()), expected)
        assert fused_mlp.attach(block)
        fused = fused_mlp.residual_mlp_(block, x.clone())
    torch.testing.assert_close(fused, expected, rtol=0, atol=0.02 * float(expected.abs().max()))
