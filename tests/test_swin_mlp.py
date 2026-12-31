"""`swin_mlp` / `fused_mlp.residual_mlp_`: the Swin MLP half in one kernel, for every width and both norm orders, as
close to the fp32 reference as the module path in fp16 (fp16-accumulate GEMMs), row tails and the fallbacks."""

import pytest
import torch
from torch import nn

from fastforks._core.half import fp16_accumulate
from fastforks.kernels import swin_mlp
from fastforks.shared.swin_sr import fused_mlp

SMALLEST = min(swin_mlp._smem(warps, int(name.rsplit("_", 1)[1])) for name, warps in swin_mlp.CONFIGS.items())
"""Shared memory of the smallest block: none fits Turing."""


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
def test_fused_mlp_matches_module_path(c: int, post: bool, block_memory) -> None:  # noqa: FBT001 - parametrized
    block_memory(SMALLEST)
    if torch.version.hip and c > 244:
        pytest.skip("no kernel on AMD GPUs")
    torch.manual_seed(c)
    block = _Block(c).cuda().half().eval()
    x = torch.randn(2, 1037, c, device="cuda").half()  # 2074 rows: not a multiple of any block's rows
    ref = _reference(block, x, post=post)
    with fp16_accumulate():
        plain = fused_mlp.residual_mlp_(block, x.clone(), post=post)
        assert fused_mlp.attach(block, post=post)
        fused = fused_mlp.residual_mlp_(block, x.clone(), post=post)
    err_plain, err_fused = (plain.float() - ref).abs(), (fused.float() - ref).abs()
    # an Orin's cuBLAS keeps fp32 sums, also in `fp16_accumulate`: the kernel's fp16 sums are up to 2.4x as far off
    near = 2.6 if torch.cuda.get_device_properties(0).is_integrated else 1.25
    assert err_fused.max() <= near * err_plain.max() + 1e-3
    assert err_fused.mean() <= near * err_plain.mean()
    strided, expected = x.clone().transpose(0, 1), x.clone().transpose(0, 1)  # not contiguous: the module path
    with fp16_accumulate():
        fused_mlp.residual_mlp_(block, strided, post=post)
        expected.add_(block.norm2(block.mlp(expected)) if post else block.mlp(block.norm2(expected)))
    assert torch.equal(strided, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("terms", ["add", "add+add2", "add+padded", "add+padded+gate", "add, post"])
@torch.inference_mode()
def test_folded_residual_matches_separate_adds(terms: str, block_memory) -> None:
    """The attention projection and HAT's scaled convolution (`add`, `add2`) summed in the kernel's load: bit-equal to
    the separate fp16 adds before the kernel, written into `add`, the block input only read; `add2` also with padded
    rows (HAT-x4: 180 of 184 channels) and gated per batch and channel (HAT's channel attention, rounded as
    `add2 * gate`), and before a post-norm MLP (Swin2SR). A non-contiguous `x` takes the unfused adds."""
    block_memory(SMALLEST)
    block, post = _Block(180).cuda().half().eval(), terms.endswith("post")
    assert fused_mlp.attach(block, post=post)
    x, add = torch.randn(2, 1037, 180, device="cuda").half(), torch.randn(2, 1037, 180, device="cuda").half()
    add2, scale2, gate = None, 1.0, None
    if "add2" in terms or "padded" in terms:
        width = 184 if "padded" in terms else 180
        add2, scale2 = torch.randn(2, 1037, width, device="cuda").half()[..., :180], 0.01
    if terms.endswith("gate"):
        gate = torch.rand(2, 180, device="cuda").half()
    term = add2 if gate is None or add2 is None else add2 * gate.unsqueeze(1)
    summed = add + x if term is None else (add + x).add_(term, alpha=scale2)
    with fp16_accumulate():
        expected = fused_mlp.residual_mlp_(block, summed.clone(), post=post)
        x0, out = x.clone(), add.clone()
        assert fused_mlp.residual_mlp_(block, x, post=post, add=out, add2=add2, scale2=scale2, gate=gate) is out
        assert torch.equal(x, x0)
        assert torch.equal(out, expected)
        strided = x.transpose(0, 1).contiguous().transpose(0, 1)
        assert not strided.is_contiguous()
        out = fused_mlp.residual_mlp_(block, strided, post=post, add=add.clone(), add2=add2, scale2=scale2, gate=gate)
    assert torch.equal(out, expected)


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
def test_block_without_drop_path(block_memory) -> None:
    """HAT's OCAB has no `drop_path`: the module-call fallback and the kernel both run it."""
    block_memory(SMALLEST)
    block = _Block(180).cuda().half().eval()
    del block.drop_path
    x = torch.randn(300, 180, device="cuda").half()
    with fp16_accumulate():
        expected = x + block.mlp(block.norm2(x))
        assert torch.equal(fused_mlp.residual_mlp_(block, x.clone()), expected)
        assert fused_mlp.attach(block)
        fused = fused_mlp.residual_mlp_(block, x.clone())
    torch.testing.assert_close(fused, expected, rtol=0, atol=0.02 * float(expected.abs().max()))
