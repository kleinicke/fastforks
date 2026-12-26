"""Marigold V2 kernels: fp16 blocks no further from float32 than bf16 ones; an image out of range runs again in bf16."""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastforks.depth.models.marigold_v2 import model as M
from fastforks.depth.models.marigold_v2.net import dit, nf4
from fastforks.depth.models.marigold_v2.net.dit import HEAD_DIM, HEADS, Block, freqs, rope_tables
from fastforks.depth.models.marigold_v2.net.nf4 import NF4Linear
from fastforks.shared.nf4 import code, pair_lut

DIM = HEADS * HEAD_DIM


def _tensors(dev: torch.device) -> dict[str, torch.Tensor]:
    """One block of random weights with LoRA terms."""
    t, p = {}, "transformer_blocks.0."
    mlp = {"net.0.proj": (DIM, 4 * DIM), "net.2": (4 * DIM, DIM)}
    names = {f"attn.{n}": (DIM, DIM) for n in ("to_q", "to_k", "to_v", "to_out.0", "to_add_out")}
    names |= {f"attn.add_{n}_proj": (DIM, DIM) for n in "qkv"}
    names |= {f"{s}_mlp.{n}": size for s in ("img", "txt") for n, size in mlp.items()}
    for name, (k, n) in names.items():
        t[p + name + ".q"] = torch.randint(0, 256, (n * k // 2,), dtype=torch.uint8, device=dev)
        t[p + name + ".absmax"] = (torch.rand(n * k // 64, device=dev) * 0.04).bfloat16()
        t[p + name + ".bias"] = torch.randn(n, device=dev).bfloat16()
        t[p + name + ".lora_A"] = (torch.randn(16, k, device=dev) * 0.02).bfloat16()
        t[p + name + ".lora_B"] = (torch.randn(n, 16, device=dev) * 0.02).bfloat16()
    for name in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
        t[p + f"attn.{name}.weight"] = torch.rand(HEAD_DIM, device=dev) + 0.5
    for name in ("img_mod", "txt_mod"):
        t[p + name] = (torch.randn(6 * DIM, device=dev) * 100).bfloat16()  # activations beyond 65504 as in the network
    return t


def _float32_parts(layer: NF4Linear, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = layer.lora_a.float(), layer.lora_b.float()
    return F.linear(x, layer.weight().float(), layer.bias.float()), F.linear(F.linear(x, a), b)


@pytest.mark.gpu
@pytest.mark.parametrize("images", [1, 2])
def test_fp16_block(images, monkeypatch) -> None:
    torch.manual_seed(5)
    dev = torch.device("cuda")
    for name, value in (
        ("dequant", M._dequant),
        ("epi", M.nf4),
        ("gemm", M.vit_gemm.load(dev).gemm),
        ("code", code(dev)),
        ("lut", pair_lut(code(dev))),
    ):
        monkeypatch.setattr(NF4Linear, name, value)
    f = freqs(*(x.to(dev) for x in rope_tables()), 9, 12, 10)
    img, txt = torch.randn(images, 120, DIM, device=dev), torch.randn(images, 9, DIM, device=dev)
    t = _tensors(dev)
    block, out = Block(t, 0, last=False, fused=True), {}
    with torch.inference_mode():
        for fp16 in (False, True):
            block.use_fp16(fp16=fp16)
            states = [(img[i : i + 1].clone(), txt[i : i + 1].clone(), txt) for i in range(images)]
            if images == 1:
                block(states[0][0], states[0][1], f)
            else:
                M._group_block(block, states, f)
            out[fp16] = [torch.cat([s[i] for s in states]) for i in (0, 1)]
        monkeypatch.setattr(dit, "BF", torch.float32)
        monkeypatch.setattr(nf4, "BF", torch.float32)
        monkeypatch.setattr(NF4Linear, "_parts", _float32_parts)
        exact = Block(t, 0, last=False)
        pairs = [exact(img[i : i + 1].clone(), txt[i : i + 1].clone(), f) for i in range(images)]
    for i, half, bf in zip((0, 1), out[True], out[False], strict=True):
        want = torch.cat([p[i] for p in pairs])
        assert want.abs().max() > torch.finfo(torch.float16).max
        assert (half - want).norm() <= (bf - want).norm()


def test_overflow_runs_again_in_bf16(monkeypatch, caplog) -> None:
    net = SimpleNamespace(fp16=True)
    net.use_fp16 = lambda *, fp16: setattr(net, "fp16", fp16)
    runner = SimpleNamespace(net=SimpleNamespace(dit=net), ctx=SimpleNamespace(variant=SimpleNamespace(ref="m")))
    runner._depth = lambda x: x * float("nan") if net.fp16 else x
    with caplog.at_level(logging.WARNING):
        out = M.Kernels.__call__(runner, torch.ones(1, 3, 4, 4), None)["depth"]
    assert out.eq(1).all()
    assert not net.fp16
    assert "float16 range" in caplog.text
