"""triposr kernels: the epilogue-fused ViT layer and transformer block (residuals, GELU, GEGLU) match the plain ones."""

from __future__ import annotations

import copy

import pytest
import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.patch import override
from fastforks.kernels import dpt_fused, vit_gemm
from fastforks.multiview.models.triposr import model as M


@pytest.mark.gpu
@pytest.mark.slow  # the first call loads the kernel libraries (~2 s)
@pytest.mark.parametrize("part", ["vit_layer", "block"])
def test_fused_forward_matches_plain(part: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    dev = torch.device("cuda")
    try:
        monkeypatch.setattr(M, "_FUSED", [dpt_fused.load(dev), vit_gemm.load(dev)])
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    monkeypatch.setattr(M, "_FLASH", [])  # SDPA attention in both
    torch.manual_seed(0)
    ref = (M._ViTLayer(128, 2) if part == "vit_layer" else M._Block(128, 64, 2)).eval()
    ref = ref.to(dev, torch.float16)
    fused = copy.deepcopy(ref)
    if part == "vit_layer":
        override(fused, M._vit_layer_fused)
    else:
        M.geglu_rows_(fused.ff.net[0].proj)
        override(fused, M._block_fused)
    x = torch.randn(2, 77, 128, device=dev).half()
    args = () if part == "vit_layer" else (torch.randn(2, 33, 64, device=dev).half(),)
    with torch.inference_mode():
        want, got = ref(x, *args).float(), fused(x, *args).float()
    torch.testing.assert_close(got, want, rtol=0, atol=0.01 * float(want.abs().max()))
