"""triposr kernels: the epilogue-fused ViT layer and transformer block (residuals, GELU, GEGLU) match the plain ones."""

from __future__ import annotations

import copy
import itertools

import pytest
import torch
from torch import nn

from fastforks._core.errors import KernelUnavailableError
from fastforks._core.patch import override
from fastforks.kernels import dpt_fused, triposr_ops, vit_gemm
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


@pytest.mark.gpu
@pytest.mark.parametrize(("layers", "res"), [(8, 33), (3, 20), (8, 5)])
def test_grid_mlp_is_the_portable_grid(layers: int, res: int) -> None:
    """Also grids that do not fill the last block, and fewer layers than TripoSR's 8."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    dev = torch.device("cuda")
    try:
        lib = triposr_ops.load(dev)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    if not triposr_ops.supported(layers, dev):
        pytest.skip("the weights do not fit into shared memory")
    torch.manual_seed(0)
    sizes = [120, *[64] * (layers + 1)]
    parts = [m for a, b in itertools.pairwise(sizes) for m in (nn.Linear(a, b), nn.SiLU(inplace=True))]
    decoder = nn.Sequential(*parts, nn.Linear(64, 4)).to(dev).half()
    planes = torch.randn(3, 40, 8, 8, device=dev).half()
    with torch.inference_mode():
        want = M.density_grid(decoder, planes, res)
        _, hidden, last = M.linears(decoder)
        maps = M.plane_maps(decoder, planes, res)
        weights = last.weight[0].float().contiguous(), last.bias[:1].float().contiguous()
        got = triposr_ops.grid_mlp(lib, *maps, *triposr_ops.fragments(hidden), *weights)
    torch.testing.assert_close(got, want, rtol=5e-3, atol=1e-4)
