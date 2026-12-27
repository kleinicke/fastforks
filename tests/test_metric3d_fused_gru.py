"""Metric3D kernels: a decoder iteration on the shared GRU steps matches upstream's three update-block calls."""

from __future__ import annotations

import copy

import pytest
import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks.depth.models.metric3d import model as M
from fastforks.depth.models.metric3d.net.raft_depth_normal_dpt5 import BasicMultiUpdateBlock
from fastforks.shared import cnn_kernels


@pytest.mark.gpu
@pytest.mark.slow  # loads the kernel libraries (~2 s)
@pytest.mark.parametrize("batch", [1, 2])
@torch.inference_mode()
def test_iteration_matches_update_block_calls(batch: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    dev = torch.device("cuda")
    try:
        cnn_kernels.load(dev)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    torch.manual_seed(0)
    ref = BasicMultiUpdateBlock(M._config(), hidden_dims=[128] * 3, out_dims=6).to(dev).eval()
    for p in ref.parameters():  # the vendored convs are not initialised
        torch.nn.init.normal_(p, std=0.02)
    new = copy.deepcopy(ref)
    M._prepare_grus(new)
    cl, sizes = torch.channels_last, ((24, 40), (14, 23), (7, 12))
    net = [torch.randn(batch, 128, *hw, device=dev).tanh().half().contiguous(memory_format=cl) for hw in sizes]
    ctx = [torch.randn(batch, 384, *hw, device=dev).half().contiguous(memory_format=cl) for hw in sizes]
    flow = torch.randn(batch, 6, *sizes[0], device=dev)
    inp = [c.float().split(128, 1) for c in ctx]
    want = [h.float() for h in net]
    want = ref(want, inp, iter32=True, iter16=False, iter08=False, update=False)
    want = ref(want, inp, iter32=True, iter16=True, iter08=False, update=False)
    want, _, want_delta = ref(want, inp, None, flow, iter32=True, iter16=True, return_mask=False)
    with torch.autocast("cuda", dtype=torch.float16):
        delta = M._iteration(new, net, ctx, flow)
    for a, b in zip([*net, delta], [*want, want_delta], strict=True):
        torch.testing.assert_close(a.float(), b.float(), rtol=0, atol=0.01)
