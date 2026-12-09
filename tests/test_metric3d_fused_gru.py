"""Metric3D kernels: the CUTLASS GRU step (`_FusedGRU`, gates in the conv epilogues) matches upstream `ConvGRU`."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from fastforks._core.errors import KernelUnavailableError
from fastforks.depth.models.metric3d import model as M
from fastforks.depth.models.metric3d.net.raft_depth_normal_dpt5 import ConvGRU
from fastforks.shared import cnn_kernels


@pytest.mark.gpu
@pytest.mark.slow  # loads the kernel libraries (~2 s)
@pytest.mark.parametrize("inputs", [(128,), (128, 128), (6, 128)])  # gru32, gru16, gru08 (6: depth / conf. / normal)
def test_fused_gru_matches_convgru(inputs: tuple[int, ...]) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    dev = torch.device("cuda")
    try:
        cnn_kernels.load(dev)
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    torch.manual_seed(0)
    gru = ConvGRU(128, sum(inputs)).to(dev).half().eval()
    for conv in (gru.convz, gru.convr, gru.convq):
        nn.Conv2d.reset_parameters(conv)  # the vendored ConvLoRA's reset_parameters leaves the weights uninitialized
    M._merge_gate_convs(gru, channels_last=True)
    gru.convq.weight.data = gru.convq.weight.data.contiguous(memory_format=torch.channels_last)
    M._fused_gru_weights(gru)
    hw, cl = (23, 37), torch.channels_last
    h = torch.randn(1, 128, *hw, device=dev).tanh().half().contiguous(memory_format=cl)
    czr, cq = torch.randn(1, 256, *hw, device=dev).half(), torch.randn(1, 128, *hw, device=dev).half()
    xs = [torch.randn(1, c, *hw, device=dev).half() for c in inputs]
    with torch.inference_mode():
        want = ConvGRU.forward(gru, h, czr[:, :128], czr[:, 128:], cq, *xs).float()
        step = M._FusedGRU(gru, h.clone(), czr, cq)
        for i, x in enumerate(xs, 1):
            step.copy(i, x)
        step.step()
        got = step.h.float()
        state_in_hx = step.hx[:, :128].float()
    torch.testing.assert_close(got, want, rtol=0, atol=0.01)
    torch.testing.assert_close(state_in_hx, got, rtol=0, atol=0)
