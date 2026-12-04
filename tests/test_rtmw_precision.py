"""The RTMW-X384 precision recipe preserves residual/activation and selects explicit graph ops."""

import torch

from fastforks._optimize import ops
from fastforks.pose.models.rtmpose.model import _precise_backbone, _precise_conv
from fastforks.shared.padded_conv import pad_out_channels


def test_precise_conv_residual_precedes_activation() -> None:
    x = torch.tensor([[[[-1.0, 1.0]]]], dtype=torch.float16)
    w = torch.ones((1, 1, 1, 1), dtype=torch.float16)
    residual = torch.tensor([[[[2.0, -2.0]]]], dtype=torch.float16)
    result = _precise_conv(x, w, None, residual, (0, 0), (1, 1), 1, channels=1)
    torch.testing.assert_close(result, torch.tensor([[[[1.0, 0.0]]]], dtype=torch.float16))
    assert result.is_contiguous(memory_format=torch.channels_last)


def test_precision_recipe_selects_accumulators() -> None:
    graph = torch.fx.Graph()
    x, w = graph.placeholder("x"), graph.placeholder("w")
    conv = graph.call_function(ops.conv_fused, (x, w, None, None, 0, 1, 3))
    depthwise = graph.call_function(ops.dwconv2, (conv, w, None, 0, 1, 3))
    graph.output(depthwise)
    module = torch.fx.GraphModule(torch.nn.Module(), graph)
    _precise_backbone(module, 64)
    assert conv.target is _precise_conv
    assert conv.kwargs == {"channels": 64, "fused": False}
    assert depthwise.target is ops.dwconv
    graph.lint()


def test_padded_head_convs_match_and_keep_parameters() -> None:
    torch.manual_seed(0)
    head = torch.nn.Sequential(torch.nn.Conv2d(16, 17, 7, 1, 3), torch.nn.Conv2d(17, 24, 7, 1, 3, bias=False))
    x = torch.randn(2, 16, 9, 12)
    want = head(x)
    shapes = {k: v.shape for k, v in head.state_dict().items()}
    pad_out_channels(head)
    assert {k: v.shape for k, v in head.state_dict().items()} == shapes  # same checkpoint keys and shapes
    odd, even = head
    assert odd.get_buffer("padded_weight").shape[0] == 24  # 17 -> 24 output channels
    assert odd.weight.data_ptr() == odd.get_buffer("padded_weight").data_ptr()  # the parameter is a view
    assert "padded_weight" not in even._buffers  # already a multiple of 8: untouched
    torch.testing.assert_close(head(x), want, rtol=1e-5, atol=1e-5)
