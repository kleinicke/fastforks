"""Weight-free: SAM 3D Body's float16 decoder products (`half_linears`, the kernels runner) match float32;
the block-sparse pose correctives match the dense layer; the keypoint feature samples equal `F.grid_sample`."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastforks._optimize.conv_ops import half_linears
from fastforks.pose.models.sam3dbody import host, mhr, net


@pytest.mark.parametrize("tokens", [1, 64])
def test_half_linears_attention_matches_float32(tokens):
    torch.manual_seed(0)
    ref = net.Attention(net.CONTEXT).eval()
    half = copy.deepcopy(ref)
    half_linears(half)
    query = torch.randn(2, 5, net.DIM)
    key, value = torch.randn(2, tokens, net.CONTEXT), torch.randn(2, tokens, net.CONTEXT)
    with torch.inference_mode():
        want, got = ref(query, key, value), half(query, key, value)
    assert {p.dtype for p in half.parameters()} == {got.dtype} == {torch.float16}
    torch.testing.assert_close(got.float(), want, atol=2e-3, rtol=1e-2)


def test_half_linears_keep_the_decoder_layer_float32():
    torch.manual_seed(0)
    ref = net.DecoderLayer(first=False).eval()
    half = copy.deepcopy(ref)
    half_linears(half)
    x, image = torch.randn(2, 5, net.DIM), torch.randn(2, 9, net.CONTEXT)
    with torch.inference_mode():
        want, got = (layer(x, image, x.flip(1), image.flip(1)) for layer in (ref, half))
    assert half.ln1.weight.dtype == got.dtype == torch.float32
    torch.testing.assert_close(got, want, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("batch", [1, 3])
def test_block_correctives_equal_the_dense_layer(batch):
    torch.manual_seed(0)
    vertices, groups = 150, 7
    used = torch.rand(vertices, groups) < 0.3
    used[:100, 2] = True  # a block of more than one chunk of vertices
    used[5] = False  # a vertex without correctives
    weight = (torch.randn(vertices, 3, groups, mhr._BLOCK) * used[:, None, :, None]).reshape(vertices * 3, -1)
    hidden = torch.randn(batch, weight.shape[1]).relu()
    blocks, dense = mhr._BlockLayer(weight, torch.device("cpu"), torch.float32), mhr._DenseLayer(weight)
    torch.testing.assert_close(blocks(hidden), dense(hidden))
    keep = torch.tensor([5, 0, 99, 149])
    torch.testing.assert_close(blocks.subset(keep).weight, dense.subset(keep).weight, rtol=0, atol=0)
    numpy = host._BlockLayer(weight.numpy())  # the MLX runner's
    np.testing.assert_allclose(numpy(hidden.numpy()), dense(hidden).reshape(batch, -1).numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(numpy.subset(keep.numpy()).weight, dense.subset(keep).weight.numpy())
    stored = host._BlockLayer.from_tables(numpy.tables())  # the conversion cache's form: no dense weight
    assert np.array_equal(stored(hidden.numpy()), numpy(hidden.numpy()))
    np.testing.assert_array_equal(stored.subset(keep.numpy()).weight, numpy.subset(keep.numpy()).weight)


@pytest.mark.parametrize("batch", [1, 2])
def test_keypoint_samples_equal_grid_sample(batch):
    torch.manual_seed(0)
    features = torch.randn(batch, 1280, 32, 32).permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)  # channels-last
    crop = torch.rand(batch, 70, 2) * 1.4 - 0.7  # some outside (zeros)
    want = F.grid_sample(features, (crop * 2)[:, :, None], align_corners=False)[..., 0].transpose(1, 2)
    assert torch.equal(net.sample(features, crop), want)
