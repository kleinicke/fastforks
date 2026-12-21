"""Memory reuse for the related LoopMap and VGGT-Omega depth decoders."""

from types import SimpleNamespace

import pytest
import torch

from fastforks._core.patch import override
from fastforks.multiview._dense import fuse_pyramid
from fastforks.multiview.models.loopmap import model as loop
from fastforks.multiview.models.loopmap.net.heads import dense_head as loop_head
from fastforks.multiview.models.vggt_omega import model as omega
from fastforks.multiview.models.vggt_omega.net.models.heads import dense_head as omega_head


@pytest.mark.parametrize("head", [loop_head, omega_head])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
@torch.inference_mode()
def test_fusion_consumes_only_private_list(head, layout):
    channels = [8, 12, 16, 16]
    net = head.DenseHead(dim_in=16, features=8, out_channels=channels).eval()
    pyramid = [
        torch.randn(2, c, h, w).contiguous(memory_format=layout)
        for c, (h, w) in zip(channels, [(12, 20), (6, 10), (3, 5), (2, 3)], strict=True)
    ]
    snapshots = [v.clone() for v in pyramid]
    expected = net.scratch_forward(pyramid.copy())
    features = pyramid.copy()
    actual = fuse_pyramid(net.scratch, features, head.custom_interpolate)
    assert not features
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(pyramid, snapshots, rtol=0, atol=0)


@pytest.mark.gpu
@torch.inference_mode()
def test_loopmap_short_last_group():
    head = (
        loop.DenseHead(dim_in=16, features=8, out_channels=[8, 12, 16, 16], intermediate_layer_idx=[0, 1, 2, 3])
        .eval()
        .cuda()
    )
    tokens = [torch.randn(1, 5, 17, 16, device="cuda") for _ in range(4)]
    images = torch.randn(1, 5, 3, 48, 80, device="cuda")
    expected = head(tokens, images, 2, frames_chunk_size=2)
    override(head, loop._position, "_apply_pos_embed")
    override(head, loop._scratch, "scratch_forward")
    actual = head(tokens, images, 2, frames_chunk_size=2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@torch.inference_mode()
def test_omega_cache_is_compact_stream_local_and_bounded():
    runner = SimpleNamespace(_pos={})

    def embed(w):
        x = torch.zeros(2, 64, 7, 11, device="cuda", dtype=torch.float16)
        return omega._Fast._pos_embed(runner, x, w, 112)

    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    with torch.cuda.stream(streams[0]):
        expected = embed(176)
        embed(176)
    assert len(runner._pos) == 1
    assert next(iter(runner._pos.values())).shape == (18, 32)
    with torch.cuda.stream(streams[1]):
        second = embed(176)
        assert len(runner._pos) == 2
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=streams[1]):
            replay = embed(176)
        for width in range(177, 205):
            embed(width)
        assert len(runner._pos) == omega._POS_SIZES
        current = embed(176)
        g.replay()
    for stream in streams:
        stream.synchronize()
    for result in (second, current, replay):
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
