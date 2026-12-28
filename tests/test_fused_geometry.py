"""CPU checks for shared CUDA matrix layouts, tile rules and interpolation coordinates."""

import ctypes
import functools
from types import SimpleNamespace

import pytest
import torch

from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import cudnn_hacc
from fastforks.kernels._gemm import ACC32, row_stride, tile
from fastforks.kernels.dpt_fused import resize_scale


def test_packed_and_sliced_rows() -> None:
    x = torch.empty(3, 5, 64, dtype=torch.float16)
    assert row_stride(x, 15, 64, "x", "test") == 64
    assert row_stride(x[..., 16:48], 15, 32, "out", "test") == 64
    with pytest.raises(ValueError, match="not evenly strided"):
        row_stride(x[:, :3], 9, 64, "out", "test")
    with pytest.raises(ValueError, match="contiguous rows"):
        row_stride(x[..., ::2], 15, 32, "x", "test")
    with pytest.raises(ValueError, match="fp16"):
        row_stride(x.bfloat16(), 15, 64, "x", "test")
    y = torch.empty(15, 128, dtype=torch.float16)
    assert row_stride(y[:, 64:], 15, 64, "out", "test") == 128  # a column slice
    with pytest.raises(ValueError, match="not evenly strided"):
        row_stride(y[:, :64], 30, 32, "out", "test")  # the same slice read as [30, 32]


@pytest.mark.parametrize(
    ("x", "w", "more", "match"),
    [
        ((1, 64, 9, 9), (64, 32, 3, 3), {}, "do not fit"),  # a grouped conv's weight
        ((1, 32, 9, 9), (64, 32, 3, 3), {"bias": torch.zeros(60).half()}, "do not fit"),
        ((1, 32, 9, 9), (64, 32, 3, 3), {"bias": torch.zeros(64)}, "float16"),
        ((1, 32, 4, 9, 9), (64, 32, 3, 3, 3), {"dilation": (2, 2, 2)}, "volumes"),
    ],
)
def test_conv_refuses_what_it_would_get_wrong(x: tuple, w: tuple, more: dict, match: str) -> None:
    cl = torch.channels_last if len(x) == 4 else torch.channels_last_3d
    x, w = (torch.zeros(t).half().contiguous(memory_format=cl) for t in (x, w))
    bias, pad = more.get("bias"), (1,) * (x.dim() - 2)
    with pytest.raises(ValueError, match=match):
        conv_fused(x, w, bias, None, pad, pad, 0, dilation=more.get("dilation", pad))


def test_reflection_needs_a_larger_map() -> None:
    with pytest.raises(ValueError, match="larger map"):
        cudnn_hacc._bordered(torch.zeros(1, 8, 3, 9), (3, 1), "reflect")


@pytest.mark.parametrize(
    ("want", "shape", "jetson"),  # the tiles of cards with fp32 sums at half and at full rate; shape: M, N, K, taps
    [
        ((0, 0), (65536, 128, 128, 9), False),
        ((0, 8), (5476, 1024, 4096, 1), False),
        ((1, 8), (197, 3072, 768, 1), False),
        ((1, 7), (64, 8192, 1024, 1), False),
        ((2, 2), (30000, 64, 64, 1), False),
        ((3, 0), (2049, 192, 768, 1), False),  # 128-wide tiles compute a quarter of zeros
        ((4, 4), (915712, 32, 64, 1), False),
        ((14, 4), (307200, 16, 32, 9), False),  # up to 16 output channels
        ((3, 3), (400, 256, 256, 9), False),
        ((5, 5), (50, 768, 768, 1), False),  # too few larger tiles for the SMs
        ((6, 6), (256, 64, 256, 9), False),
        ((0, 0), (1025, 384, 384, 1), True),
        ((8, 8), (4096, 1024, 4096, 1), True),
        ((8, 8), (1370, 1024, 4096, 1), True),
        ((2, 2), (518400, 64, 64, 9), True),  # RAFT's encoder: 5.5 ms, 8.1 with 128 columns
        ((0, 0), (32400, 256, 128, 9), True),
        ((0, 0), (1025, 4096, 1024, 1), True),  # 7 took 1.3x the time
    ],
)
@pytest.mark.parametrize("acc", ["fp16", "fp32"])
def test_tile_of_each_regime(
    monkeypatch: pytest.MonkeyPatch, want: tuple[int, int], shape: tuple[int, int, int, int], acc: str, *, jetson: bool
) -> None:
    props = SimpleNamespace(multi_processor_count=8 if jetson else 36, is_integrated=jetson, major=8, minor=9)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setenv("FASTFORKS_ACC", acc)
    choice = functools.partial(tile.__wrapped__, *shape[:3], 0, taps=shape[3])
    assert choice() == (want[1] + ACC32 if acc == "fp32" else want[0])
    if not jetson:
        props.minor = 0  # A100: 128 x 256 tiles save power it does not lack
        assert choice() != ACC32 + 8


@pytest.mark.parametrize("align", [False, True])
def test_resize_scales_match_fp32_at_the_cuda_boundary(*, align: bool) -> None:
    for src, dst in ((1, 1), (17, 1), (1, 19), (37, 74), (518, 721), (1280, 924), (1919, 127)):
        scale = resize_scale(src, dst, align_corners=align)
        expected = torch.tensor(src - int(align), dtype=torch.float32) / (dst - int(align)) if dst > int(align) else 0
        assert ctypes.c_float(scale).value == float(expected)
