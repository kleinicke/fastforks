"""CPU checks for shared CUDA matrix layouts, tile rules and interpolation coordinates."""

import ctypes

import pytest
import torch

from fastforks.kernels._gemm import gemm_tile, row_stride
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


def test_gemm_tile_depends_on_device_and_epilogue() -> None:
    assert gemm_tile(4096, 1024, 4096, 8, integrated=True, full_rate=False) == 4
    assert gemm_tile(4096, 1024, 4096, 36, integrated=False, full_rate=False) == 0
    assert gemm_tile(4096, 1024, 4096, 32, integrated=False, full_rate=True) == 4
    assert gemm_tile(4096, 1024, 4096, 32, integrated=False, full_rate=True, wide=False) == 0
    assert gemm_tile(128, 512, 512, 8, integrated=False, full_rate=False) == 2
    assert gemm_tile(128, 512, 512, 36, integrated=False, full_rate=False) == 3


@pytest.mark.parametrize("align", [False, True])
def test_resize_scales_match_fp32_at_the_cuda_boundary(*, align: bool) -> None:
    for src, dst in ((1, 1), (17, 1), (1, 19), (37, 74), (518, 721), (1280, 924), (1919, 127)):
        scale = resize_scale(src, dst, align_corners=align)
        expected = torch.tensor(src - int(align), dtype=torch.float32) / (dst - int(align)) if dst > int(align) else 0
        assert ctypes.c_float(scale).value == float(expected)
