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
    y = torch.empty(15, 128, dtype=torch.float16)
    assert row_stride(y[:, 64:], 15, 64, "out", "test") == 128  # a column slice
    with pytest.raises(ValueError, match="not evenly strided"):
        row_stride(y[:, :64], 30, 32, "out", "test")  # the same slice read as [30, 32]


def test_gemm_tile_depends_on_device_and_epilogue() -> None:
    assert gemm_tile(4096, 1024, 4096, 8, integrated=True, full_rate=False) == 4
    assert gemm_tile(4096, 1024, 4096, 36, integrated=False, full_rate=False) == 0
    assert gemm_tile(4096, 1024, 4096, 32, integrated=False, full_rate=True) == 4
    assert gemm_tile(4096, 1024, 4096, 32, integrated=False, full_rate=True, wide=False) == 0
    assert gemm_tile(128, 512, 512, 8, integrated=False, full_rate=False) == 2
    assert gemm_tile(128, 512, 512, 36, integrated=False, full_rate=False) == 3


@pytest.mark.parametrize(
    ("m", "n", "k", "expected", "base"),
    [
        (915712, 32, 32, 2, 0),  # MoGe narrow projection
        (4096, 576, 2304, 2, 0),  # SAM 2 Hiera-L MLP
        (865, 1536, 4096, 2, 0),  # three wide waves versus five narrow
        (865, 1024, 4096, 0, 2),  # two wide waves versus four narrow
        (2498, 576, 1024, 0, 0),  # a partial column needs a sufficiently deep reduction
        (2048, 320, 3072, 2, 2),  # below the measured output width
        (5184, 1024, 4736, 0, 0),  # SAM 3.1 deep projection
        (128, 32, 32, 3, 3),  # under one wave
    ],
)
def test_consumer_tile_covers_half_rate_geforce(m: int, n: int, k: int, expected: int, base: int) -> None:
    def tile(capability=None, sms=36, *, full_rate=False, integrated=False):
        return gemm_tile(m, n, k, sms, capability=capability, integrated=integrated, full_rate=full_rate)

    assert tile((12, 0)) == tile((8, 9)) == tile((8, 6)) == expected
    assert tile() == tile((7, 5)) == base
    assert tile((12, 0), sms=48) == tile((8, 9), sms=48)  # the wave count decides, not the SM count
    assert tile((12, 0), full_rate=True) == tile(full_rate=True)
    assert tile((12, 0), integrated=True) == tile(integrated=True)


@pytest.mark.parametrize("align", [False, True])
def test_resize_scales_match_fp32_at_the_cuda_boundary(*, align: bool) -> None:
    for src, dst in ((1, 1), (17, 1), (1, 19), (37, 74), (518, 721), (1280, 924), (1919, 127)):
        scale = resize_scale(src, dst, align_corners=align)
        expected = torch.tensor(src - int(align), dtype=torch.float32) / (dst - int(align)) if dst > int(align) else 0
        assert ctypes.c_float(scale).value == float(expected)
