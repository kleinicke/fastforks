"""CPU checks for shared CUDA matrix layouts, tile rules and interpolation coordinates."""

import ctypes
import functools
from types import SimpleNamespace

import pytest
import torch

from fastforks._optimize import conv_ops
from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import _gemm, cudnn_hacc, dpt_fused, vit_gemm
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
        ((0, 0), (257, 4096, 1024, 1), True),  # 1.16x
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


@pytest.mark.gpu
@pytest.mark.parametrize("act", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_strips_of_columns_are_the_same_bits(monkeypatch: pytest.MonkeyPatch, *, act: bool, bias: bool) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    x, w, res = (torch.randn(s, device="cuda").half() / 8 for s in ((70, 96), (208, 96), (70, 208)))
    b, scale = (torch.randn(208, device="cuda").half() if bias else None), torch.rand(208, device="cuda")
    dpt, vit = dpt_fused.load(x.device), vit_gemm.load(x.device)

    def results() -> list[torch.Tensor]:
        return [
            dpt.gemm(x, w, b, act="gelu" if act else "none", scale=scale, res=res),
            dpt.gemm(x, w, b, act="gelu", out=torch.empty(70, 256, device="cuda").half()[:, 16:224]),
            vit.gemm(x, w, b, scale=None if act else scale, res=None if act else res, gelu=act),
            vit.gemm(x, w, b, swiglu=act, glu=not act),
            conv_ops._lin_fused(x, w, b, None, conv_ops.GELU if act else 0),
        ]

    with torch.inference_mode():
        want = results()
        for module in (dpt_fused, vit_gemm, conv_ops):
            monkeypatch.setattr(module, "columns", lambda *_: 48)
        for a, e in zip(results(), want, strict=True):
            assert torch.equal(a, e)
        for module in (dpt_fused, vit_gemm, conv_ops):  # and in two parts of the rows
            monkeypatch.setattr(module, "bulk_rows", lambda m, *_: min(m, 64))
        for a, e in zip(results(), want, strict=True):
            assert torch.allclose(a, e, rtol=2e-3, atol=2e-4)  # other tiles sum in another order


@pytest.mark.parametrize(
    ("shape", "plain", "want"),
    [
        ((257, 3840, 1280), True, True),
        ((257, 5120, 1280), False, False),
        ((257, 1280, 5120), False, True),
        ((1370, 3840, 1280), True, False),
        ((4096, 3840, 1280), True, False),
        ((4096, 4608, 1536), True, True),
        ((4096, 1536, 6144), False, False),
        ((730, 3072, 1024), True, True),
        ((4096, 3072, 1024), True, False),
    ],
)
def test_cublas_on_an_orin(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, int, int], *, plain: bool, want: bool
) -> None:
    m, n, k = shape
    for name in ("_a100", "newer_tensor_cores"):
        monkeypatch.setattr(_gemm, name, lambda _: False)
    monkeypatch.setattr(_gemm, "_orin", lambda _: True)
    props = SimpleNamespace(multi_processor_count=8, is_integrated=True, major=8, minor=7)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    assert _gemm.by_cublas(0, m * n * k, k, plain=plain) is want
    assert _gemm.columns.__wrapped__(m, n, k, 0) == (512 if m == 4096 else n)


@pytest.mark.parametrize(
    ("shape", "want"),
    [
        ((257, 1280, 5120), True),
        ((257, 6144, 1536), False),
        ((4097, 6144, 1536), True),
        ((4097, 1536, 1536), True),
        ((4097, 4096, 1024), False),
        ((49, 512, 2048), False),
        ((196, 512, 2048), True),
    ],
)
def test_hipblaslt_on_an_amd_gpu(monkeypatch: pytest.MonkeyPatch, shape: tuple[int, int, int], *, want: bool) -> None:
    m, n, k = shape
    monkeypatch.setattr(torch.version, "hip", "7.17", raising=False)
    assert _gemm.by_cublas(0, m * n * k, k, plain=False) is want


@pytest.mark.parametrize(
    ("shape", "rows"),
    [
        ((257, 1024, 4096), 256),
        ((261, 1024, 4096), 256),
        ((256, 1024, 4096), 256),
        ((201, 1024, 4096), 201),
        ((257, 1280, 5120), 257),  # 20 tiles for 8 SMs, and cuBLAS
        ((1025, 1280, 5120), 1024),
        ((1370, 1024, 4096), 1370),
        ((257, 4096, 1024), 257),
        ((5, 1024, 4096), 5),
    ],
)
def test_the_class_token_gets_a_launch_of_its_own_on_an_orin(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, int, int], rows: int
) -> None:
    props = SimpleNamespace(multi_processor_count=8, is_integrated=True, major=8, minor=7)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    for name in ("_a100", "newer_tensor_cores", "_orin"):
        monkeypatch.setattr(_gemm, name, lambda _, orin=name == "_orin": orin)
    assert _gemm.bulk_rows.__wrapped__(*shape, 0) == rows
    monkeypatch.setattr(_gemm, "_orin", lambda _: False)
    assert _gemm.bulk_rows.__wrapped__(*shape, 0) == shape[0]


@pytest.mark.parametrize(("m", "strips"), [(433, True), (577, False), (865, True), (1025, False), (1370, True)])
def test_the_tiles_of_a_strip_fill_an_orin(monkeypatch: pytest.MonkeyPatch, m: int, *, strips: bool) -> None:
    monkeypatch.setattr(_gemm, "_orin", lambda _: True)
    props = SimpleNamespace(multi_processor_count=8, is_integrated=True, major=8, minor=7)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setenv("FASTFORKS_ACC", "fp32")
    assert _gemm.columns.__wrapped__(m, 1024, 4096, 0) == (512 if strips else 1024)
    assert not strips or tile.__wrapped__(m, 1024, 4096, 0) == ACC32 + 8


@pytest.mark.parametrize("align", [False, True])
def test_resize_scales_match_fp32_at_the_cuda_boundary(*, align: bool) -> None:
    for src, dst in ((1, 1), (17, 1), (1, 19), (37, 74), (518, 721), (1280, 924), (1919, 127)):
        scale = resize_scale(src, dst, align_corners=align)
        expected = torch.tensor(src - int(align), dtype=torch.float32) / (dst - int(align)) if dst > int(align) else 0
        assert ctypes.c_float(scale).value == float(expected)
