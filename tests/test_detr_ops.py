"""`detr_ops`: the fused deformable attention against the PyTorch path, the fused input step bit-exact to `prepare`."""

from __future__ import annotations

import copy

import pytest
import torch

from fastforks.detection._rtdetr_runner import prepare
from fastforks.detection.models.dfine.net import DeformableAttention
from fastforks.kernels import detr_ops
from fastforks.shared.pil_resize import pil_passes


@pytest.mark.gpu
@pytest.mark.parametrize("points", [[4, 4, 4], [3, 6, 3], [2, 2, 2, 2]])
def test_deformable_attention_matches_pytorch(points: list[int]) -> None:
    """Strided level views, per-level point counts, batch 2: the fused kernel is as close to float32 as the fp16 path.

    The fp16 PyTorch path rounds the sampling grid to float16 (~0.01 px): on noise maps that moves its output by ~0.03,
    so both are compared with the float32 PyTorch path (measured: fused 5-8e-3, fp16 2-3e-2; fp16 projections).
    """
    gen = torch.Generator("cuda").manual_seed(3)
    d, b, q = 256, 2, 37
    attn = DeformableAttention(d, points).cuda().half()
    for p in attn.parameters():
        p.data.normal_(0, 0.05, generator=gen)
    sizes = [(40, 56), (20, 28), (10, 14), (5, 7)][: len(points)]
    flat = torch.randn(b, 8, 32, sum(h * w for h, w in sizes), device="cuda", dtype=torch.float16, generator=gen)
    maps, start = [], 0
    for h, w in sizes:  # [B * heads, dh, h, w] views of one buffer, as the decoders pass them
        maps.append(flat[..., start : start + h * w].reshape(b * 8, 32, h, w))
        start += h * w
    query = torch.randn(b, q, d, device="cuda", dtype=torch.float16, generator=gen)
    ref = torch.rand(b, q, 1, 4, device="cuda", generator=gen).half()
    with torch.inference_mode():
        exact = copy.deepcopy(attn).float()(query.float(), ref.float(), [m.float() for m in maps])
        half = attn(query, ref, maps)
        attn.use_kernel(detr_ops)
        got = attn(query, ref, maps)
    assert got.shape == half.shape
    fused, torch_half = ((t.float() - exact).abs().max().item() for t in (got, half))
    assert fused < torch_half / 2, f"max |diff| to float32: fused {fused:.2e}, PyTorch fp16 {torch_half:.2e}"


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(1, 800, 1344), (2, 480, 720), (1, 1500, 700), (1, 300, 400)])
def test_prepare_is_bit_exact(shape: tuple[int, int, int]) -> None:
    """Both of Pillow's pass orders, down- and upscaling: the two launches equal `prepare` + float16 + channels-last."""
    b, h, w = shape
    image = torch.rand(b, 3, h, w, device="cuda", generator=torch.Generator("cuda").manual_seed(h))
    got = detr_ops.prepare(image, pil_passes((h, w), (640, 640), image.device))
    want = prepare(image, 640).half().contiguous(memory_format=torch.channels_last)
    assert got is not None
    assert got.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    one = torch.rand(1, 3, 480, 640, device="cuda")  # only the height resized: the caller's portable step
    assert detr_ops.prepare(one, pil_passes((480, 640), (640, 640), one.device)) is None
