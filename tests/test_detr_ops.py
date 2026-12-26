"""`detr_ops`: the fused deformable attention against the PyTorch path, the fused input step bit-exact to `prepare`."""

from __future__ import annotations

import copy
from typing import Any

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
@pytest.mark.parametrize("sizes", [[(24, 32)], [(40, 56), (10, 14)]])
@torch.inference_mode()
def test_rfdetr_sampling_matches_pytorch(sizes: list[tuple[int, int]]) -> None:
    """RF-DETR's and (two levels) LW-DETR's attention with one launch: closer to float32 than PyTorch's float16."""
    from fastforks.shared.deform_attn import sampled, use_fast_sampling  # noqa: PLC0415
    from fastforks.shared.rfdetr.net import DeformableAttention as OneLevel  # noqa: PLC0415

    attn: Any = OneLevel()
    if len(sizes) > 1:
        lw = pytest.importorskip("transformers.models.lw_detr.modeling_lw_detr")
        config = lw.LwDetrConfig(d_model=256, num_feature_levels=len(sizes))
        attn = lw.LwDetrMultiscaleDeformableAttention(config, 16, 2)
    attn = attn.cuda().half()
    gen = torch.Generator("cuda").manual_seed(3)
    for p in attn.parameters():
        p.data.normal_(0, 0.05, generator=gen)
    query = torch.randn(2, 37, 256, device="cuda", dtype=torch.float16, generator=gen)
    memory = torch.randn(2, sum(h * w for h, w in sizes), 256, device="cuda", dtype=torch.float16, generator=gen)
    ref = torch.rand(2, 37, 1, 4, device="cuda", generator=gen).half()

    def run(m: Any, q: torch.Tensor, r: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        if len(sizes) == 1:
            return m(q, r, mem, sizes)
        shapes = torch.tensor(sizes, device="cuda")
        return m(q, encoder_hidden_states=mem, reference_points=r, spatial_shapes=shapes, spatial_shapes_list=sizes)[0]

    exact = run(copy.deepcopy(attn).float(), query.float(), ref.float(), memory.float())
    half = run(attn, query, ref, memory)
    use_fast_sampling(attn, sampled)
    got = attn(query, ref, memory, sizes)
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


@pytest.mark.gpu
@pytest.mark.parametrize(("side", "channels_last"), [(7, False), (14, True)])
def test_roi_pool_matches_torchvision(side: int, channels_last: bool) -> None:  # noqa: FBT001 - parametrized
    """All boxes over four float16 maps in one launch = torchvision's float32 ROIAlign level by level, rounded once."""
    tv = pytest.importorskip("torchvision.ops")
    from fastforks.detection.models.rcnn.model import box_levels, pool  # noqa: PLC0415

    g = torch.Generator().manual_seed(0)
    maps = [torch.randn(1, 24, 96 >> i, 160 >> i, generator=g).cuda().half() for i in range(4)]
    centre = torch.rand(400, 2, generator=g) * torch.tensor([640.0, 384.0])
    extent = torch.rand(400, 2, generator=g) ** 3 * torch.tensor([600.0, 360.0]) + 0.01  # most small, some huge
    boxes = torch.cat([centre - extent / 2, centre + extent / 2], 1).cuda()  # some reach outside the image
    boxes[0] = boxes.new_tensor([-20.0, 10.0, 640.0, 384.0])
    boxes[1] = boxes.new_tensor([636.0, 380.0, 640.0, 384.0])  # the last pixel of the map
    level = box_levels(boxes, 4)
    assert set(level.tolist()) == {0, 1, 2, 3}
    want = pool([m.float() for m in maps], boxes, side, tv)
    nhwc = [m.contiguous(memory_format=torch.channels_last) for m in maps]
    got = detr_ops.roi_pool(nhwc, boxes, level, side, channels_last=channels_last)
    assert got.is_contiguous(memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    torch.testing.assert_close(got.float(), want.half().float(), atol=2e-3, rtol=1e-3)
    assert detr_ops.roi_pool(nhwc, boxes[:0], level[:0], side, channels_last=channels_last).shape[0] == 0
