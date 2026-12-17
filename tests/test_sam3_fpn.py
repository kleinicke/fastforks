"""SAM 3 mask pyramid kernels match the fp16 stages used by the image detector."""

import copy
from functools import partial

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import cudnn_hacc, sam3_fpn
from fastforks.kernels.dpt_fused import DptFused
from fastforks.promptable_segmentation.models.sam3 import model as sam3_model
from fastforks.promptable_segmentation.models.sam3.fast import FastEncoder, pixel_decode
from fastforks.promptable_segmentation.models.sam3.net.sam3 import FpnLayer, PixelDecoder

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("layout", ["packed", "nchw", "strided", "unaligned", "mixed"])
def test_nearest_add_matches_pyramid(layout: str) -> None:
    b, c, h, w = 2, 16, 5, 9
    coarse = torch.randn((b, c, h, w), device="cuda", dtype=torch.float16)
    skip = torch.randn((b, c, h * 2, w * 2), device="cuda", dtype=torch.float16)
    if layout in ("packed", "unaligned", "mixed"):
        coarse = coarse.contiguous(memory_format=torch.channels_last)
    if layout in ("packed", "unaligned"):
        skip = skip.contiguous(memory_format=torch.channels_last)
    if layout == "unaligned":
        storage = torch.empty(coarse.numel() + 1, device=coarse.device, dtype=coarse.dtype)
        coarse = storage[1:].as_strided(coarse.shape, coarse.stride()).copy_(coarse)
    if layout == "strided":
        coarse = coarse.transpose(0, 1).contiguous().transpose(0, 1)
        skip = skip.transpose(2, 3).contiguous().transpose(2, 3)
    expected = F.interpolate(coarse, scale_factor=2, mode="nearest") + skip
    got = sam3_fpn.nearest_add(coarse, skip)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", [torch.contiguous_format, torch.channels_last])
def test_affine_relu_uses_conv_storage(fmt: torch.memory_format) -> None:
    x = torch.randn((2, 16, 7, 11), device="cuda", dtype=torch.float16).contiguous(memory_format=fmt)
    scale, shift = torch.randn(2, 2, 16, device=x.device, dtype=x.dtype).unbind()
    expected = torch.addcmul(shift[..., None, None], x, scale[..., None, None]).relu_()
    got = sam3_fpn.affine_relu_(x, scale, shift)
    assert got.data_ptr() == x.data_ptr()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_two_stage_decoder_matches_upstream() -> None:
    torch.manual_seed(17)
    model = PixelDecoder(2).cuda().half().eval()
    for norm in model.norms:
        norm.weight.data.uniform_(0.1, 2)
        norm.bias.data.uniform_(-1, 1)
    feats = [
        torch.randn(2, 256, h, w, device="cuda", dtype=torch.float16).contiguous(memory_format=torch.channels_last)
        for h, w in ((20, 36), (10, 18), (5, 9))
    ]
    for conv in model.conv_layers:  # `Kernels`' layout
        conv.weight.data = conv.weight.data.contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        got = pixel_decode(model, feats)
        reference = copy.deepcopy(model).float()([f.float() for f in feats])
        for conv in model.conv_layers:  # upstream's stages on the same fp16-accumulating convolutions: bit-equal
            conv.forward = partial(
                cudnn_hacc.conv_half_acc, w=conv.weight, b=conv.bias, padding=(1, 1), stride=(1, 1), fuse_bias=True
            )
        expected = model(feats)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    # fp16 accumulation: 0.033 here (cuDNN float32-accumulating: 0.0096); the sam3 golden is unchanged
    assert (got.float() - reference).abs().max() < 0.05


@pytest.mark.parametrize(
    ("h", "w", "oh", "ow"),
    [(288, 288, 720, 1280), (19, 37, 8, 13), (1, 31, 13, 1), (2, 2, 3, 5), (9, 11, 9, 11), (13, 11, 17, 23)],
)
@pytest.mark.parametrize("pattern", ["strided", "zero_boundary"])
def test_bilinear_mask_matches_float_threshold(h, w, oh, ow, pattern) -> None:
    torch.manual_seed(28)
    if pattern == "strided":
        src = torch.randn((3, w, 2, h), device="cuda").permute(0, 2, 3, 1)
    else:
        # Interpolation can land on or very near a zero crossing, including at the edges.
        y = torch.arange(h, device="cuda")[:, None]
        x = torch.arange(w, device="cuda")[None, :]
        src = ((1 - 2 * ((x + y) % 2)).float())[None, None]
    want = F.interpolate(src, (oh, ow), mode="bilinear", align_corners=False) > 0
    got = sam3_fpn.bilinear_mask(src, (oh, ow))
    assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_portable_binary_masks_keep_group_boundaries_exact(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    """Several groups of noncontiguous mask logits match the ungrouped threshold."""
    size = 11, 19
    src = torch.randint(-1, 2, (5, 3, 7, 11), device="cuda").to(dtype).transpose(-1, -2)
    monkeypatch.setattr(sam3_model.Portable, "mask_resize_pixels", 2 * 3 * size[0] * size[1])
    runner = object.__new__(sam3_model.Portable)
    expected = F.interpolate(src, size, mode="bilinear", align_corners=False) > 0
    assert torch.equal(runner.binary_masks(src, size), expected)


@pytest.mark.parametrize("scale", [1, 2, 4])
@torch.inference_mode()
def test_shuffle_level_matches_neck(scale: int) -> None:
    """Compare packed offsets and both pointwise and spatial stages on a rectangular batched grid."""
    device = torch.device("cuda")
    enc = FastEncoder.__new__(FastEncoder)
    enc.fused = DptFused(device)
    layer = FpnLayer(256, 64, scale)
    # Single nonzero per output keeps the two half-accumulation orders exact across cuDNN versions.
    for conv in layer.modules():
        if isinstance(conv, torch.nn.ConvTranspose2d):
            conv.weight.zero_()
            conv.weight[0].uniform_(-1, 1)
        elif isinstance(conv, torch.nn.Conv2d):
            conv.weight.zero_()
            conv.weight[:, 0, 0, 0].uniform_(-1, 1)
    x = torch.randn(2, 256, 9, 13, dtype=torch.float16, device=device).contiguous(memory_format=torch.channels_last)
    enc.shuffle_neck = False
    expected = enc._level(enc._fpn(layer, device), x)
    enc.shuffle_neck = True
    ops = enc._fpn(layer, device)
    assert [op[0] for op in ops][-2:] == ["linear", "conv"]
    assert sum(op[0] == "shuffle" for op in ops) == scale.bit_length() - 1
    torch.testing.assert_close(enc._level(ops, x), expected, atol=0, rtol=0, check_stride=True)
