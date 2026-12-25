"""BiRefNet: the card and the vendored network's fastforks changes (einops-free patches, the merged offset conv)."""

from __future__ import annotations

import sys
import types
import weakref

import pytest
import torch
import torch.nn.functional as F

from fastforks import matting
from fastforks._core import registry
from fastforks._core.errors import KernelUnavailableError
from fastforks._core.half import fp16_accumulate
from fastforks._core.upload import capture_uploads
from fastforks.kernels import torch_ln, vit_gemm
from fastforks.matting.models.birefnet import model
from fastforks.matting.models.birefnet.net.birefnet import SUM_CAT, _cat_tail, _sum, image2patches
from fastforks.matting.models.birefnet.net.modules.aspp import _ASPPModuleDeformable
from fastforks.shared.swin_v1 import SwinTransformer, fast
from fastforks.shared.swin_v1.fast import _geometry, geometry_stamp


def test_card() -> None:
    for name, backbone in (("birefnet", "swin_v1_l"), ("birefnet-lite", "swin_v1_t")):
        card, variant = registry.cards("matting")[name]
        assert variant.outputs == ("alpha",)
        assert variant.params["backbone"] == backbone
        assert card.licence.code == card.licence.weights == "MIT"
        assert name in matting.list_models()
    card, variant = registry.cards("matting")["rmbg-2.0"]  # BRIA's BiRefNet Swin-L weights, non-commercial
    assert variant.params["backbone"] == "swin_v1_l"
    assert card.variant_licence(variant).weights == "CC-BY-NC-4.0"
    assert card.status(variant).commercial == "no"


def test_image2patches() -> None:
    """`b c (hg h) (wg w) -> b (c hg wg) h w` as einops: channel-major, then grid row, then grid column."""
    x = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).reshape(2, 3, 4, 6)
    got = image2patches(x, 2, 3, transformation="b c (hg h) (wg w) -> b (c hg wg) h w")
    want = torch.stack(
        [x[:, c, i * 2 : i * 2 + 2, j * 2 : j * 2 + 2] for c in range(3) for i in range(2) for j in range(3)], 1
    )
    assert torch.equal(got, want)


@pytest.mark.parametrize("fused", [False, True], ids=["upstream", "sum-cat"])
def test_sum_cat_is_the_concatenation(*, fused: bool) -> None:
    """The decoder's `cat((a + b, tail), 1)` as `_sum` + `_cat_tail`: the same values, channels-last when fused."""
    g = torch.Generator().manual_seed(0)
    a, b, tail = (
        torch.randn(1, c, 6, 10, generator=g).half().contiguous(memory_format=torch.channels_last) for c in (8, 8, 3)
    )
    token = SUM_CAT.set(fused)
    try:
        got = _cat_tail(_sum(a, b, tail.shape[1]), tail)
        assert torch.equal(_sum(a, b, 0), a + b)  # no detail branch: the plain sum
    finally:
        SUM_CAT.reset(token)
    assert torch.equal(got, torch.cat((a + b, tail), 1))
    assert got.is_contiguous(memory_format=torch.channels_last)


def test_infinite_batchnorm_variance_keeps_the_output() -> None:
    """`birefnet-hr-matting` publishes one variance as inf: the channel is its bias, now without the inf."""
    torch.manual_seed(0)
    bn = torch.nn.BatchNorm2d(4).eval()
    bn.running_var[1], bn.running_mean[1], bn.bias.data[1] = torch.inf, 57.5, 0.25
    x = torch.randn(1, 4, 5, 6) * 100
    want = bn(x)
    model._finite_batchnorms(bn)
    assert torch.isfinite(bn.running_var).all()
    assert torch.equal(bn(x), want)


def test_merged_offset_conv() -> None:
    """The kernels runner's one conv = upstream's offset conv, then its modulator conv (channel order of `om`)."""
    torch.manual_seed(0)
    m = _ASPPModuleDeformable(16, 16, 3, padding=1).eval()
    dc = m.atrous_conv
    x = torch.randn(1, 16, 8, 8)
    want = torch.cat((dc.offset_conv(x), dc.modulator_conv(x)), 1)
    model._prepare_aspp(m)
    torch.testing.assert_close(m._om(x), want)  # ty: ignore[call-non-callable]
    assert m._w.shape == (9 * 16, 16)
    assert set(m.state_dict()) == {"_om.weight", "_om.bias"}  # no second copy of the packed convolutions


def test_swin_sdpa_mask_stride(monkeypatch) -> None:
    """Shared swin_v1 (BiRefNet, RMBG-2.0, BEN2, InSPyReNet): the bias mask has stride 1 in its last dim.

    CUDA's fused SDPA kernels reject any other mask layout and fall back to the math path (2-10x slower).
    """
    seen = []
    sdpa = F.scaled_dot_product_attention

    def spy(*args, attn_mask=None, **kwargs):
        seen.append(attn_mask)
        return sdpa(*args, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    net = SwinTransformer(embed_dim=16, depths=[2, 2], num_heads=[2, 4], window_size=4, out_indices=(0, 1))
    net.eval()  # upstream's `train` returns None
    with torch.no_grad():
        net(torch.randn(1, 3, 64, 64))
    assert len(seen) == 4  # a plain and a shifted-window block per stage
    assert all(m is not None and m.stride(-1) == 1 for m in seen), [m.stride() for m in seen if m is not None]


def test_swin_capture_holds_evicted_geometry() -> None:
    """A recording retains exactly the cached indices and mask it read."""
    net = SwinTransformer(embed_dim=16, depths=[2, 2], num_heads=[2, 4], window_size=4, out_indices=(0, 1))
    net.eval()
    fast(net)
    x = torch.randn(1, 3, 44, 52)
    with torch.inference_mode(), capture_uploads() as inputs:
        net(x)
    block = net.layers[0].blocks[1]
    geometry = _geometry(block.H, block.W, block.window_size, block.shift_size, x.device, x.dtype)
    assert geometry.padding.numel()
    assert geometry.mask is not None
    assert any(v is block.attn._fast_bias for v in inputs)
    refs = [weakref.ref(t) for t in (geometry.to_windows, geometry.to_image, geometry.padding, geometry.mask)]
    del geometry
    _geometry.cache_clear()
    assert all(ref() is not None and any(ref() is v for v in inputs) for ref in refs)
    inputs.clear()
    assert all(ref() is None for ref in refs)


def test_swin_capture_cannot_build_a_missing_cuda_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    """A late cache miss can retry with a checked eager forward before recording."""
    monkeypatch.setattr(sys, "platform", "linux")
    _geometry.cache_clear()
    before = geometry_stamp()
    with capture_uploads(), pytest.raises(RuntimeError, match="Swin geometry was evicted"):
        _geometry(9, 13, 7, 3, torch.device("cuda:0"), torch.float16)
    assert geometry_stamp() == before


@pytest.mark.gpu
@torch.inference_mode()
def test_swin_gemm_path_is_as_close_as_the_modules() -> None:
    """`fast(gemm=vit_gemm)` (BiRefNet, BEN2, InSPyReNet): qkv, projection and MLP on `vit_gemm` are as close to the
    fp32 network as the modules' fp16-accumulate cuBLAS GEMMs (padded windows and shifts: 72 x 88 input)."""
    try:
        gemm = vit_gemm.load(torch.device("cuda"))
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    calls = []

    class Spy:
        def gemm(self, *args, **kwargs):  # forwards to `VitGemm.gemm`
            calls.append(args[1].shape)
            return gemm.gemm(*args, **kwargs)

    torch.manual_seed(0)
    nets = [
        SwinTransformer(embed_dim=64, depths=[2, 2], num_heads=[2, 4], window_size=4, out_indices=(0, 1))
        for _ in range(3)
    ]
    for n in nets[1:]:
        n.load_state_dict(nets[0].state_dict())
    for n in nets:
        n.eval()  # upstream's `train` returns None
    ref, plain, kern = (n.cuda() for n in nets)
    fast(ref)
    fast(plain.half())
    fast(kern.half(), gemm=Spy())  # ty: ignore[invalid-argument-type]
    x = torch.randn(1, 3, 72, 88, device="cuda")
    want = ref(x)
    with fp16_accumulate():
        got_plain, got_kern = plain(x.half()), kern(x.half())
    assert len(calls) == 16  # 4 blocks: qkv, projection, fc1, fc2
    for w, p, k in zip(want, got_plain, got_kern, strict=True):
        err_plain, err_kern = (p.float() - w).abs(), (k.float() - w).abs()
        assert err_kern.max() <= 1.25 * err_plain.max() + 1e-3
        assert err_kern.mean() <= 1.25 * err_plain.mean()


@pytest.mark.gpu
@torch.inference_mode()
def test_swin_norm_path_is_as_close_as_the_modules() -> None:
    """`fast(norm=torch_ln)` (BiRefNet, BEN2, InSPyReNet): the blocks' roll, window gather and padding inside their two
    norms, as close to the fp32 network as the modules' fp16 LayerNorms (padded windows and shifts: 72 x 88 input)."""
    try:
        torch_ln.load(torch.device("cuda"))
    except KernelUnavailableError as e:
        pytest.skip(str(e))
    calls = []

    def spy(name):  # records the call and forwards to `torch_ln.<name>`
        def call(*args, **kwargs):
            calls.append((name, kwargs.get("shift", 0)))
            return getattr(torch_ln, name)(*args, **kwargs)

        return call

    funcs = {n: spy(n) for n in ("layer_norm_windows", "add_layer_norm")}
    norm = types.SimpleNamespace(fits_windows=torch_ln.fits_windows, **funcs)
    torch.manual_seed(0)
    nets = [
        SwinTransformer(embed_dim=64, depths=[2, 2], num_heads=[2, 4], window_size=4, out_indices=(0, 1))
        for _ in range(3)
    ]
    for n in nets[1:]:
        n.load_state_dict(nets[0].state_dict())
    for n in nets:
        n.eval()  # upstream's `train` returns None
    ref, plain, kern = (n.cuda() for n in nets)
    fast(ref)
    fast(plain.half())
    fast(kern.half(), norm=norm)  # ty: ignore[invalid-argument-type]
    x = torch.randn(1, 3, 72, 88, device="cuda")
    want, got_plain, got_kern = ref(x), plain(x.half()), kern(x.half())
    # 4 blocks (2 shifted by 2): both norms each
    assert sorted(calls) == sorted(
        [("layer_norm_windows", 0), ("layer_norm_windows", 2), ("add_layer_norm", 0), ("add_layer_norm", 2)] * 2
    )
    for w, p, k in zip(want, got_plain, got_kern, strict=True):
        err_plain, err_kern = (p.float() - w).abs(), (k.float() - w).abs()
        assert err_kern.max() <= 1.25 * err_plain.max() + 1e-3
        assert err_kern.mean() <= 1.25 * err_plain.mean()
