"""CUDA stereo operations against their PyTorch definitions (odd sizes, batch 2)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.kernels import linear
from fastforks.kernels import crestereo, stereo_warp
from fastforks.kernels.cudnn_hacc import pad8
from fastforks.stereo.models.las2 import kernels as las2_kernels
from fastforks.stereo.models.las2.net.aggregation_fasternet import AttentionModule
from fastforks.stereo.models.las2.net.submodule import build_correlation_volume
from fastforks.stereo.models.waft_stereo.net.utils import disp_warp

pytestmark = pytest.mark.gpu
CL = torch.channels_last


@pytest.fixture
def dev():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    return torch.device("cuda", torch.cuda.current_device())


def test_waft_stereo_direct_warp_preserves_rounding(dev: torch.device) -> None:
    """Sample a strided disparity map into only the requested channels, including zero borders."""
    gen = torch.Generator(dev).manual_seed(83)
    image = torch.randn(2, 48, 19, 67, device=dev, dtype=torch.float16, generator=gen)
    image = image.contiguous(memory_format=CL)
    disp = torch.randn(2, 1, 19, 134, device=dev, generator=gen)[..., ::2].mul_(25)
    out = torch.full((2, 56, 19, 67), 6, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    dest = out[:, 4:-4]
    stereo_warp.sample_into(image, disp, dest)
    expected = disp_warp(image.float(), disp, padding_mode="zeros").half()
    torch.testing.assert_close(dest, expected, rtol=0, atol=0)
    assert (out[:, :4] == 6).all()
    assert (out[:, -4:] == 6).all()


@pytest.mark.parametrize("layout", [torch.contiguous_format, CL])
def test_direct_warp_by_a_flow_is_grid_sample(dev: torch.device, layout: torch.memory_format) -> None:
    """WAFT's float32 grid and PyTorch's own sampler, bit for bit, with a flow of either layout."""
    gen = torch.Generator(dev).manual_seed(5)
    n, h, w = 2, 19, 67
    image = torch.randn(n, 48, h, w, device=dev, dtype=torch.float16, generator=gen).contiguous(memory_format=CL)
    flow = torch.randn(n, 2, h, w, device=dev, generator=gen).mul_(15).contiguous(memory_format=layout)
    out = torch.full((n, 56, h, w), 6, device=dev, dtype=torch.float16).contiguous(memory_format=CL)
    stereo_warp.sample_into(image, flow, out[:, 4:-4])
    size = torch.tensor([w - 1, h - 1], device=dev)
    y, x = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    grid = (torch.stack([x, y]) + flow).permute(0, 2, 3, 1) * 2 * (1 / size) - 1
    with torch.backends.cudnn.flags(enabled=False):
        expected = F.grid_sample(image.float(), grid, align_corners=True).half()
    torch.testing.assert_close(out[:, 4:-4], expected, rtol=0, atol=0)
    assert (torch.cat([out[:, :4], out[:, -4:]], 1) == 6).all()


@pytest.mark.parametrize("small", [0, 1])
@pytest.mark.parametrize(("h", "w"), [(9, 37), (2, 3)])
def test_crestereo_correlation_by_blocks_is_the_one_by_pixels(dev: torch.device, h: int, w: int, small: int) -> None:
    """The kernel that warps each pixel once, against the one with an offset per neighbour (quarter pixels: exact)."""
    gen = torch.Generator(dev).manual_seed(7)
    left, right = (
        torch.randn(1, 256, h, w, device=dev, generator=gen).half().contiguous(memory_format=CL) for _ in "lr"
    )
    flow = torch.randint(-30, 30, (1, 2, h, w), device=dev, generator=gen) / 4
    y, x = torch.meshgrid(torch.arange(h, device=dev), torch.arange(w, device=dev), indexing="ij")
    own, extra = torch.stack([x, y]) + flow[0], []
    for o in range(9):
        dx, dy = (o % 3 - 1, o // 3 - 1) if small else (o - 4, 0)
        qx, qy = (x + dx).clamp(0, w - 1), (y + dy).clamp(0, h - 1)
        at = torch.stack([qx, qy]) + flow[0][:, qy, qx]
        extra.append(at - own - torch.tensor([dx, dy], device=dev).view(2, 1, 1))
    want, got = (torch.full((1, h, w, 40), 7, device=dev, dtype=torch.float16) for _ in "wg")
    k, size = crestereo.load(dev), (h, w, 40, small)
    offsets = torch.cat(extra)[None].contiguous()
    k.launch("agcl_corr_offset", *linear(h * w * 32), left, right, flow, offsets, want, 1, *size)
    k.launch("agcl_corr_iter", (-(-w // 8), h, 1), (256, 1, 1), left, right, flow, got, *size)
    assert torch.equal(got, want)


@pytest.mark.parametrize(("c", "h", "w", "d"), [(40, 5, 77, 48), (8, 3, 31, 5), (70, 2, 40, 64)])
def test_corr_volume(dev, c, h, w, d):
    k = las2_kernels.stereo_ops.load(dev)
    fl, fr = (torch.randn(2, c, h, w, device=dev).half().contiguous(memory_format=CL) for _ in range(2))
    want = build_correlation_volume(fl.float(), fr.float(), d)
    got = las2_kernels.corr_volume(k, fl, fr, d)
    assert got.is_contiguous(memory_format=CL)
    torch.testing.assert_close(got.float(), want, atol=2e-3, rtol=2e-3)


def test_attention(dev):
    torch.manual_seed(0)
    m: Any = AttentionModule(24, 16).to(dev).eval()
    cost = torch.randn(2, 24, 9, 37, device=dev)
    x = torch.randn(2, 16, 9, 37, device=dev)
    with torch.no_grad():
        want = m(cost, x)
        las2_kernels.prepare(m, dev)
        m.half()
        m.conv0.forward = lambda t: F.conv2d(t, m.conv0.weight, m.conv0.bias).contiguous(memory_format=CL)
        m.conv3.forward = lambda t: F.conv2d(t, m.conv3.weight, m.conv3.bias)
        got = m(cost.half().contiguous(memory_format=CL), x.half().contiguous(memory_format=CL))
    torch.testing.assert_close(got.float(), want, atol=0.05, rtol=0.02)


@pytest.mark.parametrize(("d", "topk"), [(48, 0), (5, 0), (48, 2), (7, 3), (3, 8)])
def test_soft_argmax(dev, d, topk):
    from fastforks.stereo.models.las2.net.submodule import disparity_regression  # noqa: PLC0415

    k = las2_kernels.stereo_ops.load(dev)
    ranks = torch.rand(2, 1, d, 7, 33, device=dev).argsort(2).float()  # distinct costs: no top-k ties
    cost = (ranks * 0.37 - 0.2 * d).half()[:, 0]  # a strided [N, D, H, W] view
    got = las2_kernels.stereo_ops.soft_argmax(k, cost, topk)
    c = cost.float()
    if topk:
        val, ind = c.topk(min(topk, d), 1)
        want = (F.softmax(val, 1) * ind).sum(1, keepdim=True)
    else:
        want = disparity_regression(F.softmax(c, 1), d)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize(("h", "w", "f"), [(5, 9, 4), (3, 7, 2), (1, 1, 4)])
def test_spx_upsample(dev, h, w, f):
    from fastforks.stereo.models.las2.net.submodule import context_upsample  # noqa: PLC0415

    k = las2_kernels.stereo_ops.load(dev)
    low = torch.randn(2, 1, h, w, device=dev) * 10
    logits = torch.randn(2, 16, h * f, w * f, device=dev).half().contiguous(memory_format=CL)[:, :9]  # a slice
    got = las2_kernels.stereo_ops.spx_upsample(k, low, logits, 4.0)
    if f == 4:
        want = context_upsample(low * 4.0, F.softmax(logits.float(), 1))[:, 0]
    else:
        unf = F.unfold(low, 3, 1, 1).reshape(2, 9, h, w)
        want = 4.0 * (F.interpolate(unf, (h * f, w * f), mode="nearest") * F.softmax(logits.float(), 1)).sum(1)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize(("c", "kk", "axis"), [(16, 7, 0), (16, 21, 1), (5, 11, 0), (5, 3, 1)])
def test_dw_line(dev, c, kk, axis):
    k = las2_kernels.stereo_ops.load(dev)
    torch.manual_seed(0)
    x = torch.randn(2, c, 9, 13, device=dev).half().contiguous(memory_format=CL)
    res = torch.randn_like(x).contiguous(memory_format=CL)
    wt, b = torch.randn(c, kk, device=dev), torch.randn(c, device=dev)
    shape = (c, 1, 1, kk) if axis == 0 else (c, 1, kk, 1)
    want = F.conv2d(x.float(), wt.view(shape), b, padding=(0, kk // 2) if axis == 0 else (kk // 2, 0), groups=c)
    want = want + res.float()
    got = las2_kernels.stereo_ops.dw_line(k, x, wt.t().contiguous(), b, axis, res=res, out=res)  # in place
    assert got.data_ptr() == res.data_ptr()
    torch.testing.assert_close(got.float(), want, atol=1e-2, rtol=2e-3)


@pytest.mark.parametrize("fill", ["replicate", "zero"])
@pytest.mark.parametrize(
    ("n", "h", "w", "pads"), [(1, 5, 9, (0, 0, 0, 0)), (2, 3, 7, (1, 2, 3, 0)), (1, 4, 4, (0, 5, 0, 6))]
)
def test_norm_pad_pair(dev, n, h, w, pads, fill):  # noqa: PLR0913, PLR0917 - parametrised
    k = las2_kernels.stereo_ops.load(dev)
    torch.manual_seed(0)
    left, right = (torch.rand(n, 3, h, w, device=dev) for _ in range(2))
    mean, std = torch.rand(3, device=dev), torch.rand(3, device=dev) + 0.5
    ms = torch.stack((mean, std))
    got = las2_kernels.stereo_ops.norm_pad_pair(k, left, right, ms, pads=pads, mul=255.0, fill=fill)
    x = (torch.cat((left, right)) * 255.0 - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
    want = F.pad(x, pads, mode="replicate") if fill == "replicate" else F.pad(x, pads)
    wide = pad8(got)
    assert wide.data_ptr() == got.data_ptr()  # the first convolution reads it as it is
    assert wide.is_contiguous(memory_format=CL)
    assert not wide[:, 3:].any()
    torch.testing.assert_close(got.float(), want, atol=0.2, rtol=1e-3)
    used = torch.ones_like(wide)
    las2_kernels.stereo_ops.norm_pad_pair(k, left, right, ms, pads=pads, mul=255.0, fill=fill, out=used)
    assert torch.equal(used, wide)


def test_corr_volume_batch_split(dev, monkeypatch):
    """`N * H` above the grid limit: one launch per image, same result."""
    k = las2_kernels.stereo_ops.load(dev)
    fl, fr = (torch.randn(3, 16, 5, 33, device=dev).half().contiguous(memory_format=CL) for _ in range(2))
    want = las2_kernels.corr_volume(k, fl, fr, 12)
    monkeypatch.setattr(las2_kernels.stereo_ops, "_MAX_ROWS", 6)
    torch.testing.assert_close(las2_kernels.corr_volume(k, fl, fr, 12), want)


def test_soft_argmax_needs_disparities(dev):
    k = las2_kernels.stereo_ops.load(dev)
    with pytest.raises(RuntimeError, match="D >= 1"):
        las2_kernels.stereo_ops.soft_argmax(k, torch.zeros(1, 0, 2, 2, device=dev, dtype=torch.float16))


@pytest.mark.parametrize(
    "ref",
    [
        "fastforks.shared.igev_blocks.net.submodule",  # IGEV-Stereo, Selective-IGEV, GREAT-IGEV
        "fastforks.stereo.models.igev_plusplus.net.submodule",
        "fastforks.stereo.models.monster.net.submodule",  # MonSter, MonSter++ (same code)
        "fastforks.stereo.models.mocha_stereo.net.inference",
        "fastforks.stereo.models.foundationstereo.net.core.submodule",
        "fastforks.stereo.models.c_foundationstereo.net.foundation_stereo.utils",
    ],
)
def test_convex_upsample_matches_family_context_upsample(dev, ref):
    """`stereo_ops.convex_upsample` (the kernels paths' final upsampling) equals each family's own
    `context_upsample(disp * 4, softmax(logits))`."""
    import importlib  # noqa: PLC0415

    from fastforks.kernels import stereo_ops  # noqa: PLC0415

    context_upsample = importlib.import_module(ref).context_upsample
    gen = torch.Generator(dev).manual_seed(7)
    disp = torch.randn(2, 1, 6, 11, device=dev, generator=gen) * 20
    logits = torch.randn(2, 9, 24, 44, device=dev, generator=gen).half().contiguous(memory_format=CL)
    want = context_upsample(disp * 4.0, F.softmax(logits.float(), 1)).reshape(2, 1, 24, 44)
    torch.testing.assert_close(stereo_ops.convex_upsample(disp, logits), want, atol=1e-4, rtol=1e-5)


@pytest.mark.parametrize(("c", "h2", "w2"), [(16, 10, 18), (32, 6, 14), (8, 2, 2)])
def test_spx_deconv_upsample(dev, c, h2, w2):
    """The transposed conv (fp32 weights, 4 x 4, stride 2) + softmax + 3x3 mixing against the fp32 definition."""
    stereo_ops = las2_kernels.stereo_ops
    k = stereo_ops.load(dev)
    gen = torch.Generator(dev).manual_seed(5)
    deconv = torch.nn.ConvTranspose2d(c, 9, 4, 2, 1, bias=c != 8).to(dev)  # LAS2-S / M / L's refine_3 has no bias
    x = torch.randn(2, c, h2, w2, device=dev, generator=gen).half().contiguous(memory_format=CL)
    low = torch.randn(2, 1, h2 // 2, w2 // 2, device=dev, generator=gen) * 10
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):  # a full-fp32 reference
        got = stereo_ops.spx_deconv_upsample(k, low, x, stereo_ops.spx_deconv_weights(deconv), 4.0)
        logits = deconv(x.float())
    unf = F.unfold(low, 3, 1, 1).reshape(2, 9, h2 // 2, w2 // 2)
    want = 4.0 * (F.interpolate(unf, (h2 * 2, w2 * 2), mode="nearest") * F.softmax(logits, 1)).sum(1)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-5)


def _identity_attention(attn: Any) -> Any:
    """`attn` in fp64 without its projections, a random table of relative positions."""
    for name in ("qkv", "projq", "projkv", "proj"):
        if hasattr(attn, name):
            setattr(attn, name, torch.nn.Identity())
    torch.nn.init.normal_(attn.relative_position_enc_table, std=0.3)
    return attn.double()


@pytest.mark.parametrize(("ws", "n", "shift", "size"), [(6, 2, 0, (13, 20)), (4, 1, 2, (8, 11)), (1, 2, 0, (5, 7))])
def test_window_attention_fills_its_last_windows(
    dev: torch.device, ws: int, n: int, shift: int, size: tuple[int, int]
) -> None:
    """`fastbb.win_rpe_attn` with `pad` against BridgeDepth's module on the padded, shifted and partitioned map."""
    from fastforks.kernels import fastbb  # noqa: PLC0415
    from fastforks.stereo.models.bridgedepth.net import nmp  # noqa: PLC0415

    torch.manual_seed(ws)
    c, (h, w) = 64, size
    attn = _identity_attention(nmp.WindowAttention(c, 3 * c, (ws, ws), shift, 2).to(dev))
    qkv = torch.randn(2, h, w, n, 3 * c, device=dev).half()
    pad = torch.randn(3 * c, device=dev).half()
    full = -(-h // ws) * ws, -(-w // ws) * ws
    x = pad.expand(2, *full, n, 3 * c).clone()
    x[:, :h, :w] = qkv
    gen = nmp.WindowAttention
    mask = gen.gen_shift_window_attn_mask(full, (ws, ws, n), shift, dev) if shift else None
    x = nmp.window_partition(x.double().roll((-shift, -shift), (1, 2)), ws)
    want = attn(x, gen.gen_window_attn_mask((ws, ws, n), dev)[None].double() if mask is None else mask.double())
    want = nmp.window_reverse(want.view(-1, ws, ws, n, c), ws, *full, n).roll((shift, shift), (1, 2))[:, :h, :w]
    mask = gen.gen_window_attn_mask((ws, ws, n), dev)[None] if mask is None else mask
    table = attn.relative_position_enc_table.half().contiguous()
    at = {"heads": 2, "ws": ws, "n": n, "grid": size, "shift": shift, "scale": attn.scale}
    got = fastbb.win_rpe_attn(qkv, table, mask.contiguous(), **at, pad=pad)
    torch.testing.assert_close(got.double(), want, rtol=0, atol=4e-3)


@pytest.mark.parametrize(("ws", "stride", "m", "n"), [(6, 1, 2, 1), (6, 1, 1, 2), (4, 0.5, 1, 1), (2, 2, 1, 1)])
def test_cross_window_attention(dev: torch.device, ws: int, stride: float, m: int, n: int) -> None:
    """`fastbb.win_rpe_cross` against BridgeDepth's module: finer, equal and coarser keys, filled last windows."""
    from fastforks.kernels import fastbb  # noqa: PLC0415
    from fastforks.stereo.models.bridgedepth.net.blocks import CrossAttention  # noqa: PLC0415

    torch.manual_seed(ws)
    c, wk = 64, int(ws * stride)
    attn = _identity_attention(CrossAttention(c, c, c, (ws, ws), stride, 2).to(dev))
    size = (2 * ws, 3 * ws) if stride != 1 else (2 * ws - 1, 3 * ws - 2)  # upstream fills equal maps only
    q = torch.randn(2, *size, m, c, device=dev).half()
    kv = torch.randn(2, *(int(s * stride) for s in size), n, 2 * c, device=dev).half()
    table = attn.relative_position_enc_table.half().contiguous()
    got = fastbb.win_rpe_cross(q, kv, table, ws=(ws, wk), scale=attn.scale)
    torch.testing.assert_close(got.double(), attn(q.double(), kv.double()), rtol=0, atol=4e-3)


def test_hypotheses_are_the_upstream_features(dev: torch.device) -> None:
    """`stereo_ops.hypotheses` against BridgeDepth's `sample_fmap`, `corr` and join, disparities beyond the map too."""
    from fastforks.kernels import stereo_ops  # noqa: PLC0415
    from fastforks.stereo.models.bridgedepth.net.nmrf import NMRF  # noqa: PLC0415

    torch.manual_seed(3)
    b, h, w, n = 2, 5, 19, 3
    maps = [torch.randn(b, c, h, w, device=dev).half() for c in (64, 64, 256, 256)]
    disp = torch.rand(b * h * w, n, device=dev) * 40 - 10
    disp[0] = 1e30
    net: Any = NMRF.__new__(NMRF)
    torch.nn.Module.__init__(net)
    net.ffn = torch.nn.Identity()
    want, _ = net.construct_hypothesis_embedding(disp, *(m.float() for m in maps))
    got = stereo_ops.hypotheses(stereo_ops.load(dev), (maps[0], maps[1]), (maps[2], maps[3]), disp)
    torch.testing.assert_close(got.float(), want, rtol=0, atol=4e-3)


def test_refine_input_is_the_warp(dev: torch.device) -> None:
    """`stereo_ops.refine_input` against DLNR's `disp_warp`; the disparity keeps the precision of fp32."""
    from fastforks.kernels import stereo_ops  # noqa: PLC0415
    from fastforks.stereo.models.dlnr.net.refinement import disp_warp as dlnr_warp  # noqa: PLC0415

    torch.manual_seed(4)
    left, right = torch.randn(2, 2, 3, 33, 70, device=dev)
    disp = torch.rand(2, 1, 33, 70, device=dev) * 100 - 10
    got = stereo_ops.refine_input(stereo_ops.load(dev), left, right, disp, 7.3).float()
    want = torch.cat((dlnr_warp(right, disp) - left, left, torch.zeros_like(left[:, :2])), 1)
    torch.testing.assert_close(got[:, :8], want, rtol=0, atol=4e-3)
    torch.testing.assert_close(got[:, 8:9] + got[:, 9:10], disp * 7.3, rtol=0, atol=2e-3)
    assert torch.equal(got[:, 10], got[:, 8])
    assert not got[:, 11:].any()
