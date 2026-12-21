"""`aliked_sddh`: SDDH's patches and samples of ALIKED's normalized map vs a float64 reference and the lazy path."""

import copy

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import aliked_sddh
from fastforks.shared.aliked import ALIKED, lazy
from fastforks.shared.aliked.net.aliked import InputPadder
from fastforks.shared.deform_conv import modulated_deform_conv


def _require() -> None:
    try:
        aliked_sddh.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("aliked_sddh binary not built")


def _levels(b: int, hp: int, wp: int, dtype: torch.dtype, seed: int) -> list[torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [
        torch.randn(b, 32, hp // s, wp // s, device="cuda", generator=g)
        .to(dtype)
        .contiguous(memory_format=torch.channels_last)
        for s in (1, 2, 8, 32)
    ]


def _map64(levels: list[torch.Tensor], ib: int, offset: tuple[int, int], size: tuple[int, int]) -> torch.Tensor:
    """Upstream's normalized descriptor map of image `ib` in float64, cropped: `[128, h, w]`."""
    hp, wp = levels[0].shape[-2:]
    up = [levels[0][ib].double()]
    up += [F.interpolate(x[ib : ib + 1].double(), (hp, wp), mode="bilinear", align_corners=True)[0] for x in levels[1:]]
    (top, left), (h, w) = offset, size
    return F.normalize(torch.cat(up), p=2, dim=0)[:, top : top + h, left : left + w]


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(("b", "h", "w"), [(1, 64, 64), (2, 75, 101), (1, 97, 33)])
def test_patches_and_samples_vs_float64(dtype: torch.dtype, b: int, h: int, w: int) -> None:
    _require()
    left, right, top, bottom = InputPadder(h, w, 32)._pad
    hp, wp = h + top + bottom, w + left + right
    levels = aliked_sddh.prepare(_levels(b, hp, wp, dtype, h * w))
    g = torch.Generator(device="cuda").manual_seed(b + h)
    wh = torch.tensor([[w - 1, h - 1]], device="cuda", dtype=torch.float32)
    max_offset, m = max(h, w) / 4.0, 16
    for ib in range(b):
        kpts = torch.rand(50, 2, device="cuda", generator=g) * 2 - 1
        kpts[:4] = torch.tensor([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [0.999, -0.999]])  # clamped patch corners
        kpts_wh = (kpts / 2 + 0.5) * wh
        n = len(kpts)
        # raw offsets beyond +-max_offset (clamped) and samples outside the image (zero padding)
        off = torch.randn(n, 2 * m, 1, 1, device="cuda", generator=g) * max_offset * 0.8
        ref = _map64(levels, ib, (top, left), (h, w))
        corner = (kpts_wh.long() - 3 / 2 + 1).long()
        cx, cy = corner[:, 0].clamp(0, w - 4), corner[:, 1].clamp(0, h - 4)
        steps = torch.arange(3, device="cuda")
        want = ref[:, cy[:, None, None] + steps[None, :, None], cx[:, None, None] + steps[None, None, :]]
        got = aliked_sddh.patches(levels, ib, (top, left), (h, w), kpts_wh)
        assert got.shape == (n, 128, 3, 3)
        assert (got.double() - want.permute(1, 0, 2, 3)).abs().max().item() < 1e-5
        o = off.clamp(-max_offset, max_offset)[:, :, 0, 0].view(n, 2, m).permute(0, 2, 1)
        pos = 2.0 * (kpts_wh.unsqueeze(1) + o) / wh[None] - 1  # float32, as describe
        assert (pos.abs() > 1).any()
        want = F.grid_sample(ref[None], pos.double()[None], mode="bilinear", align_corners=True)[0]
        got = aliked_sddh.samples(levels, ib, (top, left), (h, w), kpts_wh, off, max_offset)
        assert got.shape == (n, 128, m)
        assert (got.double() - want.permute(1, 0, 2)).abs().max().item() < 3e-5


def _net(seed: int, *, fp16: bool) -> ALIKED:
    torch.manual_seed(seed)
    net = ALIKED(modulated_deform_conv, model_name="aliked-n16")
    net.fp16 = fp16
    net.dkd.top_k = 64  # a fixed keypoint count per image from the random network
    return net.eval().cuda()


@pytest.mark.gpu
@pytest.mark.parametrize("fp16", [True, False])
@pytest.mark.parametrize(("b", "h", "w"), [(1, 75, 101), (2, 128, 96)])
def test_fused_describe_vs_lazy(fp16: bool, b: int, h: int, w: int) -> None:  # noqa: FBT001 - parametrized
    """`lazy.fuse_describe`'s forward against `lazy.install`'s: the same keypoints, descriptors up to rounding."""
    _require()
    net = _net(h + w, fp16=fp16)
    lazy.install(net)
    fused = copy.deepcopy(net)
    lazy.fuse_describe(fused)
    image = torch.rand(b, 3, h, w, device="cuda", generator=torch.Generator(device="cuda").manual_seed(5))
    with torch.no_grad():
        want = net({"image": image})
        got = fused({"image": image})
    assert torch.equal(got["keypoints"], want["keypoints"])
    assert got["descriptors"].shape == want["descriptors"].shape == (b, 64, 128)
    assert (got["descriptors"] - want["descriptors"]).abs().max().item() < 1e-4


@pytest.mark.gpu
def test_fused_describe_empty_image() -> None:
    """An image without keypoints gets `[0, 128]` descriptors, as `describe`."""
    _require()
    net = _net(3, fp16=True)
    lazy.install(net)
    kpts = [torch.rand(5, 2, device="cuda") * 2 - 1, torch.empty(0, 2, device="cuda")]
    with torch.no_grad():
        levels = net.detection_maps(torch.rand(2, 3, 64, 96, device="cuda"))[:4]
        got = lazy._fused_describe(net.desc_head, list(levels), (0, 0), (64, 96), kpts)
        want = lazy.describe(net.desc_head, list(levels), (0, 0), (64, 96), kpts)
    assert [x.shape for x in got] == [x.shape for x in want] == [(5, 128), (0, 128)]
    assert (got[0] - want[0]).abs().max().item() < 1e-4


def test_prepare_checks_levels() -> None:
    levels = [torch.zeros(1, 32, 64 // s, 96 // s) for s in (1, 2, 8, 32)]
    out = aliked_sddh.prepare(levels)
    assert all(x.is_contiguous(memory_format=torch.channels_last) and x.dtype == torch.float32 for x in out)
    with pytest.raises(ValueError, match="levels"):
        aliked_sddh.prepare(levels[:3])
    with pytest.raises(ValueError, match="levels"):
        aliked_sddh.prepare([levels[0], levels[0], *levels[2:]])


def test_fuse_describe_rejects_other_patch_sizes() -> None:
    net = ALIKED(modulated_deform_conv, model_name="aliked-n16")
    net.desc_head.kernel_size = 5
    with pytest.raises(NotImplementedError):
        lazy.fuse_describe(net)
