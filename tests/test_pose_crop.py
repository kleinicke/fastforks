"""Weight-free checks of the pose pre- and post-processing: crop indexing, box validation, flip tables and the flip
test, skeletons, person buckets."""

from __future__ import annotations

import platform
import sys
from importlib import resources
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from fastforks._core import registry
from fastforks._core.errors import InputError
from fastforks.pose import _api
from fastforks.pose._runner import BUCKETS, direct_capture, in_buckets
from fastforks.pose.models.rtmpose import model as rtmpose
from fastforks.pose.models.rtmpose.net import RTMPose


def test_simcc_scores_are_on_one_scale():
    """The two RTMW models trained with loss temperature 1 peak at about 10: their scores are divided by 10."""
    cards = {v.id: v for c, v in registry.cards("pose").values() if c.family == "rtmpose"}
    scaled = {k for k, v in cards.items() if v.params.get("score_scale", 1.0) != 1.0}
    assert scaled == {"rtmw-l-384", "rtmw-x-384"}
    sx, sy = torch.tensor([[[0.0, 9.0, 1.0]]]), torch.tensor([[[2.0, 0.0, 10.0]]])
    for scale, want in ((1.0, 9.0), (cards["rtmw-l-384"].params["score_scale"], 0.9)):
        coords, score = rtmpose.decode(sx, sy, scale)
        assert coords.tolist() == [[[0.5, 1.0]]]
        assert score.item() == pytest.approx(want)


def test_crop_reads_the_right_pixels_above_2_pow_24_pixels():
    # 4100 x 4100 > 2^24 pixels: a float32 flat index would land on neighbouring pixels in the last rows
    h = w = 4100
    g = torch.Generator().manual_seed(0)
    image = torch.randint(0, 256, (1, 3, h, w), generator=g, dtype=torch.uint8).float() / 255
    boxes = torch.tensor([[w - 200.0, h - 264.0, w - 8.0, h - 8.0]])  # integer box, scale 1: taps are whole pixels
    centre, size = rtmpose.crop_boxes(boxes, 256, 192)
    got = rtmpose.crop(image, centre, size, 256, 192)
    x0 = int(centre[0, 0] - size[0, 0] / 2)
    y0 = int(centre[0, 1] - size[0, 1] / 2)
    step = float(size[0, 0]) / 192
    assert step == 1.25  # the 1.25 padding of a 192 x 256 box
    ys = torch.arange(0, 256, 4)  # every 4th crop pixel sits on a whole source pixel (4 * 1.25 = 5)
    xs = torch.arange(0, 192, 4)
    sy, sx = y0 + ys * 5 // 4, x0 + xs * 5 // 4
    inside = ((sy >= 0) & (sy < h))[:, None] & ((sx >= 0) & (sx < w))[None, :]
    want = (image[0, :, sy.clamp(0, h - 1)][:, :, sx.clamp(0, w - 1)] * 255).round() * inside
    assert torch.equal(got[0][:, ys][:, :, xs], want)


@pytest.mark.parametrize(
    "box", [[-3e38, -3e38, 3e38, 3e38], [-3e38, 0, 0, 10], [3e38, 0, 3e38, 10], [0, 0, float("nan"), 1]]
)
def test_boxes_whose_crop_overflows_float32_are_rejected(box):
    with pytest.raises(InputError, match="non-finite"):
        _api._boxes_tensor([box], torch.device("cpu"))


@pytest.mark.parametrize("labels", sorted(rtmpose.FLIP))
def test_flip_table_swaps_left_and_right(labels):
    names = (resources.files("fastforks._core") / "labels" / f"{labels}.txt").read_text(encoding="utf-8").split()
    flip = rtmpose.FLIP[labels]
    assert len(names) == len(flip)
    assert [flip[i] for i in flip] == list(range(len(names)))  # an involution
    for i, name in enumerate(names):
        if name.startswith("left_"):
            assert names[flip[i]] == "right_" + name[5:], name
        elif name.startswith("right_"):
            assert names[flip[i]] == "left_" + name[6:], name


LABELS = {17: "coco-keypoints-17", 133: "coco-wholebody-133"}


def _logits(net: RTMPose, params: rtmpose.Params, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`Portable.logits` on a network with random weights (no checkpoint, no runner context)."""
    runner = SimpleNamespace(
        net=net,
        mean=torch.tensor(rtmpose.MEAN).view(1, 3, 1, 1),
        std=torch.tensor(rtmpose.STD).view(1, 3, 1, 1),
        flip=torch.tensor(rtmpose.FLIP[LABELS[params.keypoints]]),
        ctx=SimpleNamespace(params=params, torch_dtype=torch.float32),
    )
    with torch.inference_mode():
        return rtmpose.Portable.logits(runner, crops)  # `runner`: a stand-in


@pytest.mark.parametrize(("keypoints", "neck"), [(17, False), (133, False), (133, True)])  # RTMPose, DWPose, RTMW
def test_flip_test_of_the_mirrored_crop_gives_the_mirrored_logits(keypoints, neck):
    torch.manual_seed(0)
    arch = {"deepen": 0.167, "widen": 0.375, "keypoints": keypoints, "height": 256, "width": 192, "neck": neck}
    arch["score_scale"] = 1.0
    on, off = (rtmpose.Params(**arch, flip_test=flag) for flag in (True, False))
    net = RTMPose(on).eval()
    crops = (torch.rand(2, 3, 256, 192) * 255).round()
    flip = torch.tensor(rtmpose.FLIP[LABELS[keypoints]])

    def mirrored(sx: torch.Tensor, sy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return sx.index_select(1, flip).flip(-1), sy.index_select(1, flip)  # left <-> right, the x bins reversed

    sx, sy = _logits(net, on, crops)
    assert sx.shape == (2, keypoints, 2 * 192)
    assert sy.shape == (2, keypoints, 2 * 256)
    for got, want in zip(_logits(net, on, crops.flip(-1)), mirrored(sx, sy), strict=True):
        torch.testing.assert_close(got, want, rtol=0, atol=1e-4 * float(want.abs().max()))
    # ... which a random network alone does not do: without the flip test the mirrored crop gives other logits
    plain = _logits(net, off, crops)
    gap = [float((g - w).abs().max()) for g, w in zip(_logits(net, off, crops.flip(-1)), mirrored(*plain), strict=True)]
    assert min(gap) > 1e-2 * float(plain[0].abs().max()), gap


@pytest.mark.parametrize(("count", "labels"), [(17, "coco-keypoints-17"), (133, "coco-wholebody-133")])
def test_skeleton_joins_named_neighbours(count, labels):
    names = (resources.files("fastforks._core") / "labels" / f"{labels}.txt").read_text(encoding="utf-8").split()
    limbs = _api.SKELETONS[labels]
    assert len(set(limbs)) == len(limbs) == {17: 19, 133: 65}[count]  # mmpose `skeleton_info` of the dataset
    assert all(0 <= a < count and 0 <= b < count and a != b for a, b in limbs)
    assert _api.SKELETONS["coco-wholebody-133"][:19] == _api.SKELETONS["coco-keypoints-17"]
    joined = {i for limb in limbs for i in limb}
    assert not any(names[i].startswith("face-") for i in joined)
    assert joined == {i for i, n in enumerate(names) if not n.startswith("face-")}  # every body / foot / hand point
    for a, b in limbs:
        if "hand_root" in names[a] or "finger" in names[a] or "thumb" in names[a]:
            assert names[a].split("_")[0] == names[b].split("_")[0], (names[a], names[b])  # one hand per limb


def test_every_pose_label_set_has_limbs_and_a_flip_table():
    used = {v.output_info["label_set"] for _, v in registry.cards("pose").values()}
    assert used <= set(_api.SKELETONS)
    flipped = {"rtmpose", "hrnet", "sapiens2_pose"}  # the families that read the shared flip tables
    assert {v.output_info["label_set"] for c, v in registry.cards("pose").values() if c.family in flipped} == set(
        rtmpose.FLIP
    )
    for labels, limbs in _api.SKELETONS.items():
        count = len(
            (resources.files("fastforks._core") / "labels" / f"{labels}.txt").read_text(encoding="utf-8").split()
        )
        assert len(set(limbs)) == len(limbs), labels
        assert all(0 <= a < count and 0 <= b < count and a != b for a, b in limbs), labels


@pytest.mark.parametrize("people", [1, 3, 32, 33, 70])
def test_in_buckets_runs_bucket_sized_batches_in_order(people):
    seen = []

    def forward(x):
        seen.append(x.shape[0])
        return x * 2

    crops = torch.arange(1, people + 1, dtype=torch.float32)[:, None].expand(people, 3).contiguous()
    assert torch.equal(in_buckets(forward, crops), crops * 2)
    assert set(seen) <= set(BUCKETS)
    assert sum(seen) - people < BUCKETS[-1]


@pytest.mark.gpu
@pytest.mark.parametrize("people", [1, 3, 5, 17, 31, 32, 33, 70])
def test_cuda_person_batches_preserve_crops(people: int) -> None:
    seen: list[int] = []

    def forward(x: torch.Tensor) -> torch.Tensor:
        assert x.is_contiguous(memory_format=torch.channels_last)
        seen.append(x.shape[0])
        return x * 2

    crops = torch.randn(people, 3, 5, 7, device="cuda").contiguous(memory_format=torch.channels_last)
    assert torch.equal(in_buckets(forward, crops), crops * 2)
    if sys.platform == "linux" and platform.machine() == "x86_64":
        assert seen == [len(chunk) for chunk in crops.split(BUCKETS[-1])]
    else:
        assert set(seen) <= set(BUCKETS)


@pytest.mark.parametrize("layout", [torch.channels_last, torch.contiguous_format])
def test_in_buckets_keeps_the_crops_layout(layout):
    # a channels-last network fed NCHW padding ran 6 ms slower (NLF kernels, 5 crops padded to 8)
    crops = torch.rand(5, 3, 4, 6).contiguous(memory_format=layout)
    seen = []
    got = in_buckets(lambda x: seen.append(x.is_contiguous(memory_format=layout)) or x + 1, crops)
    assert seen == [True]
    assert torch.equal(got, crops + 1)


@pytest.mark.gpu
@pytest.mark.parametrize(("height", "width"), [(13, 17), (256, 192)])
def test_cuda_topdown_crop_matches_portable(height: int, width: int) -> None:
    from fastforks.kernels import pose_warp  # noqa: PLC0415

    torch.manual_seed(3)
    image = torch.rand(1, 3, 69, 271, device="cuda")[:, :, :, ::2]
    boxes = torch.tensor([[-12.75, 0.5, 92.75, 79], [23.25, 7, 58, 41], [-100, 84, -25, 151]], device="cuda")
    centre, size = rtmpose.crop_boxes(boxes, height, width)
    got = pose_warp.crop(image, centre, size, height, width)
    assert torch.equal(got, rtmpose.crop(image, centre, size, height, width))


def test_direct_capture_requires_prepared_plans_and_default_weights(monkeypatch):
    ctx = Mock(user_weights=None, user_state=None)
    ctx.params.flip_test = False
    ctx.variant.ref = "rtmpose-t@1"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert direct_capture(ctx)
    ctx.params.flip_test = True
    assert not direct_capture(ctx)
    ctx.params.flip_test = False
    for attr in ("user_state", "user_weights"):
        setattr(ctx, attr, {})
        assert not direct_capture(ctx)
        setattr(ctx, attr, None)
    ctx.params = SimpleNamespace()  # ViTPose has no flip_test option.
    assert direct_capture(ctx)
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert not direct_capture(ctx)
    ctx.variant.ref = "hrnet-w48-384@1"
    assert direct_capture(ctx)
    monkeypatch.setattr(sys, "platform", "win32")
    assert not direct_capture(ctx)


def test_fraction_warning_uses_host_coordinates_before_upload():
    box = [[-1.0, 0.2, 0.6, 1.0]]
    with pytest.warns(UserWarning, match="not fractions"):
        t = _api._boxes_tensor(box, torch.device("meta"), check_fractions=True)
    assert t.is_meta  # a scalar read from the destination would fail
    assert _api._boxes_tensor([], torch.device("meta"), check_fractions=True).shape == (0, 4)
