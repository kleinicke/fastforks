"""SAM 3D Body on several people: the hand network is skipped for people whose hands are too small to be used, and the
others' results do not depend on it."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from fastforks import pose
from fastforks._core.errors import WeightsError
from fastforks.pose.models.sam3dbody import net, pipeline
from fastforks.pose.models.sam3dbody.params import HAND_CONT, HAND_PIXELS, LEFT_WRIST, RIGHT_WRIST

REF = "sam-3d-body-dinov3-h@1"


def everyone(large: torch.Tensor) -> torch.Tensor:
    """`Estimator._rows` without the size test: both hands of every person are read."""
    return torch.arange(large.shape[0], device=large.device)


def _noise(where: pipeline.Region, *shape: int, scale: float = 0.05) -> torch.Tensor:
    """Small numbers that depend only on the row's own crop."""
    rows = [torch.Generator().manual_seed(int(s * 1000)) for s in where.side]
    return torch.stack([torch.randn(shape, generator=g) for g in rows]) * scale


class FakeEstimator(pipeline.Estimator):
    """The real control flow around stand-ins for the network and the body model; `crops` lists the hand crops read."""

    def __init__(self) -> None:
        g = torch.Generator().manual_seed(0)
        self.head = SimpleNamespace(
            scale_mean=torch.rand(28, generator=g),
            scale_comps=torch.rand(28, 28, generator=g) + torch.eye(28),
            joint_rotation=torch.eye(3).expand(127, 3, 3),
        )
        self.rigs = {False: SimpleNamespace(pose=self._pose)}
        self.crops: list[int] = []

    @staticmethod
    def _pose(p: dict[str, torch.Tensor], *, mesh: bool = False) -> dict[str, torch.Tensor]:
        n = p["shape"].shape[0]
        total = p["hand"].sum(1) + p["scale"].sum(1) + p["shape"].sum(1) + p["body_pose"].sum(1)
        out = {
            "keypoints_3d": total[:, None, None].expand(n, 70, 3) + 5,
            "joint_rotations": torch.eye(3).expand(n, 127, 3, 3),
            "model_params": total[:, None],
        }
        return out | ({"vertices": out["keypoints_3d"], "joint_coords": out["keypoints_3d"]} if mesh else {})

    def features(self, images, where, counts, *, mirrored=False) -> torch.Tensor:  # noqa: ARG002
        assert (len(counts), sum(counts)) == (len(images), len(where.side))
        return where.side

    def decode(  # noqa: PLR0913 - the real one's inputs
        self, embeddings, where, intrinsics, keypoints=None, _previous=None, *, hand=False, usable=None
    ) -> dict[str, Any]:
        n = where.side.shape[0]
        assert embeddings.shape == (n,)
        if hand:
            self.crops.append(n)
            assert intrinsics.shape == (n, 3, 3)
        body_pose = _noise(where, 133)
        if usable is not None:
            keypoints = keypoints * usable[..., None]
        out = {
            "body_pose": body_pose if keypoints is None else body_pose + keypoints.sum((1, 2))[:, None],
            "shape": _noise(where, 45),
            "scale": _noise(where, 28),
            "hand": _noise(where, 2 * HAND_CONT),
            "face": _noise(where, 72),
            "pose_raw": _noise(where, 266),
            "camera": _noise(where, 3),
            "translation": _noise(where, 3),
            "global_rot": _noise(where, 3),
            "focal": where.side,
            "joint_rotations": torch.eye(3).expand(n, 127, 3, 3),
            "keypoints_crop": _noise(where, 70, 2),
            "keypoints_2d": where.centre[:, None].repeat(1, 70, 1),
            # both hands a tenth of the crop wide, left and right of its centre
            "hand_box": torch.tensor([[0.4, 0.5, 0.1, 0.1], [0.6, 0.5, 0.1, 0.1]]).expand(n, 2, 4),
        }
        if not hand:
            offset = where.side * 0.1
            out["keypoints_2d"][:, LEFT_WRIST, 0] -= offset
            out["keypoints_2d"][:, RIGHT_WRIST, 0] += offset
        return out


SMALL, LARGE = [100.0, 100.0, 200.0, 400.0], [300.0, 50.0, 700.0, 850.0]


@pytest.mark.parametrize(
    ("boxes", "crops"),
    [([SMALL], []), ([LARGE], [2]), ([SMALL, SMALL], []), ([SMALL, LARGE, SMALL], [2]), ([LARGE, SMALL, LARGE], [4])],
)
def test_only_people_with_large_hands_go_through_the_hand_network(boxes, crops, monkeypatch):
    image = torch.zeros(1, 3, 900, 1200)
    est = FakeEstimator()
    got = est(image, torch.tensor(boxes))
    assert est.crops == crops
    sides = got["hand_boxes"][..., 2] - got["hand_boxes"][..., 0]
    large = torch.tensor([b == LARGE for b in boxes])
    assert torch.equal((sides > HAND_PIXELS).all(1), large)
    assert torch.equal(got["hands_used"][:, 1], large)  # the stand-in's left hands fail the wrist test
    monkeypatch.setattr(pipeline.Estimator, "_rows", staticmethod(everyone))
    want = est(image, torch.tensor(boxes))
    assert est.crops[-1] == 2 * len(boxes)
    for k, v in want.items():
        assert torch.equal(got[k], v), k


@pytest.mark.parametrize("cameras", [False, True])
def test_people_of_several_images_get_what_their_image_alone_gives(cameras):
    images = torch.zeros(4, 3, 900, 1200)
    boxes = [torch.tensor(b) for b in ([LARGE], [SMALL, LARGE], [SMALL], [LARGE, SMALL, LARGE])]
    k = torch.eye(3).repeat(4, 1, 1) * torch.tensor([900.0, 1000.0, 1.0])[:, None]
    k[:, 0, 2] = torch.arange(4) + 590.0
    est = FakeEstimator()
    got = est(images, torch.cat(boxes), k if cameras else None, [1, 2, 1, 3])
    assert est.crops == [8]  # the four people with large hands, in one call
    start = 0
    for i, b in enumerate(boxes):
        want = est(images[i : i + 1], b, k[i] if cameras else None)
        for name, v in want.items():
            assert torch.equal(got[name][start : start + len(b)], v), (i, name)
        start += len(b)


def test_an_unusable_prompt_is_as_if_it_were_not_passed():
    torch.manual_seed(0)
    layer = net.DecoderLayer(first=False).eval()
    x, where = torch.rand(1, 6, net.DIM), torch.rand(1, 6, net.DIM)
    image = torch.rand(1, 9, net.CONTEXT)
    keep = torch.tensor([True, True, False, True, False, True])
    got = layer(x, image, where, image, keep[None, None, None])
    torch.testing.assert_close(got[:, keep], layer(x[:, keep], image, where[:, keep], image))


@pytest.mark.slow
@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.parametrize("scales", [(0.5, 0.4), (0.5, 1.6, 0.4)], ids=["small", "mixed"])
def test_people_keep_their_mesh_without_the_unused_hand_crops(scales, monkeypatch):
    root = Path(os.environ.get("FASTFORKS_GOLDEN_PATH", "."))
    if not torch.cuda.is_available() or not (root / f"{REF}.npz").is_file():
        pytest.skip("needs CUDA and the golden's photo")
    with np.load(root / f"{REF}.npz") as z:
        photo, box = torch.from_numpy(z["input"]).permute(2, 0, 1)[None], z["boxes"][0]
    sizes = [int(photo.shape[-1] * s) for s in scales]
    canvas, boxes, x = torch.zeros(1, 3, max(sizes), sum(sizes)), [], 0
    for s, n in zip(scales, sizes, strict=True):
        person = F.interpolate(photo, (n, n), mode="bilinear", antialias=True, align_corners=False)
        canvas[:, :, :n, x : x + n] = person
        boxes.append(box * np.float32(s) + np.array([x, 0, x, 0], np.float32))
        x += n
    image = canvas[0].permute(1, 2, 0).round().clamp(0, 255).byte().numpy()
    try:
        model = pose.load(REF, mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"{REF} weights not available: {e}")
    got = model(image, boxes=np.stack(boxes))
    monkeypatch.setattr(pipeline.Estimator, "_rows", staticmethod(everyone))
    want = model(image, boxes=np.stack(boxes))
    assert torch.equal(got.hands_used, want.hands_used)
    assert got.hands_used.any(1).tolist() == [s > 1 for s in scales]
    # another batch size moves float16 sums; the golden's bounds
    err = (got.keypoints - want.keypoints).norm(dim=-1)
    assert err.mean() < 0.23
    assert err.quantile(0.99) < 1.0
    assert (got.vertices - want.vertices).abs().mean() < 0.001
