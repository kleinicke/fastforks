"""EdgeTAM: the RepViT trunk feeds the SAM 2 neck with the channels upstream's config uses; image mode only."""

from __future__ import annotations

import torch

from fastforks.promptable_segmentation.models.edgetam import mlx as et_mlx
from fastforks.promptable_segmentation.models.edgetam import model as et

ARCH = "repvit_m1.dist_in1k"


def test_trunk_channels_and_strides() -> None:
    trunk = et._Trunk(ARCH)
    assert trunk.channel_list == [384, 192, 96, 48]  # deepest stage first, as the FPN neck expects
    with torch.no_grad():
        feats = trunk.body.eval()(torch.zeros(1, 3, 64, 64))
    assert [tuple(f.shape[1:]) for f in feats] == [(48, 16, 16), (96, 8, 8), (192, 4, 4), (384, 2, 2)]


def test_skipped_keys_are_video_only() -> None:
    assert all(not k.startswith(("image_encoder.", "sam_")) for k in et.VIDEO)
    assert et.LEVELS == (0, 1, 2, 3)


def test_runners_are_image_only() -> None:
    assert set(et.RUNNERS) == {"portable", "kernels"}
    assert set(et_mlx.RUNNERS) == {"portable_mlx"}  # the hand-written MLX runner, which loads without PyTorch
    assert not any(r.video for r in (*et.RUNNERS.values(), *et_mlx.RUNNERS.values()))
