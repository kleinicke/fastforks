"""The shared VGGT-style rotary helper (`shared.qk_affine.rope_swap`) remains traceable."""

import pytest
import torch

from fastforks.shared.qk_affine import rope_swap


@pytest.mark.slow
def test_swap_compiles_without_cached_function_warning() -> None:
    x = torch.randn(2, 3, 64)
    compiled = torch.compile(rope_swap, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(x), rope_swap(x), rtol=0, atol=0)


def test_vggt_stream_requires_cuda_before_checkpoint_load() -> None:
    from types import SimpleNamespace  # noqa: PLC0415

    from fastforks._core.errors import OptionsError  # noqa: PLC0415
    from fastforks.multiview.models.vggt.model import Params, Portable  # noqa: PLC0415

    ctx = SimpleNamespace(params=Params(long_side=518, stream=True), device=torch.device("cpu"))
    with pytest.raises(OptionsError, match="requires CUDA"):
        Portable(ctx)  # ty: ignore[invalid-argument-type] - the check runs before loading weights


def test_vggt_pads_portrait_photos_to_a_square() -> None:
    """The network sees white columns on both sides; the maps and cameras are those of the photo."""
    from types import SimpleNamespace  # noqa: PLC0415

    from fastforks.multiview.models.lingbot_map.model import Portable as LingBotMap  # noqa: PLC0415
    from fastforks.multiview.models.vggt.model import Portable, outputs  # noqa: PLC0415
    from fastforks.multiview.models.vggt.params import side_padding  # noqa: PLC0415

    runner = object.__new__(Portable)
    runner.ctx = SimpleNamespace(params=SimpleNamespace(long_side=56))  # ty: ignore[invalid-assignment]
    photo = torch.rand(2, 3, 56, 28)
    x, hn, wn = runner.resize(photo)
    assert not LingBotMap.pad_portrait
    assert (x.shape, hn, wn, side_padding(28, 56)) == ((2, 3, 56, 56), 56, 28, 0)
    assert (x[..., :14] == 1).all()
    assert (x[..., -14:] == 1).all()
    pose = torch.tensor([[[0, 0, 0, 0, 0, 0, 1, torch.pi / 2, torch.pi / 2]]]).expand(1, 2, 9)
    maps = outputs({"pose_enc": pose, "depth": x[None, :, 0, :, :, None], "depth_conf": x[None, :, 1]}, hn, wn, 56, 28)
    torch.testing.assert_close(maps["depth"], photo[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(maps["confidence"], photo[:, 1], rtol=0, atol=0)
    want = torch.tensor([[28, 0, 13.5], [0, 28, 27.5], [0, 0, 1]])  # 90 degrees over all 56 columns
    torch.testing.assert_close(maps["intrinsics"], want.expand(2, 3, 3), atol=1e-4, rtol=0)
