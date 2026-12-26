"""AllTracker CUDA weight lifetime and autocast precision."""

import gc
import weakref

import pytest
import torch

from fastforks import tracking
from fastforks._core.errors import WeightsError
from fastforks.tracking.models.alltracker import model as at
from fastforks.tracking.models.alltracker.net.alltracker import CorrPyramid


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("ref", ["alltracker", "alltracker-tiny"])
@torch.inference_mode()
def test_alltracker_releases_repacked_layers(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    build = at.build
    replaced = []

    def remember(ctx):
        net = build(ctx)
        replaced.extend(weakref.ref(m.block) for m in net.modules() if isinstance(m, (at.CNBlock1d, at.CNBlock2d)))
        replaced.extend(
            weakref.ref(head) for head in (net.update_block, net.upsample_weight, net.flow_head, net.visconf_head)
        )
        return net

    monkeypatch.setattr(at, "build", remember)
    try:
        model = tracking.load(ref, mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")
    gc.collect()
    assert replaced
    assert all(layer() is None for layer in replaced)
    runner = model._runner
    assert isinstance(runner, at.Kernels)
    assert runner.net.time_emb.dtype == torch.float32
    assert next(m for m in runner.net.modules() if isinstance(m, torch.nn.Conv2d)).weight.dtype == torch.float16


@pytest.mark.gpu
@torch.inference_mode()
def test_windows_match_grid_sample() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    pyramid = object.__new__(CorrPyramid)
    pyramid.levels = [torch.randn(3 * 6 * 8, 1, 24 >> i, 32 >> i, device="cuda").half() for i in range(5)]
    r = torch.arange(-4.0, 5.0, device="cuda")
    pyramid.delta = torch.stack(torch.meshgrid(r, r, indexing="ij"), -1)
    coords = torch.rand(3, 2, 6, 8, device="cuda") * 60 - 14  # also outside
    got = at._sample_windows(pyramid, coords, 3).float()
    pyramid.levels = [m.float() for m in pyramid.levels]
    want = torch.nn.functional.pad(pyramid(coords), (0, 0, 0, 0, 0, 3))
    torch.testing.assert_close(got, want, rtol=0, atol=2e-3)  # half a step of fp16 below 4


@pytest.mark.gpu
@pytest.mark.parametrize("frames", [1, 16])
@torch.inference_mode()
def test_time_block_keeps_the_maps_layout(frames: int) -> None:
    """The attention over the frames reads and writes the tokens in the map's order."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    block = at.CNBlock1d(128).cuda()
    torch.nn.init.normal_(block.layer_scale)
    x = torch.randn(frames, 128, 6, 10, device="cuda")
    got = at._cnblock1d(block)(x.half().contiguous(memory_format=torch.channels_last))
    torch.testing.assert_close(got.float(), block(x, frames), rtol=0, atol=2e-2)
