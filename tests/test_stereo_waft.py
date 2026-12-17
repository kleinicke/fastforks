"""WAFT-Stereo portable stores only the weights that CUDA autocast would round."""

import pytest
import torch

from fastforks import stereo
from fastforks._core.errors import WeightsError
from fastforks.stereo.models.waft_stereo import model as waft


@pytest.mark.gpu
@pytest.mark.model
@pytest.mark.parametrize("ref", ["waft-stereo-s", "waft-stereo-b"])
@torch.inference_mode()
def test_waft_stored_weights_match_autocast(ref: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        runner = stereo.load(ref, mode="portable", device="cuda", dtype="float16")._runner
    except WeightsError as e:
        pytest.skip(f"{ref} weights not available: {e}")
    assert isinstance(runner, waft.Portable)
    with monkeypatch.context() as patch:
        patch.setattr(waft, "half_weights", lambda *_args, **_kwargs: None)
        original = waft.Portable(runner.ctx)
    assert next(m for m in runner.net.modules() if isinstance(m, torch.nn.Linear)).weight.dtype == torch.float16
    assert next(m for m in runner.net.modules() if isinstance(m, torch.nn.LayerNorm)).weight.dtype == torch.float32
    gen = torch.Generator(device="cuda").manual_seed(67)
    left, right = (torch.rand(2, 3, 137, 231, device="cuda", generator=gen) * 255 for _ in range(2))
    expected = original(left, right)["disparity"]
    torch.testing.assert_close(runner(left, right)["disparity"], expected, rtol=0, atol=0)
    torch.testing.assert_close(runner.module()(left, right), expected, rtol=0, atol=0)
