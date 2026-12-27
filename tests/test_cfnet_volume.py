"""Direct CUDA cost-volume checks at strip boundaries and non-integral disparities."""

from types import SimpleNamespace

import pytest
import torch

from fastforks.kernels import cfnet_volume
from fastforks.stereo.models.cas_gwcnet.model import VOL_SCALE, cost_volume
from fastforks.stereo.models.cfnet import model as cfnet_model
from fastforks.stereo.models.cfnet.model import _cuda_coarse, _cuda_stage, _volume, stage_volume
from fastforks.stereo.models.cfnet.net.cfnet import cfnet
from fastforks.stereo.models.gwcnet import model as gwcnet_model
from fastforks.stereo.models.psmnet import model as psmnet_model


def _features() -> dict[str, torch.Tensor]:
    return {
        key: torch.randn(2, channels, 7, 11, device="cuda", dtype=torch.float16).contiguous(
            memory_format=torch.channels_last
        )
        for key, channels in (("gw4", 16), ("concat_feature4", 3), ("gw5", 32), ("concat_feature5", 3))
    }


@pytest.mark.gpu
def test_cfnet_volumes() -> None:
    left, right = _features(), _features()
    for level in (4, 5):
        result = _cuda_coarse(left, right, level, 7, 4)
        expected = _volume(left, right, level, 7, 4).to(result.dtype)
        torch.testing.assert_close(result, expected)
    net = cfnet(64, use_concat_volume=True)
    samples = torch.rand(2, 5, 3, 11, device="cuda") * 19 - 4
    got = _cuda_stage(net, (left, right), samples, level=4, a=2, groups=4)  # channels zero-padded to 8k
    expected = stage_volume(net, (left, right), samples, level=4, a=2, groups=4)
    c = expected.shape[1]
    assert got.shape[1] == -(-c // 8) * 8
    torch.testing.assert_close(got[:, :c], expected)
    assert not got[:, c:].any()


@pytest.mark.gpu
@pytest.mark.parametrize("concat", [1, 0])
def test_gwcnet_fused_volume_matches_disparity_loop(concat: int) -> None:
    net = SimpleNamespace(num_groups=4, maxdisp=64, use_concat_volume=bool(concat))  # 16 disparities > width 11
    left, right = (
        {"gwc_feature": f["gw4"], "concat_feature": f["concat_feature4"]} for f in (_features(), _features())
    )
    got = gwcnet_model.cost_volume(net, left, right, fused=True)
    torch.testing.assert_close(got, gwcnet_model.cost_volume(net, left, right), rtol=2e-3, atol=2e-3)


@pytest.mark.gpu
def test_psmnet_fused_volume_matches_disparity_loop() -> None:
    net = SimpleNamespace(maxdisp=64)  # 16 disparities > width 11
    left, right = _features()["gw4"], _features()["gw4"]
    got = psmnet_model.cost_volume(net, left, right, fused=True)
    assert got.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(got, psmnet_model.cost_volume(net, left, right), rtol=0, atol=0)


@pytest.mark.gpu
def test_cfnet_portable_stage_matches_export_path(monkeypatch: pytest.MonkeyPatch) -> None:
    left, right = _features(), _features()
    net = cfnet(64, use_concat_volume=True)
    samples = torch.linspace(-4, 15, 2 * 5 * 3 * 11, device="cuda").view(2, 5, 3, 11)
    portable = stage_volume(net, (left, right), samples, level=4, a=2, groups=4)
    monkeypatch.setattr(cfnet_model, "in_onnx_export", lambda: True)
    expected = stage_volume(net, (left, right), samples, level=4, a=2, groups=4)
    torch.testing.assert_close(portable, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(("groups", "sample_size"), [(20, (1, 9, 1, 1)), (0, (2, 9, 17, 43))])
def test_cascade_cost_volume(groups: int, sample_size: tuple[int, int, int, int]) -> None:
    generator = torch.Generator(device="cuda").manual_seed(33)

    def features(channels: int) -> torch.Tensor:
        return torch.randn(2, channels, 17, 43, device="cuda", dtype=torch.float16, generator=generator)

    left, right = features(6), features(6)
    left_ref: torch.Tensor | dict[str, torch.Tensor] = left
    right_ref: torch.Tensor | dict[str, torch.Tensor] = right
    lg = rg = None
    if groups:
        lg, rg = features(groups * 8), features(groups * 8)
        left_ref = {"gwc_feature": lg, "concat_feature": left}
        right_ref = {"gwc_feature": rg, "concat_feature": right}
    samples = torch.rand(sample_size, device="cuda", generator=generator).mul_(60).sub_(7)
    expected = cost_volume(left_ref, right_ref, samples, groups)
    actual = cfnet_volume.cascade((lg, rg, left, right), samples, groups, VOL_SCALE)
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-3)


@pytest.mark.gpu
@torch.inference_mode()
def test_cfnet_cuda_halo_preserves_refinement_at_strip_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    height, width = 384, 32

    def features() -> dict[str, torch.Tensor]:
        return {
            name: torch.rand(1, channels, height, width, device="cuda", dtype=torch.float16, generator=generator)
            for name, channels in (("gw2", 40), ("concat_feature2", 6))
        }

    net = cfnet(64, use_concat_volume=True).eval().cuda().half()
    data = features(), features()
    lower = torch.linspace(0, 8, height, device="cuda").view(1, 1, height, 1).expand(1, 1, height, width)
    upper = lower + 6
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    actual, _ = cfnet_model._stage(net, "s2", data, lower, upper, with_std=False, volume=stage_volume)
    monkeypatch.setattr(cfnet_model, "_CUDA_HALO", cfnet_model.HALO)
    expected, _ = cfnet_model._stage(net, "s2", data, lower, upper, with_std=False, volume=stage_volume)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
