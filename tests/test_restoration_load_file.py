"""`restoration.load(path)`: architecture detection from the state-dict keys, key mapping, clear unsupported errors."""

from __future__ import annotations

import functools
import re
import warnings
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from safetensors.torch import save_file

from fastforks import ModelNotFoundError, OptionsError, restoration
from fastforks._core.api import is_path
from fastforks._core.bench import synthetic_image
from fastforks._core.checkpoint import WeightsError
from fastforks.restoration._api import _checkpoint_family
from fastforks.restoration.models.dat.net import DAT
from fastforks.restoration.models.hat.net import HAT
from fastforks.restoration.models.realesrgan.net import RRDBNet
from fastforks.restoration.models.realesrgan.net.rrdbnet_arch import RRDB
from fastforks.restoration.models.span.net import SPAN
from fastforks.restoration.models.swinir.net import SwinIR

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class _Skip(torch.nn.Module):
    def __init__(self, sub: torch.nn.Module) -> None:
        super().__init__()
        self.sub = sub

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.sub(x)


def _old_esrgan(stages: int, blocks: int = 2, feat: int = 16, grow: int = 8, channels: int = 3) -> torch.nn.Sequential:
    """ESRGAN's first network (`RRDB_Net` of its `architecture.py`): one list of layers, `stages` 2x upsamplings."""

    def conv(c_in: int, c_out: int) -> torch.nn.Conv2d:
        return torch.nn.Conv2d(c_in, c_out, 3, 1, 1)

    act = torch.nn.LeakyReLU(0.2)
    trunk = torch.nn.Sequential(*(RRDB(feat, grow) for _ in range(blocks)), conv(feat, feat))
    ups = [m for _ in range(stages) for m in (torch.nn.Upsample(scale_factor=2), conv(feat, feat), act)]
    return torch.nn.Sequential(conv(channels, feat), _Skip(trunk), *ups, conv(feat, feat), act, conv(feat, 3)).eval()


def _old_keys(net: torch.nn.Sequential) -> dict[str, torch.Tensor]:
    """Its state dict in the files: `model.1.sub.0.RDB1.conv1.0.weight`."""
    rename = functools.partial(re.sub, r"\.rdb(\d)\.conv(\d)\.", r".RDB\1.conv\2.0.")
    return {f"model.{rename(k)}": v for k, v in net.state_dict().items()}


def _check(m: restoration.RestorationModel, net: torch.nn.Module, scale: int) -> None:
    img = synthetic_image(16, 24, torch.device("cpu"))
    with torch.inference_mode():
        want = net(img)
        got = m._runner(img)["image"]  # unclamped: random weights saturate the clamp
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-4 * float(want.abs().max()))
    assert m.scale == scale


@pytest.mark.parametrize("stages", [0, 1, 2, 3])
def test_old_esrgan_files(tmp_path: Path, stages: int) -> None:
    """1x, 2x, 4x and 8x files of the community (`model.N` keys)."""
    torch.manual_seed(0)
    net = _old_esrgan(stages)
    path = tmp_path / "community.pth"
    torch.save(_old_keys(net), path)
    assert _checkpoint_family(path) == "realesrgan"
    m = restoration.load(path, mode="portable", device="cpu", dtype="float32")
    assert m.variant.id == ("realesrgan-x2plus" if stages == 1 else "realesrgan-x4plus")
    _check(m, net, 2**stages)


def test_old_esrgan_file_with_unshuffled_input(tmp_path: Path) -> None:
    torch.manual_seed(0)
    net = _old_esrgan(2, channels=12)
    torch.save(_old_keys(net), tmp_path / "2x.pth")
    m = restoration.load(tmp_path / "2x.pth", mode="portable", device="cpu", dtype="float32")
    _check(m, torch.nn.Sequential(torch.nn.PixelUnshuffle(2), net), 2)
    assert m(synthetic_image(17, 23, torch.device("cpu"))).image.shape == (1, 3, 34, 46)


@pytest.mark.parametrize("stages", [1, 2])
def test_bsrgan_files(tmp_path: Path, stages: int) -> None:
    """BSRGAN, RealSR and ESRGAN's second code: `RRDB_trunk` keys, BSRGANx2 with one upsampling stage."""
    torch.manual_seed(0)
    net = _old_esrgan(stages)
    ups = {f"{3 * i}.": f"upconv{i}." for i in range(1, stages + 1)}
    names = {"0.": "conv_first.", "1.sub.2.": "trunk_conv.", **ups}
    names |= {f"{3 * stages + 2}.": "HRconv.", f"{3 * stages + 4}.": "conv_last."}
    sd = {}
    for k, v in net.state_dict().items():
        new = re.sub(r"^1\.sub\.(\d)\.rdb(\d)", r"RRDB_trunk.\1.RDB\2", k)
        old = next((p for p in names if new.startswith(p)), "")
        sd[f"netG.{names.get(old, '')}{new[len(old) :]}"] = v
    torch.save({"params-ema": sd}, tmp_path / "BSRGAN.pth")
    _check(restoration.load(tmp_path / "BSRGAN.pth", mode="portable", device="cpu", dtype="float32"), net, 2**stages)


@pytest.mark.gpu
@pytest.mark.parametrize("stages", [0, 1, 3])
def test_esrgan_files_on_the_kernels(tmp_path: Path, stages: int) -> None:
    torch.manual_seed(0)
    net = _old_esrgan(stages, feat=64, grow=32)
    torch.save(_old_keys(net), tmp_path / "net.pth")
    m = restoration.load(tmp_path / "net.pth", mode="kernels", device="cuda")
    img = synthetic_image(64, 256, torch.device("cuda"))  # 8x: its last convs run in stripes
    with torch.inference_mode():
        want, got = net.cuda()(img), m._runner(img)["image"]
    torch.testing.assert_close(got.float(), want, rtol=0, atol=5e-3 * float(want.abs().max()))


def test_span_safetensors(tmp_path: Path) -> None:
    torch.manual_seed(0)
    net = SPAN(3, 3, feature_channels=52, upscale=2).eval()
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, tmp_path / "2x-span.safetensors")
    m = restoration.load(tmp_path / "2x-span.safetensors", mode="portable", device="cpu", dtype="float32")
    assert m.variant.id == "span-x2"
    _check(m, net, 2)


def test_span_without_input_norm(tmp_path: Path) -> None:
    """Files trained with neosr's defaults carry an empty `no_norm` key: mean 0, range 1."""
    torch.manual_seed(0)
    net = SPAN(3, 3, feature_channels=48, upscale=2, img_range=1.0, rgb_mean=(0.0, 0.0, 0.0)).eval()
    torch.save(net.state_dict() | {"no_norm": torch.zeros(1)}, tmp_path / "2x-neosr.pth")
    _check(restoration.load(tmp_path / "2x-neosr.pth", mode="portable", device="cpu", dtype="float32"), net, 2)


def test_masks_may_be_bool() -> None:
    """`sam(...).masks` (bool, tensor or array) masks the same pixels as a gray image."""
    model = SimpleNamespace(
        _runner=SimpleNamespace(mask="required"), _device=torch.device("cpu"), variant=SimpleNamespace(ref="x")
    )
    x, m = torch.rand(1, 3, 4, 6), torch.rand(4, 6) > 0.5
    for mask in (m, m.numpy(), m.byte().mul(255), m.float()):
        assert torch.equal(restoration.RestorationModel._mask(model, mask, x)[0, 0], m.float())


def test_swinir_small(tmp_path: Path) -> None:
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "torch.meshgrid", UserWarning)
        net = SwinIR(
            upscale=2, in_chans=3, img_size=16, window_size=8, img_range=1.0, depths=[2], embed_dim=12,
            num_heads=[2], mlp_ratio=2, upsampler="pixelshuffle", resi_connection="1conv",
        ).eval()  # fmt: skip
    torch.save({"params": net.state_dict()}, tmp_path / "swinir.pth")
    m = restoration.load(tmp_path / "swinir.pth", mode="portable", device="cpu", dtype="float32")
    assert m.variant.id == "swinir-m-x2"
    _check(m, net, 2)


def _hat() -> torch.nn.Module:
    return HAT(
        upscale=2, in_chans=3, img_size=16, window_size=8, compress_ratio=3, squeeze_factor=6, conv_scale=0.01,
        overlap_ratio=0.5, img_range=1.0, depths=[2], embed_dim=24, num_heads=[2], mlp_ratio=2,
        upsampler="pixelshuffle", resi_connection="1conv",
    )  # fmt: skip


def _dat() -> torch.nn.Module:
    return DAT(
        upscale=3, in_chans=3, img_size=16, img_range=1.0, split_size=[2, 4], depth=[3], embed_dim=32,
        num_heads=[2], expansion_factor=2, resi_connection="3conv", upsampler="pixelshuffledirect",
    )  # fmt: skip


@pytest.mark.parametrize(
    ("build", "family", "variant", "scale"), [(_hat, "hat", "hat-s-x4", 2), (_dat, "dat", "dat-light-x4", 3)]
)
def test_swin_families(
    tmp_path: Path, build: Callable[[], torch.nn.Module], family: str, variant: str, scale: int
) -> None:
    """HAT and DAT files (their keys also match SwinIR's block pattern) load as their own family, any size."""
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "torch.meshgrid", UserWarning)
        net = build().eval()
    torch.save({"params_ema": net.state_dict()}, tmp_path / "net.pth")
    assert _checkpoint_family(tmp_path / "net.pth") == family
    m = restoration.load(tmp_path / "net.pth", mode="portable", device="cpu", dtype="float32")
    assert m.variant.id == variant
    _check(m, net, scale)


@pytest.mark.parametrize("scale", [4, 1])
def test_rrdb_any_width_and_depth(tmp_path: Path, scale: int) -> None:
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=scale, num_feat=16, num_block=32, num_grow_ch=8).eval()
    torch.save(net.state_dict(), tmp_path / "narrow.pth")
    m = restoration.load(tmp_path / "narrow.pth", mode="portable", device="cpu", dtype="float32")
    assert m.variant.params["num_block"] == 32
    _check(m, net, scale)
    assert m(synthetic_image(17, 23, torch.device("cpu"))).image.shape == (1, 3, 17 * scale, 23 * scale)


def test_unsupported(tmp_path: Path) -> None:
    torch.save({"head.weight": torch.zeros(64, 3, 3, 3)}, tmp_path / "other.pth")
    assert _checkpoint_family(tmp_path / "other.pth") is None
    with pytest.raises(WeightsError, match=r"other\.pth: unsupported architecture"):
        restoration.load(tmp_path / "other.pth")
    gray = RRDBNet(num_in_ch=3, num_out_ch=1, scale=4, num_feat=8, num_block=1, num_grow_ch=4)
    torch.save(gray.state_dict(), tmp_path / "gray.pth")
    with pytest.raises(WeightsError, match=r"output channels 1 \(fastforks: 3\).*not supported"):
        restoration.load(tmp_path / "gray.pth")
    plus = _old_keys(_old_esrgan(2)) | {"model.1.sub.0.RDB1.conv1x1.weight": torch.zeros(8, 16, 1, 1)}
    torch.save(plus, tmp_path / "plus.pth")
    with pytest.raises(WeightsError, match=r"other layers \(model\.1\.sub\.0\.RDB1\.conv1x1\.weight\): not supported"):
        restoration.load(tmp_path / "plus.pth")
    with pytest.raises(WeightsError, match="no such file"):
        restoration.load(tmp_path / "missing.pth")


def test_load_path_rule(tmp_path: Path) -> None:
    """A path (PathLike, `/` or `\\`, a checkpoint suffix) is a file; anything else a model id; misuse is explicit."""
    assert all(map(is_path, [tmp_path, "a/b", "a\\b", "x.pth", "x.PT", "x.safetensors", "x.ckpt", "x.bin", "x.onnx"]))
    assert not any(map(is_path, ["realesrgan-x4plus", "realesrgan-x4plus@1", "x.png", 3]))
    with pytest.raises(WeightsError, match="no such file"):
        restoration.load("missing.pth")
    with pytest.raises(OptionsError, match="options and weights= are for model ids"):
        restoration.load(tmp_path / "w.pth", tile=64)
    with pytest.raises(ModelNotFoundError):
        restoration.load("no-such-model")
