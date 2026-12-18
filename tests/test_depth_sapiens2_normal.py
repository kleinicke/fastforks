"""Sapiens2 normal pieces on a tiny random network (CPU, no weights): resize-pad box, decoder, output frame."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from fastforks.depth.models.sapiens2_normal.model import _prepare, _shuffle_cl, finish
from fastforks.depth.models.sapiens2_normal.net import Arch, Sapiens2
from fastforks.depth.models.sapiens2_normal.params import fit

if TYPE_CHECKING:
    from pathlib import Path

TINY = Arch(embed_dim=64, depth=18, num_heads=4, grid=(4, 3), upsample=(16, 8, 8, 4), convs=(4, 4, 2))


@pytest.mark.parametrize(
    ("h", "w", "want"),
    [
        (64, 48, (64, 48, 0, 0)),  # the grid's aspect: no padding
        (100, 150, (32, 48, 16, 0)),  # landscape: scale 48 / 150, sides truncated, padded top / bottom
        (300, 100, (64, 21, 0, 13)),  # tall: scale 64 / 300, int(21.33), left = 27 // 2
    ],
)
def test_fit_matches_normal_resize_pad_image(h: int, w: int, want: tuple[int, int, int, int]) -> None:
    """Upstream `NormalResizePadImage._resize_maintain_aspect_ratio` (scale min, int(), pad // 2 on the left / top)."""
    assert fit(h, w, *TINY.grid) == want


def test_finish_crops_normalises_and_flips_to_camera() -> None:
    n = torch.zeros(1, 3, 64, 48)
    n[:, 0], n[:, 1], n[:, 2] = 2.0, 1.0, 2.0  # upstream frame: x right, y up, z to the viewer
    out = finish(n, (16, 0, 32, 48), (10, 15))
    assert out.shape == (1, 10, 15, 3)
    torch.testing.assert_close(out[0, 5, 7], torch.tensor([2.0, -1.0, -2.0]) / 3)


def test_network_shapes_and_state_dict_names() -> None:
    torch.manual_seed(0)
    net = Sapiens2(TINY).eval()
    torch.nn.init.normal_(net.backbone.rope_embed.periods, 10, 1)
    keys = set(net.state_dict())
    want = {"decode_head.input_conv.0.weight", "decode_head.upsample_blocks.3.0.weight", "decode_head.conv_normal.bias"}
    assert want <= keys
    assert {"decode_head.conv_layers.3.weight", "decode_head.conv_layers.6.weight"} <= keys  # Sequential 0, 3, 6
    assert net.decode_head.ups[0].out_channels == 16 * 4  # widened for the PixelShuffle
    with torch.inference_mode():
        y = net(torch.randn(1, 3, 64, 48))
    assert y.shape == (1, 3, 64, 48)
    assert bool(torch.isfinite(y).all())


def test_prepare_resize_branch_exports(tmp_path: Path) -> None:
    """The resize + round + clamp branch (input off the grid size) must pass the ONNX exporter's decomposition.

    It failed on `clamp(Tensor min, float max)` when `clamp_` got an int minimum with a float maximum.
    """
    pytest.importorskip("onnxscript")
    ctx = SimpleNamespace(params=SimpleNamespace(grid=TINY.grid), io=SimpleNamespace(input="0-1"))

    class Prep(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return _prepare(x, ctx)[0]  # ty: ignore[invalid-argument-type]

    torch.onnx.export(Prep().eval(), (torch.rand(1, 3, 100, 150),), str(tmp_path / "prep.onnx"), dynamo=True)


@pytest.mark.parametrize("channels", [3, 8, 128])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_shuffle_stores_biased_phases_in_channels_last(channels: int, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    torch.manual_seed(326)
    x = torch.randn(2, 4 * channels, 13, 17, device=device, dtype=torch.float16).contiguous(
        memory_format=torch.channels_last
    )
    bias = torch.randn(4 * channels, device=device, dtype=x.dtype)
    expected = F.pixel_shuffle(x + bias.view(1, -1, 1, 1), 2)
    actual = _shuffle_cl(x, bias)
    assert torch.equal(actual, expected)
    assert actual.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(_shuffle_cl(x), F.pixel_shuffle(x, 2))
