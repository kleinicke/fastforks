"""ViTMatte: the card and the portable forward (channels-last backbone, augmented-SDPA attention) against the vendored
transformers network, on a small random network (CPU)."""

from __future__ import annotations

import pytest
import torch

from fastforks import matting
from fastforks._core import registry
from fastforks._core.cards import Io
from fastforks._core.upload import capture_uploads
from fastforks.matting.models.vitmatte import model
from fastforks.matting.models.vitmatte.net.vitmatte import Config, VitMatteForImageMatting


def test_card() -> None:
    card, variant = registry.cards("matting")["vitmatte-s"]
    assert variant.outputs == ("alpha",)
    assert card.licence.code == card.licence.weights == "Apache-2.0"
    assert {"vitmatte-s", "vitmatte-b"} <= set(matting.list_models())
    assert matting.model_card("vitmatte-b").contract().inputs["trimap"] == "required"


@pytest.mark.parametrize("height", [70, 30])
def test_portable_matches_network(height: int) -> None:
    """Window + global blocks, residual blocks, interpolated position embedding and relative tables; images whose
    sides are not multiples of 32 (padding), a token grid that is no multiple of the window and one row of windows."""
    torch.manual_seed(0)
    cfg = Config(
        hidden_size=64,
        num_attention_heads=1,
        num_hidden_layers=4,
        window_block_indices=(0, 2),
        residual_block_indices=(1, 3),
        window_size=4,
        image_size=64,
        pretrain_image_size=48,
        convstream_hidden_sizes=(8, 16, 24),
        fusion_hidden_sizes=(32, 16, 8, 8),
    )
    net = VitMatteForImageMatting(cfg).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.normal_(0, 0.2)
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.normal_(0, 0.1)
                m.running_var.uniform_(0.5, 1.5)
    run = object.__new__(model.Portable)
    run.net, run.dtype = net, torch.float32
    run.geometry = model._Geometry(net, torch.float32, torch.device("cpu"))
    image, trimap = torch.rand(2, 3, height, 120), torch.rand(2, 1, height, 120)
    x = model.pixel_values(image, trimap, Io(input="mean_std", mean=(0.5,) * 3, std=(0.5,) * 3))
    assert x.shape == (2, 4, -(-height // 32) * 32, 128)
    with torch.no_grad():
        torch.testing.assert_close(run._net(x), net(x), atol=2e-5, rtol=1e-4)


def test_geometry_cached_in_inference_mode_supports_autograd() -> None:
    cfg = Config(hidden_size=16, num_attention_heads=1, num_hidden_layers=1, window_block_indices=(), image_size=32)
    net = VitMatteForImageMatting(cfg).eval()
    geometry = model._Geometry(net, torch.float32, torch.device("cpu"))
    with torch.inference_mode():
        pos, rel = geometry(2, 2)
    assert not pos.is_inference()
    assert all(not item.is_inference() for layer in rel for item in layer)
    x = torch.ones_like(rel[0][0], requires_grad=True)
    (x * rel[0][0]).sum().backward()
    assert x.grad is not None


def test_geometry_keeps_the_tables_of_the_last_sizes_only() -> None:
    """Images of ever new sizes must not fill the memory; a graph that is being recorded keeps what it reads."""
    cfg = Config(hidden_size=16, num_attention_heads=1, num_hidden_layers=1, window_block_indices=(), image_size=32)
    geometry = model._Geometry(VitMatteForImageMatting(cfg).eval(), torch.float32, torch.device("cpu"))
    with capture_uploads() as held:
        pos, rel = geometry(2, 2)
    assert [id(t) for t in held] == [id(t) for t in (pos, *rel[0])]
    for w in range(3, 3 + 2 * model._GRIDS):
        geometry(2, w)
    assert len(geometry.cache) == model._GRIDS
    assert (2, 2 + 2 * model._GRIDS) in geometry.cache


def test_fused_weights_share_module_storage_and_keep_float32_positions() -> None:
    cfg = Config(
        hidden_size=64,
        num_attention_heads=1,
        num_hidden_layers=1,
        window_block_indices=(),
        residual_block_indices=(0,),
        image_size=32,
    )
    layer = VitMatteForImageMatting(cfg).backbone.encoder.layer[0]
    packed = model._FusedLayer(layer, torch.device("cpu"))
    for name, param in layer.named_parameters():
        assert param.dtype == (torch.float32 if "rel_pos" in name else torch.float16)
    assert packed.qkv[0].data_ptr() == layer.attention.qkv.weight.data_ptr()
    assert packed.fc1[0].data_ptr() == layer.mlp.fc1.weight.data_ptr()
    assert packed.res is not None
    assert packed.res[1].data_ptr() == layer.residual.conv2.weight.data_ptr()
    assert packed.res[1].is_contiguous()
