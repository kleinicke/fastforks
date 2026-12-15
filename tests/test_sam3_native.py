"""The native sam3 checkpoint reader (`sam3/native.py`): SAM 3.1 ships only the native file."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from fastforks._core.checkpoint import load_state_dict
from fastforks.promptable_segmentation.models.sam3.model import PREFIX
from fastforks.promptable_segmentation.models.sam3.native import detector_state, hf_name, is_native, multiplex_state


@pytest.mark.parametrize(
    ("native", "hf"),
    [
        (
            "backbone.vision_backbone.trunk.blocks.3.attn.proj.weight",
            "vision_encoder.backbone.layers.3.attention.o_proj.weight",
        ),
        ("backbone.vision_backbone.trunk.blocks.3.attn.freqs_cis", None),
        ("backbone.vision_backbone.convs.1.dconv_2x2_1.bias", "vision_encoder.neck.fpn_layers.1.scale_layers.2.bias"),
        ("transformer.encoder.layers.0.cross_attn_image.out_proj.bias", "detr_encoder.layers.0.cross_attn.o_proj.bias"),
        ("transformer.decoder.layers.5.catext_norm.weight", "detr_decoder.layers.5.text_cross_attn_layer_norm.weight"),
        ("transformer.decoder.bbox_embed.layers.2.weight", "detr_decoder.box_head.layer3.weight"),
        ("dot_prod_scoring.prompt_mlp.out_norm.bias", "dot_product_scoring.text_mlp_out_norm.bias"),
        ("geometry_encoder.points_direct_project.weight", None),
        ("geometry_encoder.encode.1.self_attn.in_proj_weight", "geometry_encoder.layers.1.self_attn.QKV.weight"),
    ],
)
def test_native_names(native: str, hf: str | None) -> None:
    assert hf_name(native) == hf


def test_fused_projections_split_into_views() -> None:
    qkv = torch.arange(12.0).reshape(6, 2)
    pos = torch.zeros(1, 5, 3)
    state = {"tracker.x": qkv, "detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight": qkv}
    state["detector.backbone.vision_backbone.trunk.pos_embed"] = pos
    assert is_native(state)
    assert not is_native({PREFIX + "x": qkv})
    out = detector_state(state)
    stem = "vision_encoder.backbone.layers.0.attention."
    assert torch.equal(out[stem + "k_proj.weight"], qkv[2:4])
    assert out[stem + "v_proj.weight"].data_ptr() == qkv[4:].data_ptr()  # a view, no copy
    assert out["vision_encoder.backbone.embeddings.position_embeddings"].shape == (1, 4, 3)
    assert len(out) == 4  # the tracker key is not the detector's


def _local(name: str) -> Path:
    for root in os.environ.get("FASTFORKS_WEIGHTS_PATH", "").split(os.pathsep):
        if root and (path := Path(root, "sam3", name)).is_file():
            return path
    pytest.skip(f"sam3/{name} is not on FASTFORKS_WEIGHTS_PATH (gated)")


@pytest.mark.slow
def test_sam3_native_file_equals_the_transformers_detector() -> None:
    """SAM 3's `sam3.pt` converts to exactly the detector tensors of its `model.safetensors`."""
    ref = load_state_dict(_local("model.safetensors"), strip="")
    ref = {k.removeprefix(PREFIX): v for k, v in ref.items() if k.startswith(PREFIX)}
    del ref["text_encoder.text_projection.weight"]  # CLIP's own projection, unused (the native reader drops it)
    got = detector_state(load_state_dict(_local("sam3.pt"), strip=""))
    assert (sorted(got.keys() - ref.keys()), sorted(ref.keys() - got.keys())) == ([], [])
    bad = [k for k, v in ref.items() if not torch.equal(got[k], v)]
    assert not bad


def test_multiplex_tracker_and_necks_select_disjoint_native_weights() -> None:
    weight, interactive, propagation = (torch.randn(3, 4) for _ in range(3))
    prefix = "detector.backbone.vision_backbone."
    state = {
        "tracker.model.transformer.encoder.layers.2.linear1.weight": weight,
        "tracker.model.sam_mask_decoder.transformer.layers.0.mlp.lin2.weight": weight,
        f"{prefix}interactive_convs.1.dconv_2x2_1.bias": interactive,
        f"{prefix}propagation_convs.1.dconv_2x2_1.bias": propagation,
        f"{prefix}convs.1.dconv_2x2_1.bias": weight,
    }
    tracker, init, prop = multiplex_state(state)
    assert set(tracker) == {
        "memory_attention.layers.2.linear1.weight",
        "sam_mask_decoder.transformer.layers.0.mlp.layers.1.weight",
    }
    assert all(t is weight for t in tracker.values())
    key = "fpn_layers.1.scale_layers.2.bias"
    assert init.keys() == prop.keys() == {key}
    assert init[key] is interactive
    assert prop[key] is propagation
