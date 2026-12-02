"""A DINOv3 backbone stored in Meta's own layout (`qkv`, `mlp.w1`, ...) inside another model's checkpoint.

SAM 3D Body and GEM-X ship their ViT-H+ this way.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

_RENAMED = {
    "attn.proj": "attention.o_proj",
    "mlp.w1": "mlp.gate_proj",
    "mlp.w2": "mlp.up_proj",
    "mlp.w3": "mlp.down_proj",
    "norm1": "norm1",
    "norm2": "norm2",
}


def backbone_periods(sd: Mapping[str, torch.Tensor], prefix: str = "backbone.encoder.") -> torch.Tensor:
    """The RoPE periods Meta's code runs with (the stored, bfloat16-rounded ones), float32."""
    return sd[prefix + "rope_embed.periods"].float()


def backbone_state(sd: Mapping[str, torch.Tensor], prefix: str = "backbone.encoder.") -> dict[str, torch.Tensor]:
    """The gated backbone under `prefix`, under the names of `net.DINOv3ViT`.

    Not among them: `rope_embed.periods`, that network's table rounded to bfloat16 (`backbone_periods`).
    """
    width = sd[prefix + "cls_token"].shape[-1]
    out = {
        "embeddings.cls_token": sd[prefix + "cls_token"],
        "embeddings.register_tokens": sd[prefix + "storage_tokens"],
        "embeddings.mask_token": torch.zeros(1, 1, width),
        "embeddings.patch_embeddings.weight": sd[prefix + "patch_embed.proj.weight"],
        "embeddings.patch_embeddings.bias": sd[prefix + "patch_embed.proj.bias"],
        "norm.weight": sd[prefix + "norm.weight"],
        "norm.bias": sd[prefix + "norm.bias"],
    }
    i = 0
    while f"{prefix}blocks.{i}.norm1.weight" in sd:
        theirs, ours = f"{prefix}blocks.{i}.", f"layer.{i}."
        q, k, v = sd[theirs + "attn.qkv.weight"].chunk(3)
        # `bias_mask` zeroes the key bias (DINOv3's masked qkv bias)
        bq, _, bv = (sd[theirs + "attn.qkv.bias"] * sd[theirs + "attn.qkv.bias_mask"]).chunk(3)
        out[ours + "attention.q_proj.weight"], out[ours + "attention.q_proj.bias"] = q, bq
        out[ours + "attention.k_proj.weight"] = k
        out[ours + "attention.v_proj.weight"], out[ours + "attention.v_proj.bias"] = v, bv
        for source, target in _RENAMED.items():
            for part in ("weight", "bias"):
                out[f"{ours}{target}.{part}"] = sd[f"{theirs}{source}.{part}"]
        out[ours + "layer_scale1.lambda1"] = sd[theirs + "ls1.gamma"]
        out[ours + "layer_scale2.lambda1"] = sd[theirs + "ls2.gamma"]
        i += 1
    return out
