"""A DINOv3 backbone stored in Meta's own layout (`qkv`, `mlp.w1`, ...) inside another model's checkpoint.

SAM 3D Body and GEM-X ship their ViT-H+ this way, RoMa v2 its ViT-L descriptor and its matcher's blocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

_RENAMED = {
    "attn.proj": "attention.o_proj",
    "mlp.w1": "mlp.gate_proj",  # gated (ViT-H+)
    "mlp.w2": "mlp.up_proj",
    "mlp.w3": "mlp.down_proj",
    "mlp.fc1": "mlp.up_proj",
    "mlp.fc2": "mlp.down_proj",
    "norm1": "norm1",
    "norm2": "norm2",
}


def backbone_periods(sd: Mapping[str, torch.Tensor], prefix: str = "backbone.encoder.") -> torch.Tensor:
    """The RoPE periods Meta's code runs with (the stored, bfloat16-rounded ones), float32."""
    return sd[prefix + "rope_embed.periods"].float()


def backbone_state(
    sd: Mapping[str, torch.Tensor], prefix: str = "backbone.encoder.", layers: int = 99
) -> dict[str, torch.Tensor]:
    """The backbone under `prefix` (its first `layers` blocks), under the names of `net.DINOv3ViT`.

    Without a `cls_token` only the blocks and the last norm; blocks without LayerScale get scales of 1.
    Not among them: `rope_embed.periods`, that network's table rounded to bfloat16 (`backbone_periods`). Any other
    tensor under `prefix` that is not read keeps its own name, so that a strict load reports it as unexpected.
    """
    left = {k.removeprefix(prefix): v for k, v in sd.items() if k.startswith(prefix)}
    left.pop("rope_embed.periods", None)
    out = {"norm.weight": left.pop("norm.weight"), "norm.bias": left.pop("norm.bias")}
    if "cls_token" in left:
        out |= {
            "embeddings.cls_token": left.pop("cls_token"),
            "embeddings.register_tokens": left.pop("storage_tokens"),
            "embeddings.mask_token": torch.zeros(1, 1, len(out["norm.bias"])),
            "embeddings.patch_embeddings.weight": left.pop("patch_embed.proj.weight"),
            "embeddings.patch_embeddings.bias": left.pop("patch_embed.proj.bias"),
        }
        left.pop("mask_token", None)
    scales = any(k.endswith(".ls1.gamma") for k in left)
    i = 0
    while f"blocks.{i}.norm1.weight" in left:
        theirs, ours = f"blocks.{i}.", f"layer.{i}."
        i += 1
        if i > layers:
            left = {k: v for k, v in left.items() if not k.startswith(theirs)}
            continue
        q, k, v = left.pop(theirs + "attn.qkv.weight").chunk(3)
        bias, mask = left.pop(theirs + "attn.qkv.bias"), left.pop(theirs + "attn.qkv.bias_mask", None)
        bq, bk, bv = (bias if mask is None else bias * mask).chunk(3)
        out[ours + "attention.q_proj.weight"], out[ours + "attention.q_proj.bias"] = q, bq
        out[ours + "attention.k_proj.weight"] = k
        if mask is None:  # else it zeroes the key bias (DINOv3's masked qkv bias)
            out[ours + "attention.k_proj.bias"] = bk
        out[ours + "attention.v_proj.weight"], out[ours + "attention.v_proj.bias"] = v, bv
        for source, target in _RENAMED.items():
            for part in ("weight", "bias"):
                if (t := left.pop(f"{theirs}{source}.{part}", None)) is not None:
                    out[f"{ours}{target}.{part}"] = t
        for n in (1, 2):
            out[f"{ours}layer_scale{n}.lambda1"] = left.pop(f"{theirs}ls{n}.gamma") if scales else torch.ones(len(bq))
    return out | {prefix + k: v for k, v in left.items()}
