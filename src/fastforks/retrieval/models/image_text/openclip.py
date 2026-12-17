"""Load OpenCLIP's standard ViT and causal text towers with the same code as CLIP."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from fastforks.shared.seginfer import transformers

if TYPE_CHECKING:
    import torch

    from fastforks.retrieval._runner import Context

_NAMES = {
    "logit_scale": "logit_scale",
    "text_projection": "text_projection.weight",
    "visual.proj": "visual_projection.weight",
    "visual.class_embedding": "vision_model.embeddings.class_embedding",
    "visual.conv1.weight": "vision_model.embeddings.patch_embedding.weight",
    "visual.positional_embedding": "vision_model.embeddings.position_embedding.weight",
    "positional_embedding": "text_model.embeddings.position_embedding.weight",
    "token_embedding.weight": "text_model.embeddings.token_embedding.weight",
}


def convert(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename to CLIPModel, split packed QKV and transpose both projections. Keep unknown keys for strict loading."""
    out = {}
    for key, tensor in state.items():
        if key in _NAMES:
            out[_NAMES[key]] = tensor.T if key in {"text_projection", "visual.proj"} else tensor
            continue
        tower = "vision_model." if key.startswith("visual.") else "text_model."
        name = key.removeprefix("visual.").replace("transformer.resblocks.", "encoder.layers.")
        name = name.replace("ln_pre.", "pre_layrnorm.").replace("ln_post.", "post_layernorm.")
        name = name.replace("ln_final.", "final_layer_norm.").replace(".ln_1.", ".layer_norm1.")
        name = name.replace(".ln_2.", ".layer_norm2.").replace(".attn.", ".self_attn.")
        name = name.replace(".mlp.c_fc.", ".mlp.fc1.").replace(".mlp.c_proj.", ".mlp.fc2.")
        if ".in_proj_" in name:
            for part, t in zip("qkv", tensor.chunk(3), strict=True):
                out[tower + name.replace(".in_proj_", f".{part}_proj.")] = t
        else:
            out[tower + name] = tensor
    return out


def _projection_layout(layer: torch.nn.Linear) -> None:
    """Match OpenCLIP's [input, output] matrix on both the assignment and copy loading paths."""
    import torch  # noqa: PLC0415

    weight = layer.weight
    if not weight.T.is_contiguous():
        # Copy-loading user weights into nn.Linear otherwise changes the CUDA GEMM and its rounding.
        layer.weight = torch.nn.Parameter(weight.detach().T.contiguous().T, requires_grad=False)


def build(ctx: Context) -> torch.nn.Module:
    """Build the two GELU transformers from the pinned OpenCLIP config, without a runtime OpenCLIP dependency."""
    tf = transformers()
    cfg = json.loads(ctx.weights()[0].read_text(encoding="utf-8"))["model_cfg"]
    vision, text = cfg["vision_cfg"], cfg["text_cfg"]
    towers = {}
    for key, spec in (("vision_config", vision), ("text_config", text)):
        towers[key] = {
            "hidden_size": spec["width"],
            "intermediate_size": 4 * spec["width"],
            "num_hidden_layers": spec["layers"],
            "num_attention_heads": spec.get("heads", spec["width"] // 64),
            "hidden_act": "gelu",
            "projection_dim": cfg["embed_dim"],
        }
    towers["vision_config"].update(image_size=vision["image_size"], patch_size=vision["patch_size"])
    towers["text_config"].update(vocab_size=text["vocab_size"], max_position_embeddings=text["context_length"])
    config = tf.CLIPConfig(projection_dim=cfg["embed_dim"], **towers)
    with ctx.checkpoint_build(checked=True) as load:
        net = tf.CLIPModel(config)
        load(net, convert(ctx.state_dict(1, strip="")))
    if ctx.device.type == "cuda":
        _projection_layout(net.visual_projection)
        _projection_layout(net.text_projection)
    return net.eval().requires_grad_(requires_grad=False)
