"""Native facebookresearch/sam3 checkpoints (`sam3.pt`, SAM 3.1's `sam3.1_multiplex.pt`) as transformers detector keys.

The native file names the detector `detector.*` with fused attention projections (`in_proj_weight`, the ViT's `qkv`);
the transformers port this family follows (`detector_model.*`) splits them into `q_proj` / `k_proj` / `v_proj` along
dim 0 and drops the ViT position embedding's class token. Checked tensor for tensor: SAM 3's `sam3.pt` converts to
exactly the detector tensors of its `model.safetensors` (`tests/test_sam3_native.py`).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

__all__ = ["detector_state", "is_native", "multiplex_state"]

DETECTOR = "detector."  # native detector key prefix (the tracker's is `tracker.`)
_DROP = re.compile(  # native detector tensors the transformers checkpoint does not have
    r"backbone\.vision_backbone\.trunk\.blocks\.\d+\.attn\.freqs_cis"  # the RoPE table
    r"|backbone\.vision_backbone\.(sam2|interactive|propagation)_convs\..*"  # the trackers' necks (SAM 3.1: two)
    r"|backbone\.language_backbone\.encoder\.text_projection"  # CLIP's own projection (`params.UNUSED`)
    r"|geometry_encoder\.points_.*"  # point prompt projections
)
_LAYER = {"self_attn.out_proj": "self_attn.o_proj", "cross_attn_image.out_proj": "cross_attn.o_proj"}
_LAYER |= {"cross_attn_image": "cross_attn", "linear1": "mlp.fc1", "linear2": "mlp.fc2"}
_LAYER |= {"norm1": "layer_norm1", "norm2": "layer_norm2", "norm3": "layer_norm3"}
_DECODER = {"self_attn.out_proj": "self_attn.o_proj", "ca_text.out_proj": "text_cross_attn.o_proj"}
_DECODER |= {"cross_attn.out_proj": "vision_cross_attn.o_proj", "ca_text": "text_cross_attn"}
_DECODER |= {"cross_attn": "vision_cross_attn", "linear1": "mlp.fc1", "linear2": "mlp.fc2"}
_DECODER |= {"norm1": "vision_cross_attn_layer_norm", "norm2": "self_attn_layer_norm", "norm3": "mlp_layer_norm"}
_DECODER |= {"catext_norm": "text_cross_attn_layer_norm"}
_SCOPES: tuple[tuple[re.Pattern[str], str, Mapping[str, str]], ...] = tuple(
    (re.compile(native), hf, renames)  # native prefix -> transformers prefix, renames of the rest's leading parts
    for native, hf, renames in (
        (
            r"backbone\.vision_backbone\.trunk\.blocks\.(\d+)\.",
            r"vision_encoder.backbone.layers.\1.",
            {"attn.proj": "attention.o_proj", "attn": "attention", "norm1": "layer_norm1", "norm2": "layer_norm2"},
        ),
        (
            r"backbone\.vision_backbone\.trunk\.",
            "vision_encoder.backbone.",
            {
                "pos_embed": "embeddings.position_embeddings",
                "patch_embed.proj": "embeddings.patch_embeddings.projection",
                "ln_pre": "layer_norm",
            },
        ),
        (
            r"backbone\.vision_backbone\.convs\.(\d+)\.",
            r"vision_encoder.neck.fpn_layers.\1.",
            {
                "conv_1x1": "proj1",
                "conv_3x3": "proj2",
                "dconv_2x2": "scale_layers.0",
                "dconv_2x2_0": "scale_layers.0",
                "dconv_2x2_1": "scale_layers.2",
            },
        ),
        (
            r"backbone\.language_backbone\.encoder\.transformer\.resblocks\.(\d+)\.",
            r"text_encoder.text_model.encoder.layers.\1.",
            {"ln_1": "layer_norm1", "ln_2": "layer_norm2", "mlp.c_fc": "mlp.fc1", "mlp.c_proj": "mlp.fc2"}
            | {"attn": "self_attn"},
        ),
        (
            r"backbone\.language_backbone\.encoder\.",
            "text_encoder.text_model.",
            {
                "positional_embedding": "embeddings.position_embedding.weight",
                "token_embedding": "embeddings.token_embedding",
                "ln_final": "final_layer_norm",
            },
        ),
        (r"backbone\.language_backbone\.resizer\.", "text_projection.", {}),
        (r"transformer\.encoder\.layers\.(\d+)\.", r"detr_encoder.layers.\1.", _LAYER),
        (r"geometry_encoder\.encode\.(\d+)\.", r"geometry_encoder.layers.\1.", _LAYER),
        (
            r"geometry_encoder\.",
            "geometry_encoder.",
            {"encode_norm": "output_layer_norm", "norm": "prompt_layer_norm", "img_pre_norm": "vision_layer_norm"},
        ),
        (r"transformer\.decoder\.layers\.(\d+)\.", r"detr_decoder.layers.\1.", _DECODER),
        (
            r"transformer\.decoder\.",
            "detr_decoder.",
            {
                "norm": "output_layer_norm",
                "presence_token_out_norm": "presence_layer_norm",
                "presence_token_head": "presence_head",
                "bbox_embed": "box_head",
                "boxRPB_embed_x": "box_rpb_embed_x",
                "boxRPB_embed_y": "box_rpb_embed_y",
            },
        ),
        (
            r"dot_prod_scoring\.",
            "dot_product_scoring.",
            {"hs_proj": "query_proj", "prompt_proj": "text_proj", "prompt_mlp.out_norm": "text_mlp_out_norm"}
            | {"prompt_mlp": "text_mlp"},
        ),
        (
            r"segmentation_head\.",
            "mask_decoder.",
            {
                "instance_seg_head": "instance_projection",
                "semantic_seg_head": "semantic_projection",
                "mask_predictor.mask_embed": "mask_embedder",
                "cross_attend_prompt.out_proj": "prompt_cross_attn.o_proj",
                "cross_attend_prompt": "prompt_cross_attn",
                "cross_attn_norm": "prompt_cross_attn_norm",
            },
        ),
    )
)
_MLP = re.compile(r"(box_head|box_rpb_embed_[xy]|presence_head|ref_point_head|text_mlp)\.layers\.(\d+)\.")
_FUSED = re.compile(r"(\.qkv\.|\.in_proj_)(weight|bias)$")


def _rename(rest: str, renames: Mapping[str, str]) -> str:
    """`rest` with its longest leading dotted parts found in `renames` replaced."""
    for old in sorted(renames, key=len, reverse=True):
        if rest == old or rest.startswith(old + "."):
            return renames[old] + rest[len(old) :]
    return rest


def hf_name(native: str) -> str | None:
    """A native detector key (without `detector.`) -> its transformers name (`QKV`: fused q / k / v), None to drop."""
    if _DROP.fullmatch(native):
        return None
    fused = _FUSED.search(native)
    if fused:
        native = f"{native[: fused.start()]}.QKV.{fused[2]}"
    for pattern, prefix, renames in _SCOPES:
        m = pattern.match(native)
        if m:
            name = m.expand(prefix) + _rename(native[m.end() :], renames)
            return _MLP.sub(lambda p: f"{p[1]}.layer{int(p[2]) + 1}.", name)
    return native  # unknown: `load_strict` reports it


def is_native(state: Mapping[str, torch.Tensor]) -> bool:
    """Whether `state` is a native sam3 checkpoint (`detector.*` keys)."""
    return any(k.startswith(DETECTOR) for k in state)


def detector_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The detector of a native checkpoint under transformers names (without `detector_model.`), views, no copies."""
    out: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if not key.startswith(DETECTOR):
            continue
        name = hf_name(key.removeprefix(DETECTOR))
        if name is None:
            continue
        if ".QKV." in name:
            for part, chunk in zip(("q_proj", "k_proj", "v_proj"), tensor.chunk(3), strict=True):
                out[name.replace("QKV", part)] = chunk
        elif name == "vision_encoder.backbone.embeddings.position_embeddings":
            out[name] = tensor[:, 1:]  # without the class token
        else:
            out[name] = tensor
    return out


def multiplex_state(
    state: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Select the native SAM 3.1 tracker and its two necks without copying tensor storage."""
    tracker = {
        k.removeprefix("tracker.model.")
        .replace("transformer.encoder.", "memory_attention.", 1)
        .replace(".mlp.lin1.", ".mlp.layers.0.")
        .replace(".mlp.lin2.", ".mlp.layers.1."): v
        for k, v in state.items()
        if k.startswith("tracker.model.")
    }

    def neck(name: str) -> dict[str, torch.Tensor]:
        prefix = f"detector.backbone.vision_backbone.{name}_convs."
        out = {}
        for k, v in state.items():
            if k.startswith(prefix):
                key = hf_name("backbone.vision_backbone.convs." + k.removeprefix(prefix))
                if key is not None:
                    out[key.removeprefix("vision_encoder.neck.")] = v
        return out

    return tracker, neck("interactive"), neck("propagation")
