"""Grounding DINO runners: transformers' `GroundingDinoForObjectDetection` network, our forward, cached text features.

As the Hugging Face `GroundingDinoImageProcessor` (transformers 5.19, torchvision backend): resize so the short side is
800 px and the long side at most 1333 (bilinear with antialiasing on uint8 values: torch's integer kernel on the CPU,
elsewhere in float and rounded, as torchvision does), ImageNet mean / std; one image, so no padding and an all-valid
pixel mask.

The queries are class names (`text`, else the card's label set) joined into one caption `"a . b . c ."` as in the
authors' COCO evaluation (`" . ".join(names) + " ."`), tokenized with BERT WordPiece (uncased); the model reads 256
tokens, so a longer list becomes several captions, which share the image features up to the fusion encoder, and the
best detections of all of them are kept. The text tower (BERT + projection) only depends on the caption, so it
runs once per query list (the last `_TEXT_CACHE` lists are kept). The image side runs every call: Swin backbone, the
fusion encoder and the decoder in the compute dtype, the last layer's class / box heads in float32. As the authors' COCO
post-processing (`PostProcessCocoGrounding`), a class score is the mean of the sigmoid token scores over the class
name's tokens; the best `max_detections` (query, class) pairs are kept if their score is above the threshold (strictly),
each a box in image pixels.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.errors import InputError
from fastforks._core.labels import label_set
from fastforks._core.mlx_cast import to_float32
from fastforks._core.patch import base_type, override
from fastforks._core.preprocess import resize_levels
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor, retain_for_cuda_graph
from fastforks._optimize.conv_ops import conv_fused, linear
from fastforks.detection._attention import deformable_sample
from fastforks.detection._runner import Forward, Runner
from fastforks.kernels import frame_attn, msda
from fastforks.shared import maskformer, mlx_wrap
from fastforks.shared.activations import linear_relu as _linear_relu
from fastforks.shared.bert_tokenizer import BertTokenizer
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.seginfer import pretrained
from fastforks.shared.text_cache import TextCache

from .params import (  # noqa: F401
    LONG,
    MEAN,
    SEPARATORS,
    SHORT,
    STD,
    Params,
    join_captions,
    phrase_masks,
    split_names,
    target_size,
)
from .params import TEXT_CACHE as _TEXT_CACHE

if TYPE_CHECKING:
    from fastforks.detection._runner import Context


@dataclass(frozen=True)
class Text:
    """Text features of one query list (batch 1)."""

    features: torch.Tensor  # [1, T, 256] compute dtype: the projected BERT output
    mask: torch.Tensor  # [1, T] bool, all true (no padding)
    attention: torch.Tensor  # [1, T, T] bool: tokens attend within their phrase (+ themselves)
    positions: torch.Tensor  # [1, T] int64: position ids restarting after each separator
    classes: torch.Tensor  # [C, T] float32: each class's tokens, rows sum to 1


def _msda(value, shapes, shapes_list, start, loc, weights, step):  # noqa: ANN001, ANN202, ARG001, PLR0913, PLR0917 - transformers' signature
    """`MultiScaleDeformableAttention.forward` on `deformable_sample`: `[B, Q, heads * dh]`, no stack of the samples."""
    points = loc.shape[4]
    return deformable_sample(value, loc.flatten(3, 4), weights.flatten(3), shapes_list, points)


def _attention_forward(  # noqa: PLR0913, PLR0917 - transformers' signature
    self: Any,  # noqa: ANN401 - upstream attention module
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    encoder_hidden_states: torch.Tensor | None = None,
    encoder_attention_mask: torch.Tensor | None = None,
    position_embeddings: torch.Tensor | None = None,
    reference_points: torch.Tensor | None = None,
    spatial_shapes: torch.Tensor | None = None,
    spatial_shapes_list: list[tuple[int, int]] | None = None,
    level_start_index: torch.Tensor | None = None,
    output_attentions: bool = False,  # noqa: FBT001, FBT002 - upstream signature
    *,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream's attention without its redundant spatial-length assertion.

    The runner constructs both the flattened features and spatial shapes from the same maps, so the check cannot fail;
    it read the shapes back from the device in each of the 12 layers (a host sync each), and ONNX tracing cannot
    trace it. Nor does it mask the values: every pixel is valid (`Portable.image`). Only calls asking for the attention
    maps run upstream's forward. `residual` (kernels) is added to the output; `msda.sample` finds the positions itself.
    """
    if output_attentions:
        return base_type(self).forward(
            self,
            hidden_states,
            attention_mask,
            encoder_hidden_states,
            encoder_attention_mask,
            position_embeddings,
            reference_points,
            spatial_shapes,
            spatial_shapes_list,
            level_start_index,
            output_attentions,
        )
    if position_embeddings is not None:
        hidden_states = hidden_states + position_embeddings
    assert encoder_hidden_states is not None  # noqa: S101
    assert reference_points is not None  # noqa: S101
    assert spatial_shapes is not None  # noqa: S101
    batch, queries, _ = hidden_states.shape
    length = encoder_hidden_states.shape[1]
    value = self.value_proj(encoder_hidden_states)
    value = value.view(batch, length, self.n_heads, self.d_model // self.n_heads)
    offsets = self.sampling_offsets(hidden_states).view(batch, queries, self.n_heads, self.n_levels, self.n_points, 2)
    weights = self.attention_weights(hidden_states).view(batch, queries, self.n_heads, self.n_levels * self.n_points)
    weights = F.softmax(weights, -1).view(batch, queries, self.n_heads, self.n_levels, self.n_points)
    if reference_points.shape[-1] == 2:  # noqa: PLR2004 - point coordinates
        if self.attn.forward is msda.sample:
            step = self.im2col_step
            result = msda.sample(
                value, spatial_shapes, spatial_shapes_list, level_start_index, offsets, weights, step, reference_points
            )
            if residual is None:
                return self.output_proj(result), weights
            return linear(result, self.output_proj.weight, self.output_proj.bias, residual, exact=True), weights
        normalizer = torch.stack([spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
        locations = reference_points[:, :, None, :, None, :] + offsets / normalizer[None, None, None, :, None, :]
    elif reference_points.shape[-1] == 4:  # noqa: PLR2004 - box coordinates
        locations = (reference_points[:, :, None, :, None, :2] + offsets / self.n_points
                     * reference_points[:, :, None, :, None, 2:] * 0.5)  # fmt: skip
    else:
        msg = f"Last dim of reference_points must be 2 or 4, got {reference_points.shape[-1]}"
        raise ValueError(msg)
    result = self.attn(
        value, spatial_shapes, spatial_shapes_list, level_start_index, locations, weights, self.im2col_step
    )
    return self.output_proj(result), weights


def _bi_attention_forward(
    self: Any,  # noqa: ANN401 - upstream attention module
    vision_features: torch.Tensor,
    text_features: torch.Tensor,
    vision_attention_mask: torch.Tensor | None = None,
    text_attention_mask: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, None], tuple[torch.Tensor, None]]:
    """Upstream `BiMultiHeadAttention.forward` (fusion layer, image <-> text) as two SDPA calls.

    Upstream builds the `[heads, image tokens, text tokens]` logits once, softmaxes them over the text tokens (image
    queries) and, transposed and copied, over the image tokens (text queries), with its head reshapes as copies too:
    at 800 x 1333 about 5 ms of copies and passes per image. The same two attentions run fused here (`q` already
    scaled, so `scale=1`). Upstream's max subtraction and +-50000 clamp only guard its float16 logits; softmax is
    shift-invariant, and SDPA accumulates the logits in float32. The attention weights are not returned (`None`).
    """
    b, nv, _ = vision_features.shape
    nt = text_features.shape[1]
    h, d = self.num_heads, self.head_dim
    qv = (self.vision_proj(vision_features) * self.scale).view(b, nv, h, d).transpose(1, 2)
    vv = self.values_vision_proj(vision_features).view(b, nv, h, d).transpose(1, 2)
    kt = self.text_proj(text_features).view(b, nt, h, d).transpose(1, 2)
    vt = self.values_text_proj(text_features).view(b, nt, h, d).transpose(1, 2)
    # upstream masks: True = padding; SDPA's boolean masks: True = attend
    mt = None if text_attention_mask is None else ~text_attention_mask[:, None, None, :]
    mv = None if vision_attention_mask is None else ~vision_attention_mask[:, None, None, :]
    ov = F.scaled_dot_product_attention(qv, kt, vt, attn_mask=mt, scale=1.0)
    ot = F.scaled_dot_product_attention(kt, qv, vv, attn_mask=mv, scale=1.0)
    ov = self.out_vision_proj(ov.transpose(1, 2).reshape(b, nv, self.embed_dim))
    ot = self.out_text_proj(ot.transpose(1, 2).reshape(b, nt, self.embed_dim))
    return (ov, None), (ot, None)


_Vision = tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]], torch.Tensor, torch.Tensor, torch.Tensor
]


_FUSION_MIN = 1 << 16  # image x (padded) text tokens from which the fused fusion softmax beats SDPA (Orin Nano)


def _bi_attention_kernels(  # noqa: PLR0913 - transformers' signature and the scale
    self: Any,  # noqa: ANN401 - upstream attention module
    vision_features: torch.Tensor,
    text_features: torch.Tensor,
    vision_attention_mask: torch.Tensor | None = None,
    text_attention_mask: torch.Tensor | None = None,
    *,
    vision_scale: torch.Tensor,
) -> tuple[tuple[torch.Tensor, None], tuple[torch.Tensor, None]]:
    """`_bi_attention_forward` from one float16 logits GEMM and `msda.fusion`'s two softmaxes, as upstream.

    The image's output is multiplied by `vision_scale` and added to `vision_features`.

    The heads are as wide as the model, so the image tokens' projections (query, value, output) are multiplied into the
    few text tokens instead, in float32. For the text's output that needs attention rows that sum to 1.

    SDPA's fused kernel runs the 256-wide heads with few text tokens at about a quarter of cuBLAS's rate (Orin Nano,
    800 x 1344 and the COCO caption: 15.0 -> 7.5 ms a layer). Small problems keep SDPA (launch-bound there).
    """
    nv, (b, nt, _) = vision_features.shape[1], text_features.shape
    if vision_features.dtype != torch.float16 or nv * (-(-nt // 8) * 8) < _FUSION_MIN:
        (ov, _), text = _bi_attention_forward(
            self, vision_features, text_features, vision_attention_mask, text_attention_mask
        )
        return (vision_features + ov * vision_scale, None), text
    h, d = self.num_heads, self.head_dim

    def text_side(proj: torch.nn.Linear) -> torch.Tensor:  # [B, heads, text tokens, d]
        y = F.linear(text_features.float(), proj.weight.float(), proj.bias.float())
        return y.view(b, nt, h, d).transpose(1, 2)

    keys, values = text_side(self.text_proj) * self.scale, text_side(self.values_text_proj)
    query, vision, out = self.vision_proj, self.values_vision_proj, self.out_vision_proj
    ov, means = msda.fusion(
        vision_features,
        (keys @ query.weight.float().view(h, d, -1)).half(),
        (keys @ query.bias.float().view(h, d, 1)).squeeze(-1).half(),
        (values @ out.weight.float().view(-1, h, d).permute(1, 2, 0) * vision_scale.float()).half(),
        out.bias * vision_scale,
        text_attention_mask,
        vision_attention_mask,
    )
    ot = means.float() @ vision.weight.float().view(h, d, -1).mT + vision.bias.float().view(h, 1, d)
    ot = self.out_text_proj(ot.transpose(1, 2).reshape(b, nt, h * d).half())
    return (ov, None), (ot, None)


def _fusion_layer_kernels(
    self: Any,  # noqa: ANN401 - upstream layer
    vision_features: torch.Tensor,
    text_features: torch.Tensor,
    attention_mask_vision: torch.Tensor | None = None,
    attention_mask_text: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, None], tuple[torch.Tensor, None]]:
    """Upstream `FusionLayer.forward`, the image's layer scale and sum in `_bi_attention_kernels`."""
    vision, text = self.layer_norm_vision(vision_features), self.layer_norm_text(text_features)
    (vision, _), (dt, _) = _bi_attention_kernels(
        self.attn, vision, text, attention_mask_vision, attention_mask_text, vision_scale=self.vision_param
    )
    return (vision, None), (text + self.text_param * dt, None)


def _deformable_layer_kernels(
    self: Any,  # noqa: ANN401 - upstream layer
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    **attention: Any,  # noqa: ANN401 - upstream's keywords, for `_attention_forward`
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream `DeformableLayer.forward` with both residual sums in the GEMMs, rounded once."""
    x, weights = _attention_forward(
        self.self_attn, hidden_states, attention_mask, hidden_states, residual=hidden_states, **attention
    )
    x = self.self_attn_layer_norm(x)
    y = self.activation_fn(self.fc1(x))
    x = linear(y, self.fc2.weight, self.fc2.bias, x, exact=True)
    del y  # 8 times as wide as x
    return self.final_layer_norm(x), weights


class Portable(Runner):
    """transformers' network in the compute dtype (the text tower once per query list), heads float32."""

    dtypes = ("float32", "float16")
    Params = Params
    uint8_input = True
    open_vocabulary = True
    compiled_methods = ("_visual_features", "_condition")  # shared backbone and text-conditioned transformer

    def __init__(self, ctx: Context) -> None:
        """Build the network from the variant's config and weights; the tokenizer; the default (label set) queries."""
        super().__init__(ctx)
        paths = ctx.weights()
        net: Any = pretrained(ctx, config=0, weights=1)
        self.dt = ctx.torch_dtype
        m = net.model
        halves = (
            m.text_backbone,
            m.text_projection,
            m.backbone,
            m.input_proj_vision,
            m.encoder,
            m.decoder,
            m.enc_output,
            m.enc_output_norm,
            m.encoder_output_bbox_embed,
            m.query_position_embeddings,
        )
        for part in halves:  # cast on the way: the float32 weights would be the peak of small inputs
            part.to(ctx.device, self.dt)
        m.level_embed.data = m.level_embed.data.to(self.dt)
        net.to(ctx.device)
        self.net = net
        for mod in net.modules():  # fastforks: shared deformable sampling (no stack of the samples), SDPA fusion
            if type(mod).__name__ == "MultiScaleDeformableAttention":
                mod.forward = _msda
            elif type(mod).__name__ in {
                "GroundingDinoMultiscaleDeformableAttention",
                "MMGroundingDinoMultiscaleDeformableAttention",
            }:
                override(mod, _attention_forward)
            elif type(mod).__name__ in {"GroundingDinoBiMultiHeadAttention", "MMGroundingDinoBiMultiHeadAttention"}:
                override(mod, _bi_attention_forward)
        self.head = net.bbox_embed[-1]
        # shared with the decoder (the same module, or tied weights since transformers 5.2x): a float copy
        if any(p.dtype != torch.float32 for p in self.head.parameters()):
            self.head = _float_copy(self.head)
        bias = getattr(net.class_embed[-1], "bias", None)  # MM-Grounding-DINO: logits / sqrt(d) + a learned bias
        self.logit_affine = None if bias is None else (math.sqrt(net.config.d_model), float(bias))
        self.mean = torch.tensor(MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=ctx.device).view(1, 3, 1, 1)
        self.tokenizer = BertTokenizer(paths[2])
        self.separators = {self.tokenizer.vocab[s] for s in SEPARATORS}
        self.max_len = net.config.max_text_len
        self.default = tuple(label_set(ctx.variant.output_info["label_set"]))
        self._text = TextCache[tuple[str, ...], tuple[Text, ...]](ctx.device, _TEXT_CACHE)

        self.graphs: SmallShapeGraphs[tuple[torch.Tensor, torch.Tensor]] | None = None
        if sys.platform == "linux" and ctx.device.type == "cuda":
            # Use explicit inputs for all caption tensors. Equal-length prompts
            # can share a recording even after eviction from the text cache.
            self.graphs = SmallShapeGraphs(self.image, pixels=LONG**2, one_shape=True, capture_warmup=False)

    def caption(self, names: tuple[str, ...]) -> tuple[list[int], torch.Tensor]:
        """Token ids of `" . ".join(names) + " ."` and each name's token map `[C, T]` (rows sum to 1)."""
        tok = self.tokenizer
        dot = tok.vocab["."]
        ids, spans = [tok.cls], []
        for n in names:
            p = tok.encode(n)
            if not p or all(i == dot for i in p):
                msg = f"class name {n!r} has no tokens besides separators"
                raise InputError(msg)
            spans.append((len(ids), len(ids) + len(p)))
            ids += [*p, dot]
        ids.append(tok.sep)
        if len(ids) > self.max_len:
            msg = f"the caption of {len(names)} class names has {len(ids)} tokens, the model reads {self.max_len}"
            raise InputError(msg)
        classes = torch.zeros(len(names), len(ids))
        for c, (a, b) in enumerate(spans):
            classes[c, a:b] = 1 / (b - a)
        return ids, classes

    def queries(self, names: tuple[str, ...]) -> tuple[Text, ...]:
        """Text features of the captions of `names` (cached for the `_TEXT_CACHE` latest lists)."""
        return self._text.get(
            names, lambda names: tuple(map(self._encode_text, split_names(self.tokenizer, names, self.max_len)))
        )

    def _encode_text(self, names: tuple[str, ...]) -> Text:
        ids, classes = self.caption(names)
        att_np, pos_np = phrase_masks(ids, self.separators)
        dev = self.ctx.device
        m = self.net.model
        i = device_tensor([ids], device=dev)
        att, pos = torch.from_numpy(att_np)[None].to(dev), torch.from_numpy(pos_np)[None].to(dev)
        with torch.no_grad():
            h = m.text_backbone(i, att[:, None], torch.zeros_like(i), pos).last_hidden_state
            feat = m.text_projection(h).to(self.dt)
        return Text(feat, torch.ones_like(i, dtype=torch.bool), att, pos, classes.to(dev))

    def pixels(self, image: torch.Tensor) -> torch.Tensor:
        """`[1, 3, H, W]` in [0, 1] -> the normalised network input (module docstring), float32."""
        size = target_size(*image.shape[-2:])
        return (resize_levels(image, size) / 255 - self.mean) / self.std

    def image(
        self, x: torch.Tensor, feat: torch.Tensor, att: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised input `[B, 3, H, W]` + text (batch 1) -> token logits `[B, Q, T]` and boxes `[B, Q, 4]`, float32.

        `GroundingDinoModel.forward` + the last decoder layer's heads of `GroundingDinoForObjectDetection.forward`
        (two-stage, all pixels and tokens valid).
        """
        return self._condition(self._visual_features(x), feat, att, pos)

    def _visual_features(self, x: torch.Tensor) -> _Vision:
        """Encode and project the image pyramid before the first text-dependent attention."""
        m = self.net.model
        b = x.shape[0]
        x = x.to(self.dt)
        pmask = torch.ones((b, *x.shape[-2:]), dtype=torch.long, device=x.device)
        vis, poss = m.backbone(x, pmask)
        del pmask
        maps = [m.input_proj_vision[i](s) for i, (s, _) in enumerate(vis)]
        masks = [k for _, k in vis]
        for lvl in range(len(maps), m.config.num_feature_levels):
            s = m.input_proj_vision[lvl](vis[-1][0] if lvl == len(vis) else maps[-1])
            k = torch.ones((b, *s.shape[-2:]), dtype=torch.bool, device=x.device)
            maps.append(s)
            masks.append(k)
            poss.append(m.backbone.position_embedding(s, k).to(s.dtype))
            del s, k
        del vis
        shapes = [tuple(s.shape[-2:]) for s in maps]
        src = torch.cat([s.flatten(2).transpose(1, 2) for s in maps], 1)
        mflat = torch.cat([k.flatten(1) for k in masks], 1)
        lpos = torch.cat(
            [p.flatten(2).transpose(1, 2) + m.level_embed[i].view(1, 1, -1) for i, p in enumerate(poss)], 1
        )
        del maps, masks, poss
        sh = device_tensor(shapes, dtype=torch.long, device=x.device)
        start = torch.cat((sh.new_zeros((1,)), sh.prod(1).cumsum(0)[:-1]))
        ratios = torch.ones((b, len(shapes), 2), dtype=src.dtype, device=x.device)
        return src, mflat, lpos, shapes, sh, start, ratios

    def _best_token(self, obj: torch.Tensor, text: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """The score `[B, image tokens]` of the best text token for each image token."""
        return self.net.model.encoder_output_class_embed(obj, text, valid).max(-1)[0]

    def _condition(
        self, vision: _Vision, feat: torch.Tensor, att: torch.Tensor, pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.net.model
        src, mflat, lpos, shapes, sh, start, ratios = vision
        b = src.shape[0]
        feat, att, pos = feat.expand(b, -1, -1), att.expand(b, -1, -1), pos.expand(b, -1)
        tmask = torch.ones(feat.shape[:2], dtype=torch.bool, device=src.device)
        enc = m.encoder(
            vision_features=src,
            vision_attention_mask=~mflat,
            vision_position_embedding=lpos,
            spatial_shapes=sh,
            spatial_shapes_list=shapes,
            level_start_index=start,
            valid_ratios=ratios,
            text_features=feat,
            text_attention_mask=~tmask,
            text_position_embedding=None,
            text_self_attention_masks=~att,
            text_position_ids=pos,
            return_dict=True,
        )
        vis_h, txt_h = enc.last_hidden_state_vision, enc.last_hidden_state_text
        del enc, src, lpos, feat, att, pos
        obj, proposals = m.generate_encoder_output_proposals(vis_h, ~mflat, shapes)
        score = self._best_token(obj, txt_h, tmask)
        coords = m.encoder_output_bbox_embed(obj) + proposals
        del obj, proposals
        top = torch.topk(score, m.config.num_queries, dim=1)[1]
        ref = torch.gather(coords, 1, top.unsqueeze(-1).expand(-1, -1, 4)).sigmoid()
        del coords, top
        target = m.query_position_embeddings.weight.unsqueeze(0).expand(b, -1, -1)
        dec = m.decoder(
            inputs_embeds=target,
            vision_encoder_hidden_states=vis_h,
            vision_encoder_attention_mask=mflat,
            text_encoder_hidden_states=txt_h,
            text_encoder_attention_mask=~tmask,
            reference_points=ref,
            spatial_shapes=sh,
            spatial_shapes_list=shapes,
            level_start_index=start,
            valid_ratios=ratios,
            self_attn_mask=None,
            return_dict=True,
        )
        hid = to_float32(dec.intermediate_hidden_states[:, -1])
        last_ref = dec.intermediate_reference_points[:, -2] if len(m.decoder.layers) > 1 else ref
        logits = hid @ to_float32(txt_h).transpose(-1, -2)
        if self.logit_affine is not None:
            logits = logits / self.logit_affine[0] + self.logit_affine[1]
        boxes = (self.head(hid) + torch.special.logit(to_float32(last_ref), eps=1e-5)).sigmoid()
        return logits, boxes

    def _image(self, x: torch.Tensor, text: Text) -> tuple[torch.Tensor, torch.Tensor]:
        run = self.graphs if self.graphs is not None and not torch.compiler.is_compiling() else self.image
        return run(x, text.features, text.attention, text.positions)

    def module(self) -> torch.nn.Module:
        """The network for the card's label set, the text features as constants.

        Normalised RGB `[B, 3, H, W]` -> class scores `[B, 900, 80]` (0..1: the mean token probability of each class
        name) and boxes `[B, 900, 4]` (centre x / y, width, height, 0..1 of the image).
        """
        (t,) = self.queries(self.default)
        feat, att, pos, classes = (v.clone() for v in (t.features, t.attention, t.positions, t.classes))

        def fn(net: Any, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401, ARG001 - Forward's call
            logits, boxes = self.image(x, feat, att, pos)
            return logits.sigmoid() @ classes.T, boxes

        return Forward(self.net, fn, output_names=("scores", "boxes"), query_scores=lambda s: s.amax(-1))

    @host
    def __call__(
        self, image: torch.Tensor, score_threshold: float, text: tuple[str, ...] | None = None
    ) -> dict[str, torch.Tensor]:
        """Detections of `text` (default: the card's label set) in one image."""
        texts = self.queries(self.default if text is None else text)
        x, size = self.pixels(image), (image.shape[-2], image.shape[-1])
        if len(texts) > 1:
            return self._captions(self._visual_features(x), texts, size, score_threshold)
        logits, boxes = self._image(x, texts[0])
        return self._detections(logits, boxes, texts[0], size, score_threshold)

    @host
    def detect_queries(
        self, image: torch.Tensor, score_threshold: float, groups: list[tuple[str, ...]]
    ) -> list[dict[str, torch.Tensor]]:
        """Share the Swin pyramid while preserving the joint image-text transformer for each caption."""
        vision = self._visual_features(self.pixels(image))
        size = (image.shape[-2], image.shape[-1])
        return [self._captions(vision, self.queries(names), size, score_threshold) for names in groups]

    def _captions(
        self, vision: _Vision, texts: tuple[Text, ...], size: tuple[int, int], score_threshold: float
    ) -> dict[str, torch.Tensor]:
        """The detections of one list of names, whose captions run one after the other."""
        parts = []
        for t in texts:
            logits, boxes = self._condition(vision, t.features, t.attention, t.positions)
            parts.append(self._detections(logits, boxes, t, size, score_threshold))
        return join_captions(parts, [len(t.classes) for t in texts], self.ctx.params.max_detections)

    def _detections(
        self, logits: torch.Tensor, boxes: torch.Tensor, t: Text, size: tuple[int, int], score_threshold: float
    ) -> dict[str, torch.Tensor]:
        prob = logits[0].sigmoid() @ t.classes.T  # [Q, C]
        n = prob.shape[1]
        k = min(self.ctx.params.max_detections, prob.numel())
        scores, flat = prob.flatten().topk(k)
        keep = scores > score_threshold
        scores, flat = scores[keep], flat[keep]
        cx, cy, bw, bh = boxes[0][flat // n].unbind(-1)
        h, w = size
        out = torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * device_tensor(
            [w, h, w, h], device=boxes.device, dtype=boxes.dtype
        )
        return {"boxes": out, "scores": scores, "labels": flat % n}


def _multihead_kernels(  # noqa: PLR0913, PLR0917 - transformers' signature
    self: Any,  # noqa: ANN401 - upstream attention module
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    output_attentions: bool = False,  # noqa: ARG001, FBT001, FBT002 - the callers ask for the maps and drop them
) -> tuple[torch.Tensor, None]:
    """Upstream's attention (matrix products and a softmax) as `F.scaled_dot_product_attention`, without the maps."""
    q, k, v = (
        layer(x).unflatten(-1, (self.num_attention_heads, -1)).transpose(1, 2)
        for layer, x in ((self.query, queries), (self.key, keys), (self.value, values))
    )
    out = F.scaled_dot_product_attention(q, k, v, attention_mask)
    return self.out_proj(out.transpose(1, 2).flatten(2)), None


def _float_copy(mod: torch.nn.Module) -> torch.nn.Module:
    import copy  # noqa: PLC0415

    return copy.deepcopy(mod).float()


def _project(layers: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a conv and its GroupNorm
    """An input projection of an fp16 map as channels-last rows `[B, H, W, C]`."""
    conv, norm = layers
    y = conv_fused(x, conv.weight, conv.bias, None, conv.padding, conv.stride, 0).permute(0, 2, 3, 1)
    return frame_attn.group_norm(y, norm.num_groups, norm.weight, norm.bias, norm.eps)


class Kernels(Portable):
    """Fused multi-scale sampling and fusion softmax kernels, Swin gathers; FFN ReLUs in the GEMM epilogue.

    The float16 linear layers run on the fused GEMM; the fusion's text-side GEMM, a sum over every image token, stays
    on cuBLAS with float32 sums (`msda.fusion`).
    """

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the portable network and replace its multi-scale sampler."""
        super().__init__(ctx)
        msda.load(ctx.device)
        maskformer.patch_swin(self.net, kernels=True)  # gathers for pad / roll / partition, fused MLPs
        for mod in self.net.modules():
            if type(mod).__name__ == "MultiScaleDeformableAttention":
                mod.forward = msda.sample
            elif type(mod).__name__ in {"GroundingDinoFusionLayer", "MMGroundingDinoFusionLayer"}:
                override(mod, _fusion_layer_kernels)
            elif type(mod).__name__ in {"GroundingDinoMultiheadAttention", "MMGroundingDinoMultiheadAttention"}:
                override(mod, _multihead_kernels)
            elif type(mod).__name__.endswith(("DeformableLayer", "DecoderLayer")) and isinstance(
                mod.activation_fn, torch.nn.ReLU
            ):
                override(mod.fc1, _linear_relu)
                mod.activation_fn = torch.nn.Identity()
                if type(mod).__name__.endswith("DeformableLayer"):
                    override(mod, _deformable_layer_kernels)
        frame_attn.load(ctx.device)
        self.net.model.input_proj_vision.to(memory_format=torch.channels_last)
        self._encodings: tuple[tuple[tuple[int, int], ...], torch.Tensor] | None = None

    def _visual_features(self, x: torch.Tensor) -> _Vision:
        m, b = self.net.model, x.shape[0]
        maps = m.backbone.conv_encoder.model(x.to(self.dt), return_dict=True).feature_maps
        rows = [_project(layers, s) for layers, s in zip(m.input_proj_vision, maps, strict=False)]
        for layers in m.input_proj_vision[len(maps) :]:
            rows.append(_project(layers, maps[-1] if len(rows) == len(maps) else rows[-1].permute(0, 3, 1, 2)))
        del maps
        shapes = [(r.shape[1], r.shape[2]) for r in rows]
        src = torch.cat([r.flatten(1, 2) for r in rows], 1)
        del rows
        sh = device_tensor(shapes, dtype=torch.long, device=x.device)
        start = torch.cat((sh.new_zeros((1,)), sh.prod(1).cumsum(0)[:-1]))
        ratios = torch.ones((b, len(shapes), 2), dtype=src.dtype, device=x.device)
        valid = torch.ones(src.shape[:2], dtype=torch.bool, device=x.device)
        return src, valid, self._positions(tuple(shapes), x).expand(b, -1, -1), shapes, sh, start, ratios

    def _positions(self, shapes: tuple[tuple[int, int], ...], x: torch.Tensor) -> torch.Tensor:
        """The position encodings of the levels' tokens, kept for the last sizes."""
        if self._encodings is None or self._encodings[0] != shapes:
            m, parts = self.net.model, []
            for i, shape in enumerate(shapes):
                valid = torch.ones((1, *shape), dtype=torch.bool, device=x.device)
                p = m.backbone.position_embedding(valid[:, None], valid).to(self.dt)
                parts.append(p.flatten(2).transpose(1, 2) + m.level_embed[i])
            pos = torch.cat(parts, 1)
            if x.is_cuda and torch.cuda.is_current_stream_capturing():
                return pos  # the graph's own
            self._encodings = shapes, pos
        retain_for_cuda_graph(self._encodings[1])
        return self._encodings[1]

    def _best_token(self, obj: torch.Tensor, text: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        return torch.bmm(obj, text.mT).amax(-1)  # every token is valid, and the learned bias changes no order


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}


class _Graph(Portable):
    """The exported MLX graph wraps the complete image and text network for a single query group."""

    detect_queries = Runner.detect_queries


# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_Graph, attrs=(), methods=("image",))}
