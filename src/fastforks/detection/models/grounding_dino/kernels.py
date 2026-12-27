"""The network on our kernels: `Portable`'s image pass in float16, one image at a time.

Two products of weights per encoder layer are multiplied at load: the fusion's heads are as wide as the model, so the
image tokens' projections (query, value, output) go into the few text tokens' instead.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks._optimize.conv_ops import RELU, conv_fused, lin, linear
from fastforks.kernels import frame_attn, gdino, msda, swin_attn, torch_ln
from fastforks.shared import maskformer

_PAD = -65504.0  # logit of the padded text tokens
_FFN_ROWS = 1 << 15  # image tokens per pass of the feed-forward layers, which are 8 times as wide as the tokens
_EDGE = 0.01  # proposals closer to the image's border are none


class _Fusion(NamedTuple):
    """The text side of one fusion layer, float16."""

    keys: torch.Tensor  # [heads * 512 + 8, 256]: the heads' logits' weights, their image values, the logits' biases
    key_bias: torch.Tensor
    image_bias: torch.Tensor
    text: torch.Tensor  # [256, heads * 256]: from the attended means of the image tokens to the text's update
    text_bias: torch.Tensor


class Vision(NamedTuple):
    """The projected image pyramid."""

    tokens: torch.Tensor  # [B, N, 256], the levels one after the other
    positions: torch.Tensor  # [N, 256]
    shapes: list[tuple[int, int]]


def prepare(net: Any, device: torch.device) -> None:  # noqa: ANN401 - transformers' network
    """Fit the weights of `net` (float16) to the functions below."""
    for library in (frame_attn, gdino, msda, torch_ln):
        library.load(device)
    maskformer.patch_swin(net, kernels=True)
    m = net.model
    for block in m.backbone.modules():
        if type(block).__name__ == "SwinLayer":
            a = block.attention
            if (block.ff_window, a.head_dim, block.ff_gelu) == (swin_attn.WINDOW, swin_attn.HEAD_DIM, True):
                swin_attn.load(device)
                override(block, _swin_layer)
    for layer in m.encoder.layers:
        fusion, points = layer.fusion_layer, layer.deformable_layer.self_attn
        fusion.ff_text = _text_side(fusion)
        del fusion.attn
        parts = points.sampling_offsets, points.attention_weights
        points.ff_where = tuple(torch.cat([getattr(p, name).data for p in parts]) for name in ("weight", "bias"))
        del points.sampling_offsets, points.attention_weights
    m.input_proj_vision.to(memory_format=torch.channels_last)


def _text_side(layer: Any) -> _Fusion:  # noqa: ANN401 - transformers' fusion layer
    a = layer.attn
    h, d = a.num_heads, a.head_dim
    if (h * d, d) != (a.embed_dim, gdino.WIDTH) or a.vision_dim != d or a.text_dim != d:
        msg = f"Grounding DINO's kernels need fusion heads as wide as the model, got {h} x {d} for {a.vision_dim}"
        raise ValueError(msg)

    def heads(p: torch.nn.Linear) -> tuple[torch.Tensor, torch.Tensor]:  # [heads, d, 256], [heads, d]
        return p.weight.double().view(h, d, d), p.bias.double().view(h, d)

    (query, query_bias), (key, key_bias) = heads(a.vision_proj), heads(a.text_proj)
    (value, value_bias), (mean, mean_bias) = heads(a.values_text_proj), heads(a.values_vision_proj)
    scale = layer.vision_param.double()[:, None]
    out = a.out_vision_proj.weight.double().view(d, h, d).permute(1, 0, 2) * scale  # [heads, 256, d]
    into = a.out_text_proj.weight.double().view(d, h, d).permute(1, 0, 2) * layer.text_param.double()[:, None]
    factors = query.mT * a.scale, out, query_bias[:, None] * a.scale
    keys, bias = (
        [(f @ p).flatten(0, 1) for f, p in zip(factors, side, strict=True)]
        for side in ((key, value, key), [b[..., None] for b in (key_bias, value_bias, key_bias)])
    )
    pad = (0, 0, 0, -h % 8)
    return _Fusion(
        F.pad(torch.cat(keys), pad).half(),
        F.pad(torch.cat(bias), pad).flatten().half(),
        (a.out_vision_proj.bias.double() * scale[:, 0]).half(),
        (into @ mean).transpose(0, 1).flatten(1).half(),
        ((into @ mean_bias[..., None]).sum((0, 2)) + a.out_text_proj.bias.double() * layer.text_param.double()).half(),
    )


def _norm(m: torch.nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    return torch_ln.layer_norm(x, m.normalized_shape, m.weight, m.bias, m.eps, every=True)


def _linear(m: torch.nn.Linear, x: torch.Tensor, res: torch.Tensor | None = None, act: int = 0) -> torch.Tensor:
    return linear(x, m.weight, m.bias, res, act=act, every=True, exact=res is not None)


def _mlp(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - transformers' prediction head
    for layer in m.layers[:-1]:
        x = _linear(layer, x, act=RELU)
    return _linear(m.layers[-1], x)


def _swin_layer(
    self: Any,  # noqa: ANN401 - transformers' `SwinLayer`
    x: torch.Tensor,
    size: tuple[int, int],
    *_: object,
    **__: object,
) -> tuple[torch.Tensor, None]:
    """`SwinLayer.forward` of 12 x 12 windows in image order: the attention finds the windows itself."""
    a, after = self.attention, self.layernorm_after
    b, c = x.shape[0], x.shape[2]
    y = linear(_norm(self.layernorm_before, x), a.ff_qkv_w, a.ff_qkv_b, every=True)
    y = linear(swin_attn.attention_map(y, size, a.ff_rpb[0], a.ff_qkv_b, self.ff_shift), a.o_proj.weight, a.o_proj.bias)
    norm = after.weight, after.bias, after.eps
    x, y = torch_ln.add_layer_norm(x.view(b, *size, c), y.view(b, *size, c), norm)
    y = maskformer._swin_mlp(self, y.flatten(0, 2), x.flatten(0, 2), fused=True)  # noqa: SLF001
    return y.view(b, -1, c), None


def visual_features(m: Any, x: torch.Tensor) -> Vision:  # noqa: ANN401 - transformers' model
    """The image pyramid's tokens of the normalised input `[B, 3, H, W]`."""
    maps = m.backbone.conv_encoder.model(x.half(), return_dict=True).feature_maps
    rows = [_project(layers, s) for layers, s in zip(m.input_proj_vision, maps, strict=False)]
    for layers in m.input_proj_vision[len(maps) :]:
        rows.append(_project(layers, maps[-1] if len(rows) == len(maps) else rows[-1].permute(0, 3, 1, 2)))
    shapes = [(r.shape[1], r.shape[2]) for r in rows]
    return Vision(torch.cat([r.flatten(1, 2) for r in rows], 1), positions(m, shapes, x), shapes)


def _project(layers: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a conv and its GroupNorm
    """An input projection of an fp16 map as channels-last rows `[B, H, W, C]`."""
    conv, norm = layers
    y = conv_fused(x, conv.weight, conv.bias, None, conv.padding, conv.stride, 0).permute(0, 2, 3, 1)
    return frame_attn.group_norm(y, norm.num_groups, norm.weight, norm.bias, norm.eps)


def positions(m: Any, shapes: list[tuple[int, int]], x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
    """The sine encodings of the levels' tokens, from one column and one row of each: half the channels each."""
    d = m.level_embed.shape[1] // 2
    out = x.new_empty((sum(h * w for h, w in shapes), 2 * d), dtype=m.level_embed.dtype)
    for part, (h, w), level in zip(out.split([h * w for h, w in shapes]), shapes, m.level_embed, strict=True):
        valid = torch.ones((1, h, w), dtype=torch.bool, device=x.device)
        column, row = (m.backbone.position_embedding(x, v)[0].to(out.dtype) for v in (valid[:, :, :1], valid[:, :1]))
        part[:, :d].view(h, w, d).copy_(column[:d].permute(1, 2, 0) + level[:d])
        part[:, d:].view(h, w, d).copy_(row[d:].permute(1, 2, 0) + level[d:])
    return out


def _fuse(
    layer: Any,  # noqa: ANN401 - transformers' fusion layer
    x: torch.Tensor,
    pos: torch.Tensor,
    text: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`FusionLayer.forward` of the image tokens `x` and `text`; also the new image tokens + `pos`."""
    x, text = _norm(layer.layer_norm_vision, x), _norm(layer.layer_norm_text, text)
    f, tokens, d = layer.ff_text, len(text), gdino.WIDTH
    heads = f.text.shape[1] // d
    side, pad = lin(text, f.keys, f.key_bias, exact=True), -tokens % 8
    both = F.pad(side[:, : 2 * heads * d], (0, 0, 0, pad)).view(-1, 2 * heads, d).transpose(0, 1).flatten(0, 1)
    keys, values = both.chunk(2)
    bias = F.pad(side[:, 2 * heads * d :][:, :heads].T, (0, pad), value=_PAD).flatten()
    x, moved, means = gdino.fusion(lin(x, keys, bias), x, pos, values, f.image_bias, heads)
    means = means.view(heads, -1, d)[:, :tokens].transpose(0, 1).flatten(1)
    return x, moved, lin(means.half(), f.text, f.text_bias, text, exact=True)


def _attend(  # noqa: PLR0913, PLR0917 - the attention's inputs
    m: Any,  # noqa: ANN401 - transformers' attention
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    res: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """`res` + transformers' multi-head attention of `[N, 256]` tokens."""
    q, k, v = (
        _linear(layer, x).unflatten(-1, (m.num_attention_heads, -1)).transpose(0, 1)[None]
        for layer, x in ((m.query, q), (m.key, k), (m.value, v))
    )
    return _linear(m.out_proj, F.scaled_dot_product_attention(q, k, v, mask)[0].transpose(0, 1).flatten(1), res)


def _feed_forward(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a transformers layer
    """`x` + its ReLU feed-forward layers."""
    if len(x) <= _FFN_ROWS:
        return _linear(m.fc2, _linear(m.fc1, x, act=RELU), x)
    return torch.cat([_feed_forward(m, part) for part in x.split(_FFN_ROWS)])


def _deform(
    layer: Any,  # noqa: ANN401 - transformers' `DeformableLayer`
    x: torch.Tensor,
    moved: torch.Tensor,
    shapes: list[tuple[int, int]],
    sizes: torch.Tensor,
) -> torch.Tensor:
    """`DeformableLayer.forward` of the image tokens `x`, and `moved` = `x` + their positions."""
    a = layer.self_attn
    where, points = linear(moved, *a.ff_where, every=True), a.n_heads * a.n_levels * a.n_points
    value = _linear(a.value_proj, x).view(len(x), a.n_heads, -1)
    y = gdino.deform(value, where[:, : 2 * points], where[:, 2 * points :], shapes, sizes)
    del value, where, moved
    x = _norm(layer.self_attn_layer_norm, _linear(a.output_proj, y, x))
    return _norm(layer.final_layer_norm, _feed_forward(layer, x))


def _encode(  # noqa: PLR0913, PLR0917 - the tokens and their layout
    encoder: Any,  # noqa: ANN401 - transformers' encoder
    vision: Vision,
    x: torch.Tensor,
    text: torch.Tensor,
    att: torch.Tensor,
    ids: torch.Tensor,
    sizes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The encoder's image and text tokens."""
    first = encoder.layers[0]
    text_pos = first.get_text_position_embeddings(text[None], None, ids[None])[0].to(text.dtype)
    mask = torch.zeros_like(att, dtype=text.dtype).masked_fill_(~att, _PAD)[None, None]
    for layer in encoder.layers:
        x, moved, text = _fuse(layer.fusion_layer, x, vision.positions, text)
        t = layer.text_enhancer_layer
        q = text + text_pos
        text = _norm(t.layer_norm_before, _attend(t.self_attn, q, q, text, text, mask))
        text = _norm(t.layer_norm_after, _feed_forward(t, text))
        x = _deform(layer.deformable_layer, x, moved, vision.shapes, sizes)
        del moved
    return x, text


def _border(n: int) -> int:
    """How many of `n` cells along an axis have their centre in the first `_EDGE` of it."""
    return int(((torch.arange(n, dtype=torch.float32) + 0.5) / n <= _EDGE).sum())


def _proposals(m: Any, x: torch.Tensor, text: torch.Tensor, vision: Vision) -> torch.Tensor:  # noqa: ANN401
    """The boxes `[Q, 4]` (cx, cy, w, h in 0..1) of the image tokens with the best text scores.

    `generate_encoder_output_proposals` and the heads behind it, but for the boxes only on the chosen tokens. Its
    candidates on the border are zeros before `enc_output`, so its bias after it.
    """
    obj, bias = _linear(m.enc_output, x), m.enc_output.bias
    table, start = [], 0
    for level, (h, w) in enumerate(vision.shapes):
        rows = obj[start : start + h * w].view(h, w, -1)
        for n, dim in ((h, 0), (w, 1)):
            if edge := min(_border(n), n):
                rows.narrow(dim, 0, edge).copy_(bias)
                rows.narrow(dim, n - edge, edge).copy_(bias)
        table.append((start, w, h, 0.05 * 2.0**level, _border(w), _border(h)))
        start += h * w
    obj = _norm(m.enc_output_norm, obj)
    scores = lin(obj, F.pad(text, (0, 0, 0, -len(text) % 8)))[:, : len(text)]  # the learned bias changes no order
    top = scores.amax(-1).topk(m.config.num_queries)[1]
    levels = device_tensor(table, dtype=torch.float32, device=x.device)
    level = (top[:, None] >= levels[1:, 0].long()).sum(-1)
    first, w, h, side, edge_x, edge_y = levels[level].unbind(-1)
    index = top - first.long()
    row = torch.div(index, w, rounding_mode="floor")
    column = index - row * w
    box = torch.stack(((column + 0.5) / w, (row + 0.5) / h, side, side), -1).logit()
    inside = (column >= edge_x) & (column < w - edge_x) & (row >= edge_y) & (row < h - edge_y)
    offsets = _mlp(m.encoder_output_bbox_embed, obj[top]).float()
    return (offsets + box).masked_fill_(~inside[:, None], math.inf).sigmoid()


def _box_encoding(ref: torch.Tensor, channels: int) -> torch.Tensor:
    """`encode_sinusoidal_position_embedding` of boxes `[Q, 4]`: `channels` each of y, x, w, h."""
    rate = 2 * math.pi / 10000 ** (torch.arange(0, channels, 2, device=ref.device) / channels)
    angle = torch.cat((ref[:, 1:2], ref[:, :1], ref[:, 2:]), 1)[..., None] * rate
    return torch.stack((angle.sin(), angle.cos()), -1).flatten(1).half()


def _decode(  # noqa: PLR0913, PLR0917 - the tokens and their layout
    decoder: Any,  # noqa: ANN401 - transformers' decoder
    x: torch.Tensor,
    text: torch.Tensor,
    y: torch.Tensor,
    ref: torch.Tensor,
    sizes: torch.Tensor,
    shapes: list[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The last layer's normed queries and the boxes that they refine."""
    meta = sizes[:, :2].long(), shapes, sizes[:, 2].long()
    for i, layer in enumerate(decoder.layers):
        if i:
            ref = (_mlp(decoder.bbox_embed[i - 1], y).float() + torch.logit(ref, eps=1e-5)).sigmoid()
        pos = _mlp(decoder.reference_points_head, _box_encoding(ref, decoder.config.d_model // 2))
        q = y + pos
        y = _norm(layer.self_attn_layer_norm, _attend(layer.self_attn, q, q, y, y))
        y = _norm(layer.encoder_attn_text_layer_norm, _attend(layer.encoder_attn_text, y + pos, text, text, y))
        y = _norm(layer.encoder_attn_layer_norm, _sample(layer.encoder_attn, y, pos, x, ref, *meta))
        y = _norm(layer.final_layer_norm, _feed_forward(layer, y))
    return _norm(decoder.layer_norm, y), ref


def _sample(  # noqa: PLR0913, PLR0917 - the queries, the image tokens and their layout
    a: Any,  # noqa: ANN401 - transformers' deformable attention
    y: torch.Tensor,
    pos: torch.Tensor,
    x: torch.Tensor,
    ref: torch.Tensor,
    sizes: torch.Tensor,
    shapes: list[tuple[int, int]],
    start: torch.Tensor,
) -> torch.Tensor:
    """`y` + the deformable attention of the queries to the image tokens `x` in their boxes `ref`."""
    q, layout = y + pos, (1, len(y), a.n_heads, a.n_levels, a.n_points)
    offsets = _linear(a.sampling_offsets, q).view(*layout, 2)
    weights = _linear(a.attention_weights, q).view(*layout[:3], -1).softmax(-1).view(layout)
    box = ref[None, :, None, None, None]
    where = (box[..., :2] + offsets * (box[..., 2:] * (0.5 / a.n_points))).half()
    value = _linear(a.value_proj, x).view(1, len(x), a.n_heads, -1)
    return _linear(a.output_proj, msda.sample(value, sizes, shapes, start, where, weights, a.im2col_step)[0], y)


def condition(
    m: Any,  # noqa: ANN401 - transformers' model
    vision: Vision,
    text: torch.Tensor,
    att: torch.Tensor,
    ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The queries `[B, Q, 256]`, the boxes that they refine and the text tokens `[B, T, 256]`, from one caption."""
    starts = [0]
    for h, w in vision.shapes:
        starts.append(starts[-1] + h * w)
    sizes = [(*shape, start) for shape, start in zip(vision.shapes, starts, strict=False)]
    layout = device_tensor(sizes, dtype=torch.int32, device=text.device)
    out = []
    for tokens in vision.tokens:
        x, t = _encode(m.encoder, vision, tokens, text[0], att[0], ids[0], layout)
        ref = _proposals(m, x, t, vision)
        out.append((*_decode(m.decoder, x, t, m.query_position_embeddings.weight, ref, layout, vision.shapes), t))
    y, ref, t = (torch.stack(p) for p in zip(*out, strict=True))
    return y, ref, t
