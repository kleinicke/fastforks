# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR), Copyright (c) 2024 Baidu,
# Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR), Copyright (c) 2021 Microsoft,
# DETR (https://github.com/facebookresearch/detr), Copyright (c) Facebook, Inc. and its affiliates,
# Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR), Copyright (c) 2020 SenseTime,
# and Hugging Face Transformers' DINOv2 with registers, Copyright 2024 Meta Inc. and the HuggingFace Inc. team.
# All Rights Reserved.
# ------------------------------------------------------------------------
"""RF-DETR for inference: windowed DINOv2-small, C2f projector, two-stage selection, deformable decoder, heads.

Rewritten from the authors' export path (roboflow/rf-detr at 5b22dfc0940697ce1abdfa681a5f7392b3eddbfb, `LWDETR.export`:
one projector level, one query group, reference boxes that no decoder layer refines) with its parameter names. `used`
drops the checkpoint tensors that only the training or an auxiliary output reads.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.sampling import grid_sample

from .build import CA_HEADS, DEPTH, DIM, GLOBAL_BLOCKS, OUT_BLOCKS, POINTS, SA_HEADS, VIT_DIM, VIT_HEADS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .build import Arch

EPS = 1e-6  # fixed: the DINOv2 LayerNorms, the channel LayerNorms of the projector and the segmentation blocks
FFN = 2048  # fixed: `dim_feedforward`
KEYPOINT_DIM = 8  # fixed: x, y, findable, visible, three precision terms, class logit
MASK_STRIDE = 4  # fixed: `mask_downsample_ratio`
PROPOSAL_SIZE = 0.05  # fixed: width and height of the encoder's proposals
VALID = (0.01, 0.99)  # fixed: a proposal with a value outside these bounds is masked

_UNUSED = re.compile(
    r"transformer\.enc_out\w*\.[1-9]\d*\."  # the query groups 1 to 12
    r"|transformer\.(keypoint_query_initializer_enc|enc_out_keypoint_embed)\."  # the encoder's own keypoints
    r"|keypoint_head\.keypoint_proj\.[02]\.(weight|bias)$|_kp_active_mask$|.*\.embeddings\.mask_token$"
)


def used(state: Mapping[str, torch.Tensor], num_queries: int) -> dict[str, torch.Tensor]:
    """The tensors of a checkpoint that `RFDETR` has: the first query group, its first `num_queries` queries."""
    out = {k: v for k, v in state.items() if not _UNUSED.match(k)}
    for k in ("refpoint_embed.weight", "query_feat.weight"):  # a checkpoint may hold more queries (Seg L: 300)
        if k in out:
            out[k] = out[k][:num_queries]
    return out


def _eager_cuda(x: torch.Tensor) -> bool:
    """Whether a call may use operators that autograd, `torch.compile` and the exporters do not take."""
    return x.is_cuda and not (torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.jit.is_tracing())


def decode_boxes(delta: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """The boxes (centre, size) of the offsets `delta` relative to the boxes `ref`."""
    return torch.cat((delta[..., :2] * ref[..., 2:] + ref[..., :2], delta[..., 2:].exp() * ref[..., 2:]), -1)


class Mlp(nn.Module):
    """Linear layers with ReLU between them."""

    def __init__(self, *dims: int) -> None:
        """Create a layer between each two of `dims`."""
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in itertools.pairwise(dims))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the layers."""
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)


class LinearReLU(nn.Linear):
    """A linear layer and its ReLU, on CUDA in one call."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - Linear keyword
        """`relu(linear(input))`."""
        if _eager_cuda(input) and not torch.is_autocast_enabled():
            rows = input.reshape(-1, input.shape[-1])
            return torch._addmm_activation(self.bias, rows, self.weight.t()).view(*input.shape[:-1], -1)  # noqa: SLF001
        return F.relu(F.linear(input, self.weight, self.bias))


class LayerScale(nn.Module):
    """A learned factor per channel."""

    def __init__(self) -> None:
        """Create the factors."""
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(VIT_DIM))


class SelfAttention(nn.Module):
    """DINOv2 self-attention without its output projection."""

    def __init__(self) -> None:
        """Create the projections."""
        super().__init__()
        self.query, self.key, self.value = (nn.Linear(VIT_DIM, VIT_DIM) for _ in range(3))
        self.qkv: nn.Linear | None = None

    def pack(self) -> None:
        """Join the three loaded projections into one layer."""
        layers = self.query, self.key, self.value
        w = layers[0].weight
        self.qkv = nn.Linear(VIT_DIM, 3 * VIT_DIM, device=w.device, dtype=w.dtype)
        self.qkv.load_state_dict({k: torch.cat([getattr(m, k) for m in layers]) for k in ("weight", "bias")})
        del self.query, self.key, self.value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, N, C]` tokens -> `[B, N, C]`."""
        b, n, c = x.shape
        qkv = (self.query(x), self.key(x), self.value(x)) if self.qkv is None else self.qkv(x).chunk(3, -1)
        q, k, v = (t.view(b, n, VIT_HEADS, -1).transpose(1, 2) for t in qkv)
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)


class Block(nn.Module):
    """A pre-norm DINOv2 block with LayerScale."""

    def __init__(self) -> None:
        """Create the parameters."""
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(VIT_DIM, EPS), nn.LayerNorm(VIT_DIM, EPS)
        dense = nn.ModuleDict({"dense": nn.Linear(VIT_DIM, VIT_DIM)})
        self.attention: Any = nn.ModuleDict({"attention": SelfAttention(), "output": dense})
        self.mlp: Any = nn.ModuleDict({"fc1": nn.Linear(VIT_DIM, 4 * VIT_DIM), "fc2": nn.Linear(4 * VIT_DIM, VIT_DIM)})
        self.layer_scale1, self.layer_scale2 = LayerScale(), LayerScale()

    def forward(self, x: torch.Tensor, windows: int) -> torch.Tensor:
        """`[B * windows, N, C]`: attend over the tokens of `windows` rows together."""
        b, n, c = x.shape
        y = self.attention.attention(self.norm1(x).view(b // windows, windows * n, c))
        x = self.attention.output.dense(y).view(b, n, c) * self.layer_scale1.lambda1 + x
        y = self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))
        return y * self.layer_scale2.lambda1 + x


class Dino(nn.Module):
    """DINOv2-small whose blocks attend within `num_windows`^2 windows, except the global blocks."""

    channels_last = False  # return the maps as channels-last views (CUDA)

    def __init__(self, a: Arch) -> None:
        """Create the parameters."""
        super().__init__()
        self.windows, side = a.num_windows, a.resolution // a.patch_size
        self.embeddings: Any = nn.Module()
        self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, VIT_DIM))
        self.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, side**2 + 1, VIT_DIM))
        patches = nn.Conv2d(3, VIT_DIM, a.patch_size, a.patch_size)
        self.embeddings.patch_embeddings = nn.ModuleDict({"projection": patches})
        self.encoder: Any = nn.ModuleDict({"layer": nn.ModuleList(Block() for _ in range(DEPTH))})
        self.layernorm = nn.LayerNorm(VIT_DIM, EPS)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        """Normalised image `[B, 3, R, R]` -> the normed maps `[B, C, R / patch, R / patch]` after `OUT_BLOCKS`."""
        e, nw = self.embeddings, self.windows
        x = e.patch_embeddings.projection(image)
        b, c, h, w = x.shape
        x = torch.cat((e.cls_token.expand(b, -1, -1), x.flatten(2).transpose(1, 2)), 1) + e.position_embeddings
        cls, x = x[:, :1].repeat(nw**2, 1, 1), x[:, 1:]
        x = x.reshape(b * nw, h // nw, nw, w // nw, c).transpose(1, 2).reshape(b * nw**2, -1, c)
        x, maps = torch.cat((cls, x), 1), []
        for i, block in enumerate(self.encoder.layer):
            x = block(x, nw**2 if i in GLOBAL_BLOCKS else 1)
            if i in OUT_BLOCKS:
                y = self.layernorm(x)[:, 1:].reshape(b * nw, nw, h // nw, w // nw, c).transpose(1, 2)
                y = y.reshape(b, h, w, c).permute(0, 3, 1, 2)
                maps.append(y if self.channels_last else y.contiguous())
        return maps


class ChannelNorm(nn.LayerNorm):
    """LayerNorm over the channels of a `[B, C, H, W]` map."""

    def __init__(self, dim: int) -> None:
        """Create the parameters."""
        super().__init__(dim, EPS)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - LayerNorm keyword
        """Normalise `input`."""
        return super().forward(input.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvX(nn.Module):
    """Convolution, channel LayerNorm, SiLU."""

    channels_last = False  # keep the memory format of the input (else NCHW)

    def __init__(self, cin: int, cout: int, kernel: int) -> None:
        """Create the parameters."""
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False)
        self.bn = ChannelNorm(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the three."""
        return F.silu(self.bn(self.conv(x if self.channels_last else x.contiguous())), inplace=True)


class Bottleneck(nn.Module):
    """Two 3x3 `ConvX`."""

    def __init__(self, dim: int) -> None:
        """Create the parameters."""
        super().__init__()
        self.cv1, self.cv2 = ConvX(dim, dim, 3), ConvX(dim, dim, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run both."""
        return self.cv2(self.cv1(x))


class C2f(nn.Module):
    """A 1x1 `ConvX` split in two, bottlenecks in a row, all their outputs joined by a 1x1 `ConvX`."""

    def __init__(self, cin: int, cout: int, blocks: int = 3) -> None:
        """Create the parameters."""
        super().__init__()
        c = cout // 2
        self.cv1, self.cv2 = ConvX(cin, 2 * c, 1), ConvX((2 + blocks) * c, cout, 1)
        self.m = nn.ModuleList(Bottleneck(c) for _ in range(blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, cin, H, W]` -> `[B, cout, H, W]`."""
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class Projector(nn.Module):
    """The backbone's maps -> one map of the decoder's width."""

    def __init__(self) -> None:
        """Create the parameters."""
        super().__init__()
        self.stages = nn.ModuleList([nn.Sequential(C2f(len(OUT_BLOCKS) * VIT_DIM, DIM), ChannelNorm(DIM))])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, 4 * C, h, w]` -> `[B, D, h, w]`."""
        return self.stages[0](x)


class Backbone(nn.Module):
    """DINOv2 and the projector; keypoints: a second projector for their cross-attention."""

    def __init__(self, a: Arch) -> None:
        """Create the parameters."""
        super().__init__()
        self.encoder: Any = nn.ModuleDict({"encoder": Dino(a)})
        self.projector = Projector()
        self.cross_attn_projector = Projector() if a.num_keypoints else None

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The projected map and the keypoints' one."""
        x = torch.cat(self.encoder.encoder(image), 1)
        return self.projector(x), None if self.cross_attn_projector is None else self.cross_attn_projector(x)


class DeformableAttention(nn.Module):
    """Each query reads `n_points` learned positions per head around its box in one map."""

    def __init__(self) -> None:
        """Create the projections."""
        super().__init__()
        self.d_model, self.n_heads, self.n_levels, self.n_points = DIM, CA_HEADS, 1, POINTS  # `shared.deform_attn`
        self.sampling_offsets = nn.Linear(DIM, CA_HEADS * POINTS * 2)
        self.attention_weights = nn.Linear(DIM, CA_HEADS * POINTS)
        self.value_proj, self.output_proj = nn.Linear(DIM, DIM), nn.Linear(DIM, DIM)

    def forward(
        self, query: torch.Tensor, ref: torch.Tensor, memory: torch.Tensor, shapes: list[tuple[int, int]]
    ) -> torch.Tensor:
        """`[B, Q, D]` queries with boxes `[B, Q, 1, 4]` in the flattened map `memory` `[B, h * w, D]`."""
        (b, q, d), [(h, w)] = query.shape, shapes
        heads = b * CA_HEADS
        weights = self.attention_weights(query).view(b, q, CA_HEADS, POINTS).softmax(-1)
        offsets = self.sampling_offsets(query).view(b, q, CA_HEADS, POINTS, 2)
        at = ref[:, :, None, :, :2] + offsets / POINTS * ref[:, :, None, :, 2:] * 0.5
        # a view for one image: grid_sample reads the strided map
        value = self.value_proj(memory).transpose(1, 2).view(b, CA_HEADS, -1, h * w).reshape(heads, -1, h, w)
        x = grid_sample(value, (2 * at - 1).transpose(1, 2).flatten(0, 1), align_corners=False)
        x = (x * weights.transpose(1, 2).reshape(heads, 1, q, POINTS)).sum(-1)
        return self.output_proj(x.view(b, d, q).transpose(1, 2).contiguous())


class DecoderLayer(nn.Module):
    """Self-attention of the queries, deformable cross-attention, feed-forward (post-norm)."""

    def __init__(self) -> None:
        """Create the parameters."""
        super().__init__()
        self.self_attn = nn.MultiheadAttention(DIM, SA_HEADS, batch_first=True)
        self.cross_attn = DeformableAttention()
        self.linear1, self.linear2 = LinearReLU(DIM, FFN), nn.Linear(FFN, DIM)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(DIM) for _ in range(3))

    def forward(
        self, x: torch.Tensor, pos: torch.Tensor, ref: torch.Tensor, memory: torch.Tensor, shape: tuple[int, int]
    ) -> torch.Tensor:
        """Queries `x` and their positions `[B, Q, D]`, boxes `[B, Q, 1, 4]`."""
        q = x + pos
        x = self.norm1(x + self.self_attn(q, q, x, need_weights=False)[0])
        x = self.norm2(x + self.cross_attn(x + pos, ref, memory, [shape]))
        return self.norm3(x + self.linear2(self.linear1(x)))


class KeypointLayer(DecoderLayer):
    """A decoder layer that also updates the keypoint queries of each instance."""

    def __init__(self) -> None:
        """Create the parameters."""
        super().__init__()
        self.kp_inst_self_attn = nn.MultiheadAttention(DIM, SA_HEADS, batch_first=True)
        self.instance_kp_layer_scale = nn.Parameter(torch.ones(1))
        self.kp_cross_attn = DeformableAttention()
        self.kp_linear1, self.kp_linear3 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)
        self.kp_inst_norm, self.kp_norm, self.kp_cross_attn_norm, self.kp_norm5 = (nn.LayerNorm(DIM) for _ in range(4))

    def keypoints(  # noqa: PLR0913, PLR0917 - the state, its positions and the memory
        self,
        x: torch.Tensor,
        points: torch.Tensor,
        pos: torch.Tensor,
        points_pos: torch.Tensor,
        mask: torch.Tensor,
        ref: torch.Tensor,
        memory: torch.Tensor,
        shape: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """After `forward`: the queries `x` `[B, Q, D]` and keypoint queries `points` `[B, Q, K, D]`."""
        b, n, k, d = points.shape
        both = torch.cat((x[:, :, None], points), 2).view(b * n, 1 + k, d)
        q = both + points_pos
        y = self.kp_inst_self_attn(q, q, both, attn_mask=mask, need_weights=False)[0].view(b, n, 1 + k, d)
        x = self.kp_inst_norm(x + y[:, :, 0] * self.instance_kp_layer_scale)
        points = self.kp_norm(points + y[:, :, 1:])
        q, ref = (points + pos[:, :, None]).view(b, n * k, d), ref.expand(-1, -1, k, -1).reshape(b, n * k, 1, 4)
        y = self.kp_cross_attn(q, ref, memory, [shape]).view(b, n, k, d)
        points = self.kp_cross_attn_norm(points + y)
        return x, self.kp_norm5(points + self.kp_linear3(F.relu(self.kp_linear1(points))))


class KeypointQueries(nn.Module):
    """The first keypoint queries of an instance: learned ones, modulated by its query."""

    def __init__(self, keypoints: int) -> None:
        """Create the parameters."""
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(keypoints, DIM))
        self.adaLN_modulation = nn.Sequential(nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, 3 * DIM))
        self.out_proj = nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[..., D]` -> `[..., K, D]`."""
        scale, shift, gate = self.adaLN_modulation(x[..., None, :]).chunk(3, -1)
        y = (scale + 1.0) * F.layer_norm(self.queries, (DIM,)) + shift
        return self.out_proj(y) * gate + self.queries


def sine_embedding(boxes: torch.Tensor) -> torch.Tensor:
    """Float32 boxes `[B, Q, 4]` -> `[B, Q, 512]`: sine and cosine at 64 frequencies of y, x, width and height."""
    frequencies = 10000 ** (torch.arange(0, 128, 2, dtype=torch.float32, device=boxes.device) / 128)
    yxwh = torch.cat((boxes[..., 1:2], boxes[..., :1], boxes[..., 2:]), -1)
    angle = (yxwh * (2 * math.pi))[..., None] / frequencies
    return torch.stack((angle.sin(), angle.cos()), -1).flatten(2)


class Decoder(nn.Module):
    """The decoder layers; the boxes stay those of the two-stage selection."""

    def __init__(self, a: Arch) -> None:
        """Create the parameters."""
        super().__init__()
        layer = KeypointLayer if a.num_keypoints else DecoderLayer
        self.layers = nn.ModuleList(layer() for _ in range(a.dec_layers))
        self.norm, self.ref_point_head = nn.LayerNorm(DIM), Mlp(2 * DIM, DIM, DIM)
        if a.num_keypoints:
            self.keypoint_pos_embed = nn.Parameter(torch.zeros(a.num_keypoints, DIM))
            blocked = torch.zeros(1 + a.num_keypoints, 1 + a.num_keypoints, dtype=torch.bool)
            self.register_buffer("keypoint_class_mask", blocked)

    def forward(  # noqa: PLR0913, PLR0917 - the queries, the memory and the same for the keypoints
        self,
        x: torch.Tensor,
        boxes: torch.Tensor,
        memory: torch.Tensor,
        shape: tuple[int, int],
        points: torch.Tensor | None = None,
        points_memory: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The queries `[B, Q, D]` after the last layer (normed) and the keypoint queries `[B, Q, K, D]`."""
        pos = self.ref_point_head(sine_embedding(boxes).to(x.dtype))
        ref = boxes[:, :, None].to(x.dtype)
        points_pos = None if points is None else F.pad(self.keypoint_pos_embed, (0, 0, 1, 0))  # none for the instance
        layers: Any = self.layers
        for layer in layers:
            x = layer(x, pos, ref, memory, shape)
            if points is not None:
                mask = self.keypoint_class_mask
                x, points = layer.keypoints(x, points, pos, points_pos, mask, ref, points_memory, shape)
        return self.norm(x), points


def proposals(shape: tuple[int, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The masked positions `[1, h * w, 1]` of a map and its float32 proposals `[1, h * w, 4]` (0 where masked)."""
    y, x = (
        (torch.arange(n, dtype=torch.float32, device=device) + 0.5) / torch.full((1,), n, device=device) for n in shape
    )
    y, x = torch.meshgrid(y, x, indexing="ij")
    size = torch.full_like(x, PROPOSAL_SIZE)
    boxes = torch.stack((x, y, size, size), -1).view(1, -1, 4)
    masked = ~((boxes > VALID[0]) & (boxes < VALID[1])).all(-1, keepdim=True)
    return masked, boxes.masked_fill(masked, 0.0)


class Transformer(nn.Module):
    """Two-stage selection (the best map positions give the boxes) and the decoder."""

    kept: tuple[torch.Tensor, torch.Tensor] | None = None  # the `proposals`, made once (CUDA graphs)

    def __init__(self, a: Arch) -> None:
        """Create the parameters."""
        super().__init__()
        self.num_queries, self.decoder = a.num_queries, Decoder(a)
        self.enc_output = nn.ModuleList([nn.Linear(DIM, DIM)])
        self.enc_output_norm = nn.ModuleList([nn.LayerNorm(DIM)])
        self.enc_out_class_embed = nn.ModuleList([nn.Linear(DIM, a.num_classes + 1)])
        self.enc_out_bbox_embed = nn.ModuleList([Mlp(DIM, DIM, DIM, 4)])
        if a.num_keypoints:
            self.keypoint_query_initializer = KeypointQueries(a.num_keypoints)

    def select(self, memory: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        """The float32 boxes `[B, Q, 4]` of the `num_queries` best positions of `memory` `[B, h * w, D]`."""
        masked, boxes = self.kept or proposals(shape, memory.device)
        x = self.enc_output[0](memory.masked_fill(masked, 0.0))
        scores = self.enc_out_class_embed[0](self.enc_output_norm[0](x)).max(-1)[0]
        best = scores.topk(self.num_queries, dim=1)[1][..., None]
        x = self.enc_output_norm[0](x.gather(1, best.expand(-1, -1, DIM)))
        boxes = boxes.expand(len(x), -1, -1).gather(1, best.expand(-1, -1, 4))
        return decode_boxes(self.enc_out_bbox_embed[0](x).float(), boxes)

    def forward(
        self, x: torch.Tensor, points_map: torch.Tensor | None, refpoints: torch.Tensor, queries: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Maps `[B, D, h, w]`, learned offsets `[Q, 4]` and queries `[Q, D]` -> queries, float32 boxes, keypoints."""
        shape = (x.shape[-2], x.shape[-1])
        memory = x.flatten(2).transpose(1, 2).contiguous()
        boxes = decode_boxes(refpoints.float(), self.select(memory, shape)).to(memory.dtype).float()
        q = queries.expand(len(memory), -1, -1).contiguous()
        points = points_memory = None
        if points_map is not None:
            points = self.keypoint_query_initializer(q)
            points_memory = points_map.flatten(2).transpose(1, 2).contiguous()
        q, points = self.decoder(q, boxes, memory, shape, points, points_memory)
        return q, boxes, points


class DepthwiseBlock(nn.Module):
    """Residual 3x3 depthwise convolution, LayerNorm, linear layer, GELU."""

    def __init__(self) -> None:
        """Create the parameters."""
        super().__init__()
        self.dwconv = nn.Conv2d(DIM, DIM, 3, padding=1, groups=DIM)
        self.norm, self.pwconv1 = nn.LayerNorm(DIM, EPS), nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, D, H, W]` -> the same."""
        w, b = self.dwconv.weight, self.dwconv.bias
        if _eager_cuda(x):  # PyTorch's own kernel, as upstream (cuDNN disabled)
            depthwise = torch._C._nn._conv_depthwise2d  # noqa: SLF001  # ty: ignore[unresolved-attribute]
            y = depthwise(x.contiguous(), w, (3, 3), b, (1, 1), (1, 1), (1, 1))
        else:
            y = self.dwconv(x)
        return F.gelu(self.pwconv1(self.norm(y.permute(0, 2, 3, 1)))).permute(0, 3, 1, 2) + x


class QueryBlock(nn.Module):
    """Residual pre-norm feed-forward layer."""

    def __init__(self) -> None:
        """Create the parameters."""
        super().__init__()
        self.norm_in = nn.LayerNorm(DIM)
        self.layers = nn.Sequential(nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[B, Q, D]` -> the same."""
        return self.layers(self.norm_in(x)) + x


class SegmentationHead(nn.Module):
    """Mask logits: the product of the projected queries and the refined map."""

    factors = False  # return the two factors (the kernels runner multiplies the kept queries only)

    def __init__(self, blocks: int) -> None:
        """Create the parameters."""
        super().__init__()
        self.blocks = nn.ModuleList(DepthwiseBlock() for _ in range(blocks))
        self.spatial_features_proj = nn.Conv2d(DIM, DIM, 1)
        self.query_features_block, self.query_features_proj = QueryBlock(), nn.Linear(DIM, DIM)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, queries: torch.Tensor, size: int) -> Any:  # noqa: ANN401 - logits or factors
        """Map `[B, D, h, w]`, queries `[B, Q, D]` -> logits `[B, Q, size, size]`."""
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
        for block in self.blocks:
            x = block(x)
        x = self.spatial_features_proj(x)
        q = self.query_features_proj(self.query_features_block(queries))
        if self.factors:
            return q, x
        return torch.matmul(q, x.flatten(2)).view(*q.shape[:2], size, size) + self.bias


class RFDETR(nn.Module):
    """RF-DETR detection, segmentation or keypoints of one image size."""

    def __init__(self, a: Arch) -> None:
        """Create the parameters."""
        super().__init__()
        self.arch = a
        self.backbone = nn.ModuleList([Backbone(a)])
        self.transformer = Transformer(a)
        self.refpoint_embed, self.query_feat = nn.Embedding(a.num_queries, 4), nn.Embedding(a.num_queries, DIM)
        self.class_embed, self.bbox_embed = nn.Linear(DIM, a.num_classes + 1), Mlp(DIM, DIM, DIM, 4)
        self.keypoint_embed = Mlp(DIM, DIM, DIM, KEYPOINT_DIM) if a.num_keypoints else None
        self.segmentation_head = SegmentationHead(a.dec_layers) if a.segmentation_head else None

    def forward(self, image: torch.Tensor) -> tuple[Any, ...]:
        """Normalised image `[B, 3, R, R]` -> float32 boxes `[B, Q, 4]` (centre, size; 0..1), logits `[B, Q, C + 1]`.

        Then the mask logits `[B, Q, R / 4, R / 4]`, or the float32 keypoints `[B, Q, 2 * K, 8]`: the joints of the
        background class (zeros), then the person's.
        """
        x, points_map = self.backbone[0](image)
        q, ref, points = self.transformer(x, points_map, self.refpoint_embed.weight, self.query_feat.weight)
        boxes, logits = decode_boxes(self.bbox_embed(q).float(), ref), self.class_embed(q)
        if self.segmentation_head is not None:
            return boxes, logits, self.segmentation_head(x, q, self.arch.resolution // MASK_STRIDE)
        if self.keypoint_embed is None:
            return boxes, logits
        delta = self.keypoint_embed(points).float()
        xy = delta[..., :2] * ref[:, :, None, 2:] + ref[:, :, None, :2]
        joints = self.arch.num_keypoints
        points = F.pad(torch.cat((xy, delta[..., 2:]), -1), (0, 0, joints, 0))
        boost = points[..., 7].contiguous().view(*logits.shape, joints).sum(-1)  # contiguous: upstream's order of the sum
        return boxes, logits + boost, points


def select_top(logits: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The `n` best (query, class) pairs of `[B, Q, C]` logits: scores, classes, queries; ties keep the order."""
    scores = logits.sigmoid().flatten(1)
    best = scores.argsort(dim=1, descending=True, stable=True)[:, :n]
    return scores.gather(1, best), best % logits.shape[2], best // logits.shape[2]


def corner_boxes(boxes: torch.Tensor, queries: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """`boxes` `[B, Q, 4]` (centre, size; 0..1) of the `queries` `[B, n]` as corners in images of `size` `[B, 2]`."""
    half = 0.5 * boxes[..., 2:]
    boxes = torch.cat((boxes[..., :2] - half, boxes[..., :2] + half), -1)
    boxes = boxes.gather(1, queries[..., None].expand(-1, -1, 4))
    scale = size.flip(1).repeat(1, 2).to(boxes.dtype)[:, None]  # width, height, width, height
    return (boxes * scale).clamp_min(0.0).clamp(max=scale)


def log_mean_trace(points: torch.Tensor) -> torch.Tensor:
    """Float32 keypoints `[..., K, 8]` -> the log of their mean covariance trace, weighted by findability."""
    a, b = -2.0 * points[..., 4], -2.0 * points[..., 6]  # the precision's Cholesky factor: log l11, l21, log l22
    c = 2.0 * points[..., 5].abs().clamp(min=1e-12).log() + a + b
    weight = points[..., 2].sigmoid().clamp(min=1e-12).log()
    return (torch.stack((a, b, c), -1).logsumexp(-1) + weight).logsumexp(-1) - weight.logsumexp(-1)


def channels_last_projector(net: RFDETR) -> None:
    """CUDA: DINOv2's maps as channels-last views, the projector's convs channels-last (weights and input).

    cuDNN ran these convs NHWC behind layout transposes; the outputs stay bit-identical without the NCHW copies, the
    LayerNorm permute copies and the transposes. The first 1x1 convs (`C2f.cv1`) keep NCHW: channels-last, cuDNN picks
    another kernel for some of them (rf-detr-m: 1536 -> 256 at 36 x 36, outputs differ).
    """
    backbone: Any = net.backbone[0]
    backbone.encoder.encoder.channels_last = True
    for projector in (backbone.projector, backbone.cross_attn_projector):
        if projector is not None:
            projector.to(memory_format=torch.channels_last)
            entry = projector.stages[0][0].cv1
            entry.to(memory_format=torch.contiguous_format)
            for module in projector.modules():
                if isinstance(module, ConvX) and module is not entry:
                    module.channels_last = True
