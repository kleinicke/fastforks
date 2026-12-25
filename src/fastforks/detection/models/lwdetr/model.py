"""LW-DETR runners: transformers' `LwDetrForObjectDetection` network, our forward and the authors' PostProcess.

As the Hugging Face `DeformableDetrImageProcessor` of the weights (transformers 5.19, torchvision backend) and the
authors' `SquareResize`: the image is resized to a `size` x `size` square (aspect ratio ignored; bilinear with
antialiasing on uint8 values: torch's integer kernel on the CPU, elsewhere in float and rounded, as torchvision does),
ImageNet mean / std. The network is the ViT backbone (interleaved window / global attention) -> the C2f projector (one
or two levels) -> the two-stage query selection (the encoder's `num_queries` best proposals) -> 3 deformable decoder
layers; one image, so no padding and every pixel valid (the forward below is `LwDetrModel.forward` without the masks,
so it runs as one CUDA graph). The authors' `PostProcess`: the best `num_select` of the `Q x 91` sigmoid scores; the
COCO category ids are mapped to `coco-80` and the unused ids dropped, then `score_threshold` and `max_detections`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.patch import is_base, override
from fastforks._core.preprocess import resize_levels
from fastforks._core.upload import device_tensor
from fastforks._optimize.conv_ops import GELU, SILU, linear
from fastforks.detection._rtdetr import SizeTable
from fastforks.detection._runner import Forward, Runner, joined, list_graphs, sizes, split_kept
from fastforks.kernels import cudnn_hacc
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fuse_conv_bn
from fastforks.shared.cuda_graphs import GraphCache
from fastforks.shared.deform_attn import sampled, use_fast_sampling
from fastforks.shared.seginfer import pretrained

from .params import MEAN, STD, UNUSED_IDS, Params  # noqa: F401
from .params import class_map as _class_map

if TYPE_CHECKING:
    from fastforks.detection._runner import Context


def class_map(num_ids: int) -> torch.Tensor:
    """COCO category id (index) -> `coco-80` label; -1 for id 0 and the unused ids."""
    return torch.from_numpy(_class_map(num_ids))


def square(image: torch.Tensor, size: int) -> torch.Tensor:
    """`[B, 3, H, W]` in [0, 1] -> `[B, 3, size, size]` uint8 values as float32 (the processor's resize)."""
    return resize_levels(image, (size, size))


def fold_batch_norms(net: torch.nn.Module) -> int:
    """Fold every conv + BatchNorm pair (transformers' `LwDetrConvNormLayer`) into the conv (float32); their count.

    Needed for float16, not only faster: some projector BatchNorms of the medium / large / xlarge weights hold running
    variances above the float16 range (up to 1.2e7; xlarge even one `inf`), which a float16 BatchNorm turns into `inf`
    and so zeroes those channels. Folded, the conv weights carry `gamma / sqrt(var + eps)` and stay in range.
    """
    n = 0
    for m in net.modules():
        conv, bn = getattr(m, "conv", None), getattr(m, "norm", None)
        if is_base(conv, torch.nn.Conv2d) and is_base(bn, torch.nn.BatchNorm2d):
            m.conv, m.norm = fuse_conv_bn(conv.float(), bn.float()), torch.nn.Identity()
            n += 1
    return n


def _refine(ref: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """The transformers `refine_bboxes`: centre shifted by `delta * size`, size scaled by `exp(delta)`; float32."""
    ref, delta = ref.float(), delta.float()  # float16 steps are 0.94 px at 1080p
    return torch.cat((delta[..., :2] * ref[..., 2:] + ref[..., :2], delta[..., 2:].exp() * ref[..., 2:]), -1)


class Network(torch.nn.Module):
    """`LwDetrForObjectDetection.forward` (inference, one query group) with every pixel valid.

    Normalised `[B, 3, H, W]` -> class logits `[B, Q, 91]` (index = COCO category id) and boxes `[B, Q, 4]` (centre
    x / y, width, height; 0..1), both float32.
    """

    def __init__(self, net: Any) -> None:  # noqa: ANN401 - transformers model
        """Wrap the loaded model."""
        super().__init__()
        self.net = net
        self._table = SizeTable()

    def _proposals(self, shapes: list[tuple[int, int]], like: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The encoder's box proposals `[1, S, 4]`, which positions have none, and the valid ratio (1) of one level."""
        one = like.new_ones(1, sum(h * w for h, w in shapes), 1, dtype=torch.float32)
        proposals, invalid = self.net.model.gen_encoder_output_proposals(one, one[..., 0] == 0, shapes)[1:]
        return proposals, invalid, like.new_ones(1, 1, 2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits and boxes of the decoder's last layer."""
        m = self.net.model
        feats = m.backbone.projector(m.backbone.backbone(x).feature_maps)
        shapes = [(int(f.shape[-2]), int(f.shape[-1])) for f in feats]
        src = torch.cat([f.flatten(2).transpose(1, 2) for f in feats], 1)
        b = len(src)
        proposals, invalid, ratio = self._table.get(tuple(shapes), src, lambda: self._proposals(shapes, src))
        query = m.enc_output_norm[0](m.enc_output[0](src.masked_fill(invalid, 0.0)))
        scores = m.enc_out_class_embed[0](query).masked_fill(invalid, float("-inf")).amax(-1)
        coords = _refine(proposals, m.enc_out_bbox_embed[0](query))
        top = scores.topk(m.num_queries, dim=1)[1]
        coords = coords.gather(1, top[..., None].expand(-1, -1, 4))
        ref = _refine(coords, m.reference_point_embed.weight[: m.num_queries][None].expand(b, -1, -1))
        h = m.query_feat.weight[: m.num_queries][None].expand(b, -1, -1)
        ref = ref.to(h.dtype)  # the network corrects the box that it sees: the last deltas are added to this one
        # `LwDetrDecoder.forward` with one box for all levels, without the norms of the layers nobody reads
        box, pos = m.decoder.get_reference(ref, ratio)
        for layer in m.decoder.layers:
            h = layer(
                h, position_embeddings=pos, reference_points=box, spatial_shapes_list=shapes, encoder_hidden_states=src
            )
        h = m.decoder.layernorm(h)
        boxes = _refine(ref, self.net.bbox_embed(h))
        return self.net.class_embed(h).float(), boxes


class Portable(Runner):
    """transformers' network in the compute dtype; PostProcess in float32."""

    dtypes = ("float32", "float16")
    batch = None  # `detect_batch`: a batch of images in one network call
    lists = True
    compiled_methods = ("__call__", "detect_batch")
    uint8_input = True
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network from the variant's config and weights."""
        super().__init__(ctx)
        net: Any = pretrained(ctx, config=0, weights=1)
        if not fold_batch_norms(net.eval()):
            msg = "LW-DETR: no conv + BatchNorm pair was folded (the transformers module tree changed)"
            raise RuntimeError(msg)
        self.dt = ctx.torch_dtype
        self.net = Network(net.to(ctx.device, self.dt))
        self.ids = class_map(net.config.num_labels).to(ctx.device)
        self.mean = torch.tensor(MEAN, device=ctx.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=ctx.device).view(1, 3, 1, 1)

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 values (float) -> the network input in the compute dtype."""
        return ((x / 255 - self.mean) / self.std).to(self.dt)

    def _forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(x)

    def select(self, logits: torch.Tensor, boxes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The best `num_select` scores, their labels (-1: unused id) and boxes (`x0, y0, x1, y1`, 0..1)."""
        scores, idx = logits.sigmoid().flatten(1).topk(self.ctx.params.num_select)  # [B, num_select]
        classes = logits.shape[-1]
        labels, query = self.ids[idx % classes], idx // classes
        cx, cy, bw, bh = boxes.gather(1, query[..., None].expand(-1, -1, 4)).unbind(-1)
        return scores, labels, torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1)

    def _selected(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """`select` of the network outputs of `square`'s `x`."""
        return self.select(*self._forward(self.normalise(x)))

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """Every detection above the threshold (best first, at most `max_detections`), in input pixels."""
        return self.detect_batch(image, score_threshold)[0]

    def detect_batch(
        self, images: torch.Tensor | list[torch.Tensor], score_threshold: float
    ) -> list[dict[str, torch.Tensor]]:
        """`__call__` for every image of `images` (`[B, 3, H, W]` or a list), one network call."""
        p: Any = self.ctx.params
        scores, labels, boxes = self._selected(joined(images, lambda x: square(x, p.size)))
        scale = [[(w, h, w, h)] for h, w in sizes(images)]
        out = boxes * device_tensor(scale, device=boxes.device, dtype=boxes.dtype)
        keep = (labels >= 0) & (scores >= score_threshold)
        return split_kept(keep, p.max_detections, boxes=out, scores=scores, labels=labels)

    def module(self) -> torch.nn.Module:
        """The network: RGB `[B, 3, H, W]` in `[0, 1]` (no resize; the model call takes `size` x `size`, default 640).

        Returns the class logits `[B, Q, 91]` (apply a sigmoid; index = COCO category id) and the boxes `[B, Q, 4]`
        (centre x / y, width, height; 0..1). The queries are the encoder's top-k, so their order is not stable under
        small changes.
        """
        return Forward(
            self.net,
            lambda net, x: net(self.normalise(x.mul(255).round())),
            output_names=("logits", "boxes"),
            query_scores=lambda logits: logits.sigmoid().amax(-1),
        )


def _conv_layer(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `LwDetrConvNormLayer`, its norm folded
    act = cudnn_hacc.act_code(m.activation) or SILU  # transformers has a SiLU class of its own
    return cudnn_hacc.module_conv(m.conv, x, act=act)


def _c2f_layer(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `LwDetrC2FLayer`
    """Its forward without the copy to channels-first maps."""
    maps = list(m.conv1(x).split(m.hidden_channels, 1))
    for block in m.bottlenecks:
        maps.append(block(maps[-1]))
    return m.conv2(torch.cat(maps, 1))


def _vit_layer(m: Any, x: torch.Tensor, **_: object) -> torch.Tensor:  # noqa: ANN401 - a `LwDetrViTLayer`
    """Its forward with GELU and the shortcuts inside the GEMMs (`_fuse_vit_layer`: the scales are in the weights)."""
    a, mlp, y = m.attention, m.intermediate, m.layernorm_before(x)
    if not m.window:
        y = y.reshape(len(x) // m.num_windows, -1, x.shape[-1])
    qkv = linear(y, a.qkv_weight, a.qkv_bias, every=True).unflatten(-1, (3, -1, a.head_dim)).transpose(1, 3)
    y = F.scaled_dot_product_attention(*qkv.unbind(2)).transpose(1, 2).reshape(x.shape)
    x = linear(y, a.o_proj.weight, a.o_proj.bias, x, every=True)
    y = linear(m.layernorm_after(x), mlp.fc1.weight, mlp.fc1.bias, act=GELU, every=True)
    return linear(y, mlp.fc2.weight, mlp.fc2.bias, x, every=True)


def _sampling(  # noqa: PLR0913 - transformers' signature
    m: Any,  # noqa: ANN401 - a `LwDetrMultiscaleDeformableAttention`
    *,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    position_embeddings: torch.Tensor,
    reference_points: torch.Tensor,
    spatial_shapes_list: list[tuple[int, int]],
    **_: object,
) -> tuple[torch.Tensor, None]:
    query = hidden_states + position_embeddings
    return sampled(m, query, reference_points, encoder_hidden_states, spatial_shapes_list), None


def _fuse_vit_layer(m: Any) -> None:  # noqa: ANN401 - a `LwDetrViTLayer`
    a, parts = m.attention, (m.attention.q_proj, m.attention.k_proj, m.attention.v_proj)
    bias = [p.weight.new_zeros(len(p.weight)) if p.bias is None else p.bias for p in parts]  # none for the keys
    a.register_buffer("qkv_weight", torch.cat([p.weight for p in parts]), persistent=False)
    a.register_buffer("qkv_bias", torch.cat(bias), persistent=False)
    del a.q_proj, a.k_proj, a.v_proj
    for fc, gamma in ((a.o_proj, m.gamma_1), (m.intermediate.fc2, m.gamma_2)):
        fc.weight.data, fc.bias.data = fc.weight * gamma[:, None], fc.bias * gamma
    override(m, _vit_layer)


class Kernels(Portable):
    """float16, fused convs (`cudnn_hacc`), GEMMs and sampling (`detr_ops`); one CUDA graph with the top-k per shape."""

    module = Runner.module  # the fused GEMMs are not exportable

    def __init__(self, ctx: Context) -> None:
        """Build the network, route its convolutions (groups 1) through `cudnn_hacc`, set up the graph cache."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        cudnn_hacc.route_convs(self.net.modules())
        for m in list(self.net.modules()):
            if hasattr(m, "gamma_1"):
                _fuse_vit_layer(m)
            elif is_base(getattr(m, "conv", None), torch.nn.Conv2d) and hasattr(m, "activation"):
                override(m, _conv_layer)
            elif hasattr(m, "bottlenecks"):
                override(m, _c2f_layer)
        use_fast_sampling(self.net, _sampling)
        self.graphs = None
        if ctx.params.cuda_graphs:
            after = cudnn_hacc.capture_after()
            self.graphs = list_graphs(GraphCache)(self._eager, capture_after=after, capture_warmup=False)

    def _eager(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Normalisation, network and top-k selection of `square`'s `x`, the graph's forward.

        The resize, the threshold and the scale to input pixels stay eager: a graph of the resize per input shape
        measured 0.1 ms at best, for up to 48 MiB more reserved. The normalisation takes the one `size` x `size` shape
        and so costs the graph only its float32 input.
        """
        return self.select(*self.net(self.normalise(x)))

    def _selected(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = None if self.graphs is None else self.graphs.run((x.device, x.dtype, tuple(x.shape)), x)
        return self._eager(x) if out is None else out

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        if self.graphs is not None:
            self.graphs.release()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
