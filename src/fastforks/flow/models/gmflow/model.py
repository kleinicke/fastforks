"""GMFlow runners: weights -> upstream `UniMatch` network and the portable forward pass.

The forward pass is ours and follows upstream `UniMatch.forward` for `task="flow"` in eval mode with the settings of
upstream's `scripts/gmflow_evaluate.sh` (per scale: window splits of the Transformer, matching radius, propagation
radius; -1 = global). Differences that do not change the maths: the projection for the refinement is computed once
(upstream recomputes the same tensor in every refinement), and every attention (Transformer windows, global matching,
flow propagation) is one fused `scaled_dot_product_attention`, so the `[H*W, H*W]` score matrix (several GB at 1080p)
is never written (the kernels runner computes global matching and propagation as GEMMs over chunks of query rows,
`_chunked`). On CUDA in fp16 the CNN, the Transformer, the upsampling head and the refinement block run
under autocast; positions, matching, propagation, warping, correlation lookup and the flow stay float32 (the kernels
runner's refinement correlation reads the CNN's fp16 features and accumulates in float32, `_FlowCorrelation`).
"""

from __future__ import annotations

import contextlib
import functools
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.mlx_cast import to_float32, to_run_dtype
from fastforks._core.patch import override
from fastforks._core.tracing import fixed_onnx_shape
from fastforks._core.upload import retain_for_cuda_graph
from fastforks.flow._runner import Forward, Runner, encoded_pairs
from fastforks.kernels import fastbb, flow_upsample, gmflow, gmflow_match, raft_flow, vit_gemm
from fastforks.shared import mlx_wrap
from fastforks.shared.activations import InplaceGELU
from fastforks.shared.cnn_kernels import CL
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunablePairGraph
from fastforks.shared.instance_norm import RELU, instance_norm, is_in_resblock, resblock_forward
from fastforks.shared.sine_position import add_window_grid, window_grid

from .net.attention import sdpa
from .net.geometry import coords_grid, flow_warp
from .net.matching import local_correlation_softmax, local_correlation_with_flow
from .net.transformer import FeatureTransformer, TransformerLayer
from .net.unimatch import UniMatch
from .net.utils import upsample_flow_with_mask
from .params import REFINE_RADIUS, SCALES, Params
from .windows import window_orders

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from fastforks.flow._runner import Context

    from .net.attention import SelfAttnPropagation
    from .net.reg_refine import BasicUpdateBlock


_EXPORT_SCORES = 256 << 20  # fixed: bound each global ONNX score matrix to 256 MiB


def attend(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """`softmax(query @ key^T / sqrt(C)) @ value` for `[B, N, C]`, `[B, M, C]`, `[B, M, V]` (no `[N, M]` matrix)."""
    # TensorRT materializes the full score matrix for the two-channel values of global matching and
    # propagation. Each query sees all keys, so the softmax stays intact when we split the queries.
    if fixed_onnx_shape(*query.shape, key.shape[1]):
        rows = max(1, _EXPORT_SCORES // (query.shape[0] * key.shape[1] * query.element_size()))
        rows = rows // 128 * 128 or rows  # keep large GEMMs aligned
        if query.shape[1] > rows:
            kt = key.transpose(1, 2)
            scale = query.shape[-1] ** 0.5
            return torch.cat([((q @ kt) / scale).softmax(-1) @ value for q in query.split(rows, dim=1)], dim=1)
    return sdpa(query, key, value)


def _headed(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    channels = v.shape[-1]
    if channels % 8:
        v = F.pad(v, (0, -channels % 8))
    q, k, v = (x.contiguous().unsqueeze(1) for x in (q, k, v))
    bias = None if mask is None else to_run_dtype(mask, q.dtype).unsqueeze(1)  # .to: a no-op in the MLX twin
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias).squeeze(1)[..., :channels]


_FUSED_EXPECTATION_TOKENS = 16_384  # fixed: global CUDA matching starts to benefit from fusion at this row length
_MATCH_SCORES = 128 << 20  # fixed: bytes of one chunk of float32 matching scores (61 vs 80 ms fused at 1080p)


FUSED_MATCH = True  # fixed: implementation switch, not an architecture constant
"""Global matching and propagation in one `gmflow_match` kernel (float32 scores in registers, online softmax) instead
of chunked score GEMMs + `expectation2`: 1080p gmflow-scale1 204.1 -> 171.5 ms, scale2 530.7 -> 450.6 ms, peak
unchanged, 9 goldens pass (results/kgap_trt/gmflow_match)."""


def _fused_match(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor | None:
    """`attend` in one `gmflow_match` pass for 128-channel float32 features and 2-channel values, else None."""
    if not FUSED_MATCH or query.shape[-1] != gmflow_match.CHANNELS or value.shape[-1] != 2:  # noqa: PLR2004
        return None
    library = gmflow_match.load(query.device)
    if library is None:
        return None
    b, n, m = query.shape[0], query.shape[1], key.shape[1]
    qt = query.transpose(1, 2).contiguous()  # a view for the matching's own [B, C, H*W] features
    kt = (key * key.shape[-1] ** -0.5).transpose(1, 2).contiguous()
    value = value.contiguous()
    out = value.new_empty((b, n, 2))
    grid = (-(-n // gmflow_match.ROWS), b, 1)
    library.launch("match_fused", grid, (256, 1, 1), qt, kt, value, out, n, m, smem=gmflow_match.SMEM)
    return out


def _chunked(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, fused_expectation: bool = False
) -> torch.Tensor:
    """`attend` as float32 GEMMs and a softmax over chunks of query rows (CUDA global matching and propagation).

    The fused float32 SDPA kernel is slow for the 2-channel values of the match and the flow; a chunk of the scores
    (`_MATCH_SCORES`, not the whole `[N, M]` matrix) costs less and sums the softmax exactly (max error 5e-5 vs
    3.5e-4 px against float64 at 1080p).
    """
    fused = _fused_match(query, key, value)
    if fused is not None:
        return fused
    b, n, m = query.shape[0], query.shape[1], key.shape[1]
    library = gmflow.load(query.device) if fused_expectation and m >= _FUSED_EXPECTATION_TOKENS else None
    if library is not None:
        value = value.contiguous()
    step = max(256, _MATCH_SCORES // (4 * b * m) // 256 * 256)
    key_t = (key * key.shape[-1] ** -0.5).transpose(1, 2)
    out = value.new_empty((b, n, value.shape[-1]))
    scores = None
    for start in range(0, n, step):
        rows = query[:, start : start + step]
        if scores is None or scores.shape[1] != rows.shape[1]:
            scores = torch.bmm(rows, key_t)
        else:
            torch.bmm(rows, key_t, out=scores)
        if library is None:
            torch.bmm(scores.softmax(-1), value, out=out[:, start : start + step])
        else:
            count = rows.shape[1]
            library.launch("expectation2", (count, b, 1), (256, 1, 1), scores, value, out[:, start:], count, m, n)
    return out


_PROPAGATION_BYTES = 96 << 20  # fixed: CUDA workspace budget for local feature windows


_CORR_GATHER = 24 << 20  # fixed: bytes of gathered feature rows per chunk, L2-resident (25.9 vs 28.2 ms at 256 MiB)


class _FlowCorrelation:
    """`local_correlation_with_flow` (zeros padding) as dot products at integer positions (CUDA refinement, NHWC).

    The window offsets are integers and the flow is shared by a pixel's window, so all its samples have the same
    bilinear fraction: each correlation is the bilinear blend of the dot products at the `(2R + 2)^2` integer positions
    around the flow target. Those are gathered rows of the second feature map in its own dtype (the fp16 features of
    the autocast CNN, exact) with float32 accumulation; upstream's `grid_sample` writes `(2R + 1)^2` float32 samples per
    pixel instead. 1080p, one refinement: 26 vs 36 ms; max difference 2e-4 on correlations up to 5.
    """

    def __init__(self, feature0: torch.Tensor, feature1: torch.Tensor, radius: int) -> None:
        b, c, h, w = feature0.shape
        self.shape, self.radius = (b, c, h, w), radius
        rows = feature1.flatten(2).transpose(1, 2)
        self.table = torch.cat([rows, rows.new_zeros((b, 1, c))], dim=1).flatten(0, 1)  # [B * (HW + 1), C]; 0 row
        self.query = feature0.flatten(2).transpose(1, 2).reshape(b * h * w, 1, c)
        self.offsets = torch.arange(-radius, radius + 2, device=feature0.device)
        self.base = torch.arange(b, device=feature0.device)[:, None, None] * (h * w + 1)  # each image's first row
        self.y = torch.arange(h, device=feature0.device, dtype=torch.float32)[:, None]
        self.x = torch.arange(w, device=feature0.device, dtype=torch.float32)[None]

    def __call__(self, flow: torch.Tensor) -> torch.Tensor:
        """`[B, (2R+1)^2, H, W]` float32 correlation at the flow `[B, 2, H, W]`."""
        b, c, h, w = self.shape
        k = 2 * self.radius + 2
        x, y = (self.x + flow[:, 0]).reshape(b, -1), (self.y + flow[:, 1]).reshape(b, -1)
        x0, y0 = x.floor(), y.floor()
        wx, wy = (x - x0)[..., None, None], (y - y0)[..., None, None]
        gx = x0.long()[..., None, None] + self.offsets  # [B, N, 1, k]
        gy = y0.long()[..., None, None] + self.offsets[:, None]  # [B, N, k, 1]
        inside = (gx >= 0) & (gx < w) & (gy >= 0) & (gy < h)
        index = (torch.where(inside, gy * w + gx, h * w) + self.base).reshape(b * h * w, k * k)
        dots = torch.empty((b * h * w, 1, k * k), device=flow.device, dtype=torch.float32)
        step = max(1, _CORR_GATHER // (k * k * c * self.table.element_size()))
        for start in range(0, b * h * w, step):
            rows = self.table.index_select(0, index[start : start + step].reshape(-1)).view(-1, k * k, c)
            torch.bmm(
                self.query[start : start + step],
                rows.transpose(1, 2),
                out_dtype=torch.float32,
                out=dots[start : start + step],
            )
        dots = dots.view(b, h * w, k, k)
        corr = (1 - wy) * ((1 - wx) * dots[:, :, :-1, :-1] + wx * dots[:, :, :-1, 1:]) + wy * (
            (1 - wx) * dots[:, :, 1:, :-1] + wx * dots[:, :, 1:, 1:]
        )
        return (corr.reshape(b, h, w, -1) / c**0.5).permute(0, 3, 1, 2)  # channels-last, as the refinement block runs


def _flow_correlation(
    feature0: torch.Tensor, feature1: torch.Tensor, radius: int
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The refinement's correlation at the flow (kernels): `raft_flow`'s on-the-fly window on integrated GPUs.

    `_FlowCorrelation` gathers each pixel's 10 x 10 feature rows, about 25 KB a pixel written and read again: on a
    Jetson Orin (shared LPDDR5) one refinement at 1080p took 255 ms, `corr_tile_c128_r4_l1` (8 x 4 pixels a block as
    one tensor-core GEMM over their shared window, fp32 sums, fp16 output) 57 ms; max difference 1.8e-3 on
    correlations up to 4.8 (fp16 rounding). The kernel's window is x-offset-major: transposed to GMFlow's y-major one.
    Discrete GPUs keep the L2-sized gather chunks (not measured there).
    """
    dev = feature0.device
    if radius == 4 and feature0.shape[1] == 128 and torch.cuda.get_device_properties(dev).is_integrated:  # noqa: PLR2004 - the kernel's fixed radius and channels
        lookup = raft_flow.single_level_lookup(raft_flow.load(dev), feature0, feature1)
        order = torch.arange(81, device=dev).view(9, 9).t().reshape(-1)

        def correlate(flow: torch.Tensor) -> torch.Tensor:
            return lookup(flow).permute(0, 2, 3, 1)[..., order].permute(0, 3, 1, 2)  # channels-last

        return correlate
    return _FlowCorrelation(feature0, feature1, radius)


def _propagate_strips(
    attn: SelfAttnPropagation, feature: torch.Tensor, flow: torch.Tensor, radius: int
) -> torch.Tensor:
    """Keep only a few rows of the 3x3 feature and flow windows live; `gmflow.local_propagate` keeps none."""
    batch, channels, height, width = feature.shape
    side = 2 * radius + 1
    window = side**2
    row_bytes = batch * channels * width * window * feature.element_size()
    rows = max(1, _PROPAGATION_BYTES // row_bytes - 2 * radius)
    tokens = feature.flatten(2).transpose(1, 2)
    query = attn.q_proj(tokens).view(batch, height, width, channels)
    if (out := gmflow.local_propagate(query, attn.k_proj(tokens).view_as(query), flow, radius)) is not None:
        return out  # one pass, no unfolded windows (older builds: below)
    if rows >= height:
        return attn(feature, flow, local_window_attn=True, local_window_radius=radius)
    key = attn.k_proj(tokens).transpose(1, 2).view(batch, channels, height, width)
    out = torch.empty_like(flow, memory_format=torch.contiguous_format)
    for start in range(0, height, rows):
        end = min(start + rows, height)
        lo, hi = max(start - radius, 0), min(end + radius, height)
        keep = slice(start - lo, end - lo)
        q_part = query[:, start:end].reshape(-1, 1, channels)
        keys = F.unfold(key[..., lo:hi, :], (side, side), padding=radius)
        keys = keys.view(batch, channels, window, hi - lo, width)[:, :, :, keep]
        keys = keys.permute(0, 3, 4, 1, 2).reshape(-1, channels, window)
        probs = (torch.bmm(q_part, keys) / channels**0.5).softmax(-1)
        del keys, q_part
        values = F.unfold(flow[..., lo:hi, :], (side, side), padding=radius)
        values = values.view(batch, 2, window, hi - lo, width)[:, :, :, keep]
        values = values.permute(0, 3, 4, 2, 1).reshape(-1, window, 2)
        stripe = torch.bmm(probs, values).view(batch, end - start, width, 2)
        out[:, :, start:end].copy_(stripe.permute(0, 3, 1, 2))
    return out


def forward(  # noqa: PLR0913 - network, image pair and its per-scale inference pipeline
    net: UniMatch, image1: torch.Tensor, image2: torch.Tensor, params: Params, *, fp16: bool, fused: bool = False
) -> torch.Tensor:
    """Flow `[B, 2, H, W]` of an ImageNet-normalised pair (H, W multiples of the card's padding)."""
    with torch.autocast(image1.device.type, torch.float16) if fp16 else contextlib.nullcontext():
        features1, features2 = net.extract_feature(image1, image2)
    return _decode(net, features1, features2, params, fp16=fp16, fused=fused)


def _decode(  # noqa: PLR0913, PLR0915 - original per-scale decoder
    net: UniMatch,
    features1: list[torch.Tensor],
    features2: list[torch.Tensor],
    params: Params,
    *,
    fp16: bool,
    fused: bool,
) -> torch.Tensor:
    attention = functools.partial(_chunked, fused_expectation=params.scales == 1) if fused else attend
    upsample = flow_upsample.convex if fused else upsample_flow_with_mask
    amp = torch.autocast(features1[0].device.type, torch.float16) if fp16 else contextlib.nullcontext()
    flow = raw1 = raw2 = feature1 = features1[0].new_zeros((), dtype=torch.float32)  # set per scale
    for index, (splits, corr_radius, prop_radius) in enumerate(SCALES[params.scales]):
        feature1, feature2 = features1[index].float(), features2[index].float()
        if params.refine and not fused:
            raw1, raw2 = feature1, feature2
        if index > 0:
            flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2
            feature2 = flow_warp(feature2, flow)
        pos = window_grid(feature1, splits)
        feature1, feature2 = add_window_grid(feature1, pos), add_window_grid(feature2, pos)
        del pos
        with amp:
            feature1, feature2 = net.transformer(feature1, feature2, attn_type="swin", attn_num_splits=splits)
        feature1, feature2 = to_float32(feature1), to_float32(feature2)  # matching: float32 also in the MLX twin
        b, _, h, w = feature1.shape
        tokens1 = feature1.flatten(2).transpose(1, 2)  # [B, H*W, C]
        if corr_radius == -1:  # global matching: the expected position of the match
            grid = coords_grid(b, h, w, device=feature1.device)
            match = attention(tokens1, feature2.flatten(2).transpose(1, 2), grid.flatten(2).transpose(1, 2))
            predicted = match.transpose(1, 2).reshape(b, 2, h, w) - grid
        else:  # kernels: one warp per pixel, no sampled features (Orin scale2 994x1482: 293 ms of grid_sample)
            local = gmflow.local_softmax(feature1, feature2, corr_radius) if fused else None
            predicted = local_correlation_softmax(feature1, feature2, corr_radius)[0] if local is None else local
        del feature2
        flow = flow + predicted if index > 0 else predicted
        attn = net.feature_flow_attn
        if prop_radius > 0:
            flow = (
                _propagate_strips(attn, feature1, flow, prop_radius)
                if fused
                else attn(feature1, flow, local_window_attn=True, local_window_radius=prop_radius)
            )
        else:  # global propagation; upstream projects the key from the projected query (its own note)
            query = attn.q_proj(tokens1)
            flow = (
                attention(query, attn.k_proj(query), flow.flatten(2).transpose(1, 2))
                .transpose(1, 2)
                .reshape(b, 2, h, w)
            )
            del query
        del tokens1
    if not params.refine:
        with amp:
            mask = net.upsampler(torch.cat((flow, feature1), dim=1))
        return upsample(flow, mask.float(), upsample_factor=net.upsample_factor)
    with amp:
        hidden, context = torch.chunk(net.refine_proj(feature1), chunks=2, dim=1)
        hidden, context = torch.tanh(hidden), torch.relu(context)
    mask = flow
    if fused:  # the CNN's own features (fp16 under autocast), not the float32 copies; a channels-last refinement block
        last = len(SCALES[params.scales]) - 1
        correlate = _flow_correlation(features1[last], features2[last], REFINE_RADIUS)
        hidden, context = (x.contiguous(memory_format=torch.channels_last) for x in (hidden, context))
    else:
        correlate = lambda f: local_correlation_with_flow(  # noqa: E731
            to_float32(raw1), to_float32(raw2), flow=f, local_radius=REFINE_RADIUS
        )
    for step in range(params.refine):
        correlation = correlate(flow)
        with amp:
            _, up_mask, residual = net.refine(
                hidden,
                context,
                correlation,
                flow,
                upsample=step + 1 == params.refine,
            )
        if up_mask is not None:
            mask = up_mask
        flow = flow + residual.float()
    return upsample(flow, mask.float(), upsample_factor=net.upsample_factor)


class Portable(TunablePairGraph, Runner):
    """Plain PyTorch; see the module docstring for what runs in fp16 on CUDA."""

    dtypes = ("float32", "float16")
    fused_upsample = False
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        p = ctx.params
        if p.scales not in SCALES or p.refine < 0:
            msg = f"{ctx.variant.ref}: card scales must be 1 or 2 and refine >= 0, not {p.scales!r}, {p.refine!r}"
            raise ValueError(msg)
        self.net = UniMatch(num_scales=p.scales, upsample_factor=8 // p.scales, reg_refine=p.refine > 0, task="flow")
        sd = ctx.state_dict(key="model")
        check_fits(self.net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
        self.net.load_state_dict(sd)
        self.net.eval().to(ctx.device)
        self.fp16 = ctx.dtype == "float16"

    def _flow(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        return forward(self.net, image1, image2, self.ctx.params, fp16=self.fp16, fused=self.fused_upsample)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        return {"flow": self._flow(image1, image2)}

    def module(self) -> torch.nn.Module:
        """The network; returns the flow."""
        params, fp16 = self.ctx.params, self.fp16
        return Forward(self.net, lambda net, image1, image2: forward(net, image1, image2, params, fp16=fp16))


_GRAPH_PIXELS = 262_144  # fixed: batch x padded H x W; launch-bound up to 384x512 (1.14x), 544x960 gains under 2 %
_GRAPHS = 2  # fixed: graph cache policy


@functools.lru_cache(maxsize=8)
def _window_orders(
    h: int, w: int, splits: int, device: torch.device
) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[int, int, int], ...]]:
    """`windows.window_orders` as index tensors on `device`."""
    orders, groups = window_orders(h, w, splits)
    return tuple(torch.from_numpy(t.astype("int64")).to(device) for t in orders), groups


def _window_layer(
    layer: Any,  # noqa: ANN401 - a vendored TransformerLayer
    source: torch.Tensor,
    inputs: tuple[torch.Tensor, torch.Tensor],
    windows: int,
    groups: tuple[tuple[int, int, int], ...] | None,
) -> torch.Tensor:
    """Upstream `TransformerLayer.forward` (swin, one head) on tokens already in its window or region order.

    `inputs` are the source and target already in the projections' autocast dtype: autocast would cast the float32
    tokens again for each of the three projections. With `groups` (a shifted layer, `_window_orders`) each group of
    equal regions is one attention batch.
    """
    b, n, c = source.shape
    packed = getattr(layer, "packed_weight", None)
    if packed is None:
        q, k, v = layer.q_proj(inputs[0]), layer.k_proj(inputs[1]), layer.v_proj(inputs[1])
    elif layer.no_ffn:
        q, k, v = F.linear(inputs[0], packed).chunk(3, dim=-1)
    else:
        q = layer.q_proj(inputs[0])
        k, v = F.linear(inputs[1], packed).chunk(2, dim=-1)
    if groups is None:
        # Keep the strided views of the packed projections. SDPA needs only the channels contiguous.
        q, k, v = (x.view(b * windows, 1, n // windows, c) for x in (q, k, v))
        message = F.scaled_dot_product_attention(q, k, v).squeeze(1)
    else:
        if c % 8:
            v = F.pad(v, (0, -c % 8))
        message = q.new_empty((b, n, c))
        for start, count, size in groups:
            part = slice(start, start + count * size)
            qa, ka, va = (x[:, part].unflatten(1, (count, size)) for x in (q, k, v))
            message[:, part].unflatten(1, (count, size)).copy_(F.scaled_dot_product_attention(qa, ka, va)[..., :c])
    del q, k, v
    message = layer.merge(message.view(b, n, c))
    if layer.no_ffn:
        if (
            message.dtype == torch.float16
            and gmflow.add_layer_norm(source, message, layer.norm1, out := torch.empty_like(source)) is not None
        ):
            return out
        return source + layer.norm1(message)
    if message.dtype != torch.float16:  # a float32 run: upstream's float32 branch
        return layer._add_feed_forward(source, layer.norm1(message))  # noqa: SLF001 - upstream's inference branch
    return _feed_forward(layer, source, inputs[0], message)


def _feed_forward(
    layer: Any,  # noqa: ANN401 - a vendored TransformerLayer
    source: torch.Tensor,
    low: torch.Tensor,
    message: torch.Tensor,
) -> torch.Tensor:
    """The cross-attention MLP with a fused first projection and GELU.

    Autocast's `norm1` writes float32 that the concatenation keeps and the MLP's first projection casts back to fp16:
    `fastbb.ln_lastdim` (fp32 statistics) writes the fp16 values directly and the MLP takes `cat(low, norm1)` with
    `low` the fp16 source the projections already read. Orin 1080p: 352 ms of float32 LayerNorms over 84 calls,
    a third of them this one. `norm2` and the float32 residual add stay float32 as upstream's, in one pass
    (`gmflow.add_layer_norm`: no cast, LayerNorm and add over float32 copies).
    """
    norm = layer.norm1
    message = fastbb.ln_lastdim(message.contiguous(), norm.weight, norm.bias, norm.eps, bias_free=False)
    step = max(128, (2**25 // (source.shape[0] * layer.mlp[0].out_features)) // 128 * 128)
    result = torch.empty_like(source)
    gemm = vit_gemm.load(source.device)
    for start in range(0, source.shape[1], step):
        part = slice(start, min(start + step, source.shape[1]))
        # Fuse the 256 -> 1024 projection with its exact GELU. The tensor cores accumulate in
        # fp16 here. Keep the second projection and the float32 residual normalization unchanged.
        hidden = gemm.gemm(torch.cat((low[:, part], message[:, part]), dim=-1), layer.mlp[0].weight, gelu=True)
        update = layer.mlp[2](hidden)
        del hidden
        if gmflow.add_layer_norm(source[:, part], update, layer.norm2, result[:, part]) is None:  # older builds
            torch.add(source[:, part], layer.norm2(update), out=result[:, part])
        del update
    return result


def _window_transformer(
    self: FeatureTransformer,
    feature0: torch.Tensor,
    feature1: torch.Tensor,
    attn_type: str = "swin",
    attn_num_splits: int | None = None,
    **kwargs: object,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream `FeatureTransformer.forward` for 2-D Swin attention with the tokens kept in window order.

    Upstream rolls q, k and v of every shifted layer, splits all three into windows and merges and rolls the output
    back (eight copies per shifted layer). Every other op of a layer is per token, so here the tokens of both images
    are gathered into the next layer's window order once per layer. A shifted layer's windows are cut into the
    regions upstream's mask leaves (`_window_orders`), each attending without a mask.
    """
    if attn_type != "swin" or attn_num_splits is None or attn_num_splits <= 1 or torch.is_grad_enabled():
        msg = "the window-order GMFlow transformer is inference-only 2-D swin with splits > 1"
        raise RuntimeError(msg)
    del kwargs
    b, c, h, w = feature0.shape
    windows = attn_num_splits**2
    orders, groups = _window_orders(h, w, attn_num_splits, feature0.device)
    retain_for_cuda_graph(*orders)
    to_plain, plain_to_shifted, shifted_to_plain, shifted_back, plain_back = orders
    autocast = torch.is_autocast_enabled(feature0.device.type)
    dtype = torch.get_autocast_dtype(feature0.device.type) if autocast else feature0.dtype
    tokens = torch.cat((feature0, feature1)).flatten(-2).transpose(1, 2).index_select(1, to_plain)  # [2B, HW, C]
    shifted = False
    for i, layer in enumerate(self.layers):
        if (i % 2 == 1) != shifted:
            tokens = tokens.index_select(1, shifted_to_plain if shifted else plain_to_shifted)
            shifted = not shifted
        layer_groups = groups if shifted else None
        low = tokens.to(dtype)
        other = torch.cat(low.chunk(2)[::-1])  # the cross-attention target: the other image before this block
        tokens = _window_layer(layer.self_attn, tokens, (low, low), windows, layer_groups)
        tokens = _window_layer(layer.cross_attn_ffn, tokens, (tokens.to(dtype), other), windows, layer_groups)
    tokens = tokens.index_select(1, shifted_back if shifted else plain_back)
    feature0, feature1 = tokens.view(2 * b, h, w, c).permute(0, 3, 1, 2).contiguous().chunk(2)
    return feature0, feature1


def _refine_forward(self: BasicUpdateBlock, net, inp, corr, flow, *, upsample=True):  # noqa: ANN001, ANN202, PLR0913 - upstream's names
    """Upstream `BasicUpdateBlock.forward`, channels-last, with the GRU input cast to the autocast dtype once.

    The motion features end in the float32 flow, so upstream's `[context, motion]` concatenation is float32 and each of
    the GRU's six convolutions (and its concatenations with the fp16 hidden state) re-casts all 256 channels. Every
    consumer casts it to the autocast dtype, so casting it once gives the same values.

    The block's convolutions run channels-last (Kernels moves its weights; the hidden state, context and correlation
    come channels-last): cuDNN's fp16 kernels are NHWC, so NCHW tensors were converted on every convolution.
    """
    flow = flow.contiguous(memory_format=torch.channels_last)
    motion = self.encoder(flow, corr)
    if net.dtype == torch.float16 and _fused_gru(self.gru):  # the GRU input cast into its buffer (exact: autocast)
        c, ci = net.shape[1], inp.shape[1]
        size = (net.shape[0], c + ci + motion.shape[1], *net.shape[2:])
        hx = torch.empty(size, dtype=torch.float16, device=net.device, memory_format=CL)
        hx[:, c : c + ci] = inp
        hx[:, c + ci :] = motion
        net = _gru_hx(self.gru, net.contiguous(memory_format=CL), hx)
    else:
        inp = torch.cat([inp, motion], dim=1)
        if torch.is_autocast_enabled(inp.device.type):
            inp = inp.to(torch.get_autocast_dtype(inp.device.type))
        net = self.gru(net, inp)
    delta_flow = self.flow_head(net)
    mask = self.mask(net) if self.mask is not None and upsample else None
    return net, mask, delta_flow


def _half_conv(conv: torch.nn.Conv2d) -> tuple[torch.Tensor, torch.Tensor]:
    """`conv`'s fp16 weight and bias as autocast casts them on every call, cast once."""
    cached = conv.__dict__.get("_half")
    if cached is None:
        cached = conv.__dict__["_half"] = (
            conv.weight.detach().half().contiguous(memory_format=CL),
            cast("torch.Tensor", conv.bias).detach().half(),
        )
    return cached


def _gru_forward(self: Any, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a torch module, typed dynamically
    """Upstream `SepConvGRU.forward` under fp16 autocast on one `[h | x]` buffer, its gate math in `gmflow`'s kernels.

    Upstream concatenates `[h, x]` and `[r h, x]` (384 channels) four times and runs the sigmoids, products and the
    blend as separate fp16 passes; here `x` is written once, the convs run without their bias (cuDNN adds it as a
    separate pass) and `gru_zr` / `gru_q` add it and do the gate math with upstream's fp16 roundings.
    """
    c = h.shape[1]
    hx = torch.empty((h.shape[0], c + x.shape[1], *h.shape[2:]), dtype=torch.float16, device=h.device, memory_format=CL)
    hx[:, c:] = x
    return _gru_hx(self, h, hx)


def _gru_hx(self: Any, h: torch.Tensor, hx: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a torch module, typed dynamically
    """`_gru_forward` on its `[h | x]` buffer with `x` already in place."""
    hx[:, : h.shape[1]] = h
    gates = ((self.convz1, self.convr1, self.convq1), (self.convz2, self.convr2, self.convq2))
    with torch.autocast(h.device.type, enabled=False):
        for step, (cz, cr, cq) in enumerate(gates):
            (wz, bz), (wr, br), (wq, bq) = _half_conv(cz), _half_conv(cr), _half_conv(cq)
            z = gmflow.gru_zr(cz._conv_forward(hx, wz, None), cr._conv_forward(hx, wr, None), bz, br, h, hx)  # noqa: SLF001 - torch's padding handling
            h = gmflow.gru_q(cq._conv_forward(hx, wq, None), bq, z, h, hx if step == 0 else None)  # noqa: SLF001 - as above
    return h


def _fused_gru(gru: Any) -> bool:  # noqa: ANN401 - a torch module, typed dynamically
    """Whether `_gru_forward` runs `gru`'s next call: fp16 autocast and a build with the kernels (older: upstream's)."""
    return gru.convz1.weight.is_cuda and torch.is_autocast_enabled("cuda") and gmflow.has_gru(gru.convz1.weight.device)


def _encoder_forward(self: Any, x: torch.Tensor) -> list[torch.Tensor]:  # noqa: ANN401 - a torch module, typed dynamically
    """`CNNEncoder.forward` in fp16 channels-last, the stem ReLU inside its instance-norm pass (autocast's dtypes)."""
    x = instance_norm(self.norm1, self.conv1(x.half().contiguous(memory_format=CL)), RELU, inplace=True)
    x = self.conv2(self.layer3(self.layer2(self.layer1(x))))
    return [x] if self.num_branch == 1 else self.trident_conv([x] * self.num_branch)


def _fuse_encoder(encoder: Any) -> None:  # noqa: ANN401 - a torch module, typed dynamically
    """Run the CNN's instance norms with their ReLUs and residual adds on the `fastbb` kernels (fp16, in place)."""
    blocks = [m for m in encoder.modules() if type(m).__name__ == "ResidualBlock"]
    if encoder.return_all_scales or not all(is_in_resblock(b) for b in blocks):
        return
    for block in blocks:
        override(block, resblock_forward)
    override(encoder, _encoder_forward)
    encoder.to(memory_format=CL)


def _encode_pair(
    net: UniMatch, first: torch.Tensor, second: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Cast both images directly into the encoder batch, preserving the original pyramid order."""
    batch = first.shape[0]
    # The first convolution takes channels-last FP16. A float32 cat would stay live throughout
    # the encoder and cost another 24 MiB at 1080p, even after the autocast conversion.
    images = torch.empty((2 * batch, *first.shape[1:]), dtype=torch.float16, device=first.device, memory_format=CL)
    images[:batch].copy_(first)
    images[batch:].copy_(second)
    levels = net.backbone(images)
    return [level[:batch] for level in reversed(levels)], [level[batch:] for level in reversed(levels)]


def _prepare_half(net: UniMatch) -> None:
    """Store autocast weights once. The propagation projections still read and write float32."""
    override(net, _encode_pair, "extract_feature")
    half_weights(net.backbone, channels_last=False)
    half_weights(net.transformer, channels_last=False)
    if net.reg_refine:
        half_weights(net.refine_proj, channels_last=False)
        half_weights(net.refine, channels_last=False)
    else:
        half_weights(net.upsampler, channels_last=False)
    for layer in net.transformer.modules():
        # Self-attention projects the same tokens three times. Cross-attention reads its query
        # from the updated image and only the key and value share their input.
        if isinstance(layer, TransformerLayer):
            projections = [layer.k_proj, layer.v_proj]
            if layer.no_ffn:
                projections.insert(0, layer.q_proj)
            weight = torch.cat([proj.weight.detach() for proj in projections])
            layer.register_buffer("packed_weight", weight, persistent=False)


class Kernels(Portable):
    """Use explicit attention heads for fused SDPA, chunked GEMMs for global matching and fuse the convex upsampling.

    A repeated input shape up to `_GRAPH_PIXELS` replays a CUDA graph (`fastforks.shared.cuda_graphs`): the eager
    pass is launch-bound there.
    """

    module = Runner.module
    fused_upsample = True

    def __init__(self, ctx: Context) -> None:
        """Select the CUDA attention layout for this model instance."""
        super().__init__(ctx)
        gmflow.load(ctx.device)
        for layer in self.net.transformer.modules():
            if isinstance(layer, TransformerLayer):
                layer.window_options = {"attention": _headed}
                if not self.fp16 and not layer.no_ffn:
                    # Only GELU reads the first projection. Reuse its large token buffer for the second projection.
                    layer.mlp[1] = InplaceGELU().eval()
        override(self.net.transformer, _window_transformer)
        if self.fp16:
            vit_gemm.load(ctx.device)
            _prepare_half(self.net)
            _fuse_encoder(self.net.backbone)
        if ctx.params.refine:
            self.net.refine.to(memory_format=torch.channels_last)
            override(self.net.refine, _refine_forward)
        self._graphs = SmallShapeGraphs(
            super()._flow, pixels=_GRAPH_PIXELS, graphs=_GRAPHS, enabled=ctx.params.cuda_graphs
        )

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Use the kernels runner's own capture policy."""
        return {"flow": self._graphs(image1, image2)}

    def adjacent(self, frames: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """Only the multi-scale backbone is independent of the other frame."""

        def encode(a: torch.Tensor, b: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
            with torch.autocast(a.device.type, torch.float16, enabled=self.fp16):
                return self.net.extract_feature(a, b)

        for first, second in encoded_pairs(frames, encode):
            yield _decode(self.net, first, second, self.ctx.params, fp16=self.fp16, fused=True)[0]
            del first, second

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self._graphs.release()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, attrs=())}
