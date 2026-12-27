"""Metric3D v2 runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `hubconf.py` (`__main__`, `metric3d_vit_large`, config `vit.raft5.large`): keep-ratio bilinear
resize into 616 x 1064, ImageNet normalisation, padding with the mean (zero after normalisation), the network (ViT-L
DINOv2 with 4 register tokens, then the RAFT depth / normal decoder, 8 GRU iterations), crop and bilinear upsampling
to the input size. The network predicts depth for a canonical camera with a 1000 px focal length; given intrinsics
rescale it by `fx * s / 1000` (`s` the resize factor), without them the canonical camera is assumed (scale 1).
Depth is clamped to [0, 300] as upstream; normals (camera frame) are re-normalised after the upsampling.
"""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.half import half_weights, pure_half
from fastforks._core.patch import override
from fastforks._core.tracing import in_onnx_export
from fastforks.depth._runner import Forward, NoParams, Runner, scale
from fastforks.kernels import cudnn_hacc, dpt_fused
from fastforks.kernels.flash_hacc import Flash64
from fastforks.shared import cnn_kernels, mlx_wrap
from fastforks.shared.cnn_kernels import igev
from fastforks.shared.depth_anything_v2.fast_vit import FastViT

from .net.raft_depth_normal_dpt5 import (
    ConvGRU,
    LayerNorm2d,
    RAFTDepthNormalDPT5,
    Readout,
    Token2Feature,
    norm_normalize,
)
from .net.vit_dino_reg import Attention, Mlp, vit_large_reg
from .params import CANONICAL_FOCAL, MAX_DEPTH, geometry

if TYPE_CHECKING:
    from fastforks.depth._runner import Context

    class _GRU(ConvGRU):
        """A ConvGRU after `_merge_gate_convs`."""

        convzr: nn.Conv2d


BINS = 256  # fixed: decoder num_depth_regressor_anchor


def _config() -> types.SimpleNamespace:
    """The decoder part of the released config (`vit.raft5.large` on `dino_vit_large_reg.dpt_raft`)."""
    head = types.SimpleNamespace(
        in_channels=[1024] * 4,
        use_cls_token=True,
        feature_channels=[256, 512, 1024, 1024],
        decoder_channels=[128, 256, 512, 1024, 1024],
        up_scale=7,
        hidden_channels=[128] * 4,
        n_gru_layers=3,
        n_downsample=2,
        iters=8,
        slow_fast_gru=True,
        num_register_tokens=4,
    )
    return types.SimpleNamespace(
        model=types.SimpleNamespace(decode_head=head),
        data_basic=types.SimpleNamespace(depth_normalize=(0.1, 200)),
    )


class _Metric3D(nn.Module):
    """Upstream `DensePredModel` (`encoder` + `decoder`), the `depth_model` of the checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = vit_large_reg(checkpoint=None, out_channels=[1024] * 4, drop_path_rate=0.0)
        self.decoder = RAFTDepthNormalDPT5(_config())

    def forward(self, x: torch.Tensor, *, final_only: bool = False) -> dict[str, torch.Tensor]:
        return self.decoder(self.encoder(x), final_only=final_only)


def _eager_cuda(x: torch.Tensor) -> bool:
    return x.is_cuda and not (
        torch.compiler.is_compiling() or torch.jit.is_tracing() or in_onnx_export() or torch.is_grad_enabled()
    )


def _inference_gru(
    gru: _GRU, hidden: torch.Tensor, cz: torch.Tensor, cr: torch.Tensor, cq: torch.Tensor, *inputs: torch.Tensor
) -> torch.Tensor:
    """Reuse the input channel buffer after the merged update + reset convolution (`_merge_gate_convs`)."""
    if not _eager_cuda(hidden):
        return ConvGRU.forward(gru, hidden, cz, cr, cq, *inputs)
    parts = (hidden, *inputs)  # channels-last buffer filled slice by slice: one layout copy, not one per conv
    shape = (hidden.shape[0], sum(p.shape[1] for p in parts), *hidden.shape[2:])
    packed = torch.empty(shape, dtype=hidden.dtype, device=hidden.device, memory_format=torch.channels_last)
    start = 0
    for part in parts:
        packed[:, start : start + part.shape[1]].copy_(part)
        start += part.shape[1]
    hc = hidden.shape[1]
    gates = gru.convzr(packed)
    update = torch.sigmoid(gates[:, :hc] + cz)
    reset = torch.sigmoid(gates[:, hc:] + cr)
    del gates
    torch.mul(reset, hidden, out=packed[:, :hc])
    del reset
    candidate = torch.tanh(gru.convq(packed) + cq)
    del packed
    if update.dtype == hidden.dtype == candidate.dtype:
        return torch.lerp(hidden, candidate, update)  # (1 - z) h + z q in one pass
    return (1 - update) * hidden + update * candidate


def _merge_gate_convs(decoder: nn.Module, *, channels_last: bool) -> None:
    """Give each ConvGRU one conv for its update and reset gates (same input: one pass over it, one launch).

    Call after the weights' dtype is final. `convz` / `convr` keep their weights as views of the merged ones (no
    second copy) for the non-eager path; `channels_last` must match the layout the convs run in.
    """
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    for gru in decoder.modules():
        if isinstance(gru, ConvGRU):
            z, r = gru.convz, gru.convr
            w = z.weight
            merged = nn.Conv2d(
                z.in_channels,
                2 * z.out_channels,
                cast("tuple[int, int]", z.kernel_size),
                padding=cast("tuple[int, int]", z.padding),
                device=w.device,
                dtype=w.dtype,
            )
            zb, rb, mb = (cast("torch.Tensor", c.bias) for c in (z, r, merged))  # biased convs
            merged.weight.data = torch.cat([z.weight.data, r.weight.data]).contiguous(memory_format=fmt)
            mb.data = torch.cat([zb.data, rb.data])
            z.weight.data, r.weight.data = merged.weight.data.split(z.out_channels)
            zb.data, rb.data = mb.data.split(z.out_channels)
            gru.convzr = merged


def _project_fine_features(readout: Token2Feature, tokens: list[torch.Tensor]) -> torch.Tensor:
    """Project on the token grid before nearest-neighbor replication."""
    if not _eager_cuda(tokens[0]):
        return Token2Feature.forward(readout, tokens)
    features = readout.readoper(tokens).permute(0, 3, 1, 2).contiguous()
    projected = readout.sample(features.float())
    return F.interpolate(projected, scale_factor=readout.scale_factor, mode="nearest")


def _upsample_fields(dec: RAFTDepthNormalDPT5, flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply the same convex upsampling weights independently to each output field."""
    if not _eager_cuda(flow):
        return RAFTDepthNormalDPT5.upsample_flow(dec, flow, mask)
    batch, fields, height, width = flow.shape
    factor = 2**dec.n_downsample
    weights = mask.view(batch, 1, 9, factor, factor, height, width).softmax(dim=2)
    neighbors = F.unfold(flow, (3, 3), padding=1).view(batch, fields, 9, 1, 1, height, width)
    out = flow.new_empty((batch, fields, factor * height, factor * width))
    for field in range(fields):
        section = slice(field, field + 1)
        value = (weights * neighbors[:, section]).sum(dim=2)
        out[:, section].copy_(value.permute(0, 1, 4, 2, 5, 3).reshape(batch, 1, factor * height, factor * width))
        del value
    return out


def _net(ctx: Context) -> _Metric3D:
    with torch.device(ctx.device):  # random init on the target device (fast on CUDA), then the checkpoint
        net = _Metric3D()
    state = ctx.state_dict(key="model_state_dict", strip="depth_model.")
    load_strict(net, state, f"{ctx.variant.ref} checkpoint", not_in_checkpoint=("encoder.mask_token",))
    net.encoder.mask_token.data.zero_()  # not in the checkpoint; upstream: zeros, only used in training
    net.decoder.register_depth_expectation_anchor(BINS, 1)  # broadcasts over the batch
    if ctx.device.type == "cuda":
        for module in net.decoder.update_block.modules():
            if isinstance(module, ConvGRU):
                override(module, _inference_gru)
        if ctx.dtype == "float16":
            override(net.decoder.token2feature.read_0, _project_fine_features)
            override(net.decoder, _upsample_fields, "upsample_flow")
    return net.eval()


def _prepare(ctx: Context, image: torch.Tensor) -> tuple[torch.Tensor, float, tuple[int, int, int, int]]:
    s, size, pad = geometry(*image.shape[-2:])
    x = F.interpolate(scale(image, ctx.io), size=size, mode="bilinear", align_corners=False)
    return F.pad(x, (pad[2], pad[3], pad[0], pad[1]), value=0.0), s, pad


def _restore(
    image: torch.Tensor, intrinsics: torch.Tensor | None, s: float, pad: tuple[int, int, int, int], maps: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Network-size depth, confidence, normal (`[B, 1 + 1 + 3, 616, 1064]`) -> outputs at the input size."""
    m = maps.float()
    m = m[:, :, pad[0] : m.shape[2] - pad[1], pad[2] : m.shape[3] - pad[3]]
    m = F.interpolate(m, image.shape[-2:], mode="bilinear", align_corners=False)
    d = m[:, 0]
    if intrinsics is not None:
        d = d * (intrinsics[:, 0, 0].float() * s / CANONICAL_FOCAL)[:, None, None]
    n = m[:, 2:]
    n = n / n.norm(dim=1, keepdim=True)
    return {"depth": d.clamp(0.0, MAX_DEPTH), "normals": n.permute(0, 2, 3, 1), "confidence": m[:, 1]}


def _sdpa_forward(self: Any, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:  # noqa: ANN401 - the vendored Attention
    """Upstream `Attention.forward` (eval, no bias) with fused scaled-dot-product attention."""
    if attn_bias is not None:
        msg = "attention bias is a training-only path"
        raise ValueError(msg)
    b, n, c = x.shape
    qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2]).transpose(1, 2).reshape(b, n, c)
    return self.proj(x)


class Portable(Runner):
    """The vendored network with fused SDPA attention: float32, or on CUDA a fp16 ViT and an autocast decoder."""

    intrinsics = "optional"
    assumed_camera = "the canonical camera (focal length 1000 px at the network input)"
    dtypes = ("float32", "float16")
    batch = None
    Params = NoParams

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        for m in self.net.encoder.modules():
            if isinstance(m, Attention):
                override(m, _sdpa_forward)
        self.half = ctx.dtype == "float16"
        if self.half:  # the ViT in plain fp16, the decoder under autocast with fp16 weights (identical to fp32 weights)
            pure_half(self.net.encoder, channels_last=False)
            half_weights(self.net.decoder)
        if ctx.device.type == "cuda":
            _merge_gate_convs(self.net.decoder, channels_last=self.half)

    def _run(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:
        x, s, pad = _prepare(self.ctx, image)
        final_only = x.is_cuda and not (
            torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.jit.is_tracing()
        )
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=self.half):
            o = self.net(x, final_only=final_only)
        maps = torch.cat([o["prediction"], o["confidence"], o["prediction_normal"][:, :3]], 1)
        return _restore(image, intrinsics, s, pad, maps)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Metric depth, normals and confidence of a batch."""
        return self._run(image, intrinsics)

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> depth `[B, H, W]` (canonical camera)."""
        return Forward(self.net, lambda _net, image: self._run(image, None)["depth"])


class _ViT(FastViT):
    """The shared fast ViT on Metric3D's vendored DINOv2-reg (its own `Mlp` / `Attention` classes, same maths)."""

    def __init__(self, vit: Any, fused: dpt_fused.DptFused) -> None:  # noqa: ANN401 - the vendored ViT
        """As `FastViT.__init__`, with the structure check against the vendored classes."""
        blocks = [b for chunk in vit.blocks for b in chunk if not isinstance(b, nn.Identity)]
        for b in blocks:
            mlp = b.mlp
            ok = isinstance(mlp, Mlp) and isinstance(mlp.act, nn.GELU) and mlp.act.approximate == "none"
            if not ok or b.tuning_mode is not None or b.attn.num_heads * 64 != vit.embed_dim:
                msg = "fast ViT: unexpected Metric3D block structure"
                raise ValueError(msg)
        self.blocks = blocks
        self.cache_pos = True
        self.pos_fp32 = vit.pos_embed.detach().float().clone()
        self.vit = vit.half().eval()
        self.attn = Flash64()
        self._pos = {}
        self.fused, self._scales = fused, {}
        self.swiglu = None

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Normed final tokens (cls, registers, patches), fp16: upstream `forward_features` (`multi_output` off)."""
        with torch.autocast("cuda", enabled=False):
            t = self.tokens(x)
            for blk in self.blocks:
                t = self.block(blk, t)
            return self.vit.norm(t)


_FLOW = 6  # fixed: the channels of the decoder state (depth, confidence, normal and its confidence)


def _prepare_grus(ub: Any) -> None:  # noqa: ANN401 - the vendored BasicMultiUpdateBlock
    """The ConvGRUs of the fp32 update block for `igev.conv_gru`: merged gate convs, fp16 weights, fp32 biases.

    The conv kernels load 8 channels at a time: gru08's 6-channel depth / confidence / normal input gets 2 zero
    channels (`_iteration` pads it).
    """
    grus = (ub.gru08, ub.gru16, ub.gru32)
    igev.merge_gru_zr(*grus)
    end = ub.gru08.convq.out_channels + _FLOW  # [h | flow | ...]
    for conv in (ub.gru08.convzr, ub.gru08.convq):
        w = conv.weight.data
        conv.weight.data = torch.cat([w[:, :end], w.new_zeros(w.shape[0], -_FLOW % 8, *w.shape[2:]), w[:, end:]], 1)
    for gru in grus:
        cnn_kernels.prepare_convs(gru)


def _decode(dec: Any, tokens: torch.Tensor, b: int, gh: int, gw: int) -> torch.Tensor:  # noqa: ANN401 - the vendored decoder
    """Upstream `RAFTDepthNormalDPT5.forward` (eval): depth, confidence, normal `[B, 1 + 1 + 3, H, W]`.

    Without the NaN / Inf logging (each check is a device sync) and without upsampling the intermediate iterations
    (only the last one is returned). Each stage's inputs are dropped once read: the peak is the final upsampling,
    where upstream still holds the encoder features, the context and the GRU states.
    """
    r, c = dec.num_register_tokens, dec.in_channels[0]
    feats = [[tokens[:, 1 + r :].view(b, gh, gw, c), tokens[:, : 1 + r].reshape(b, 1, 1, c * (1 + r))]] * 4
    enc = dec.token2feature(feats)
    ref = dec.decoder_mono(enc)
    fm = ref[:, :-2]
    prob = dec.depth_regressor(fm).softmax(dim=1)
    d = (prob * dec.depth_expectation_anchor[0].view(1, -1, 1, 1)).sum(1, keepdim=True)
    depth = (dec.clamp(d) - dec.max_val) / dec.regress_scale
    normal = norm_normalize(torch.cat([dec.normal_predictor(fm), ref[:, -1:]], dim=1))
    flow = torch.cat((depth, ref[:, -2:-1], normal), dim=1).float()

    cnet = dec.context_feature_encoder(enc[::-1])
    del feats, enc, ref, fm, prob
    net = [torch.tanh(x[0]).contiguous(memory_format=torch.channels_last) for x in cnet]
    ctx = [conv(torch.relu(x[1])) for x, conv in zip(cnet, dec.context_zqr_convs, strict=True)]  # [cz | cr | cq]
    del cnet
    for _ in range(dec.iters):
        flow = flow + _iteration(dec.update_block, net, ctx, flow)
    mask = 0.25 * dec.update_block.mask(net[0])
    del net, ctx
    up = dec.upsample_flow(flow, mask)
    depth = dec.clamp(up[:, :1] * dec.regress_scale + dec.max_val)
    return torch.cat([depth, up[:, 1:2], norm_normalize(up[:, 2:])[:, :3]], 1)


def _iteration(
    ub: Any,  # noqa: ANN401 - the vendored BasicMultiUpdateBlock
    net: list[torch.Tensor],
    ctx: list[torch.Tensor],
    flow: torch.Tensor,
) -> torch.Tensor:
    """One decoder iteration, `net` in place: upstream's three update-block calls (gru32; gru32 + gru16; all)."""
    igev.conv_gru(ub.gru32, net[2], ctx[2], [("pool2x", net[1])])
    p0 = F.avg_pool2d(net[0], 3, stride=2, padding=1)
    for _ in range(2):
        igev.conv_gru(ub.gru32, net[2], ctx[2], [("pool2x", net[1])])
        igev.conv_gru(ub.gru16, net[1], ctx[1], [("interp", p0), ("interp", net[2])])
    igev.conv_gru(ub.gru08, net[0], ctx[0], [F.pad(flow, (0, 0, 0, 0, 0, -_FLOW % 8)), ("interp", net[1])])
    return ub.flow_head(net[0])


def _layer_norm_nhwc(self: LayerNorm2d, x: torch.Tensor) -> torch.Tensor:
    """Upstream `LayerNorm2d` in fp16 (fp32 statistics) on the channels-last view, without its two layout copies.

    The result stays channels-last, the layout the fused convs read.
    """
    with torch.autocast("cuda", enabled=False):
        y = F.layer_norm(x.half().permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps)
    return y.permute(0, 3, 1, 2)


def _readout_broadcast(self: Readout, x: list[torch.Tensor]) -> torch.Tensor:
    """Upstream `Readout` (class-token path) with a broadcast add instead of adding an expanded copy."""
    return self.act(self.project_patch(x[0]) + self.project_learn(x[1]))


def _token2feature_nhwc(self: Token2Feature, x: list[torch.Tensor]) -> torch.Tensor:
    """Upstream `Token2Feature` on the channels-last view of the token grid, without its NCHW copy.

    The fused convs read channels-last, so the NCHW copy cost a second copy back. A fractional scale
    projects before the nearest-neighbor replication (`_project_fine_features`).
    """
    x = self.readoper(x).permute(0, 3, 1, 2)
    if isinstance(self.scale_factor, float):
        return F.interpolate(self.sample(x), scale_factor=self.scale_factor, mode="nearest")
    return self.sample(x)


class Kernels(Runner):
    """Fast ViT (flash attention, fused GEMMs) and the decoder under fp16 autocast, its dense convs on `cudnn_hacc`.

    The decoder skips upstream's NaN-logging syncs and the upsampling of intermediate iterations.
    """

    replays = False  # no CUDA graphs
    intrinsics = "optional"
    assumed_camera = "the canonical camera (focal length 1000 px at the network input)"
    batch = None
    Params = NoParams

    def __init__(self, ctx: Context) -> None:
        """Build the network and convert it."""
        super().__init__(ctx)
        self.net = _net(ctx)
        self.vit = _ViT(self.net.encoder, dpt_fused.load(ctx.device))
        for m in self.net.decoder.modules():
            for plain in (nn.Conv2d, nn.ConvTranspose2d):
                if isinstance(m, plain) and getattr(m, "r", 0) == 0:
                    m.__class__ = plain  # `Conv2dLoRA` without a LoRA branch is plain
        cnn_kernels.load(ctx.device)
        _prepare_grus(self.net.decoder.update_block)
        # autocast casts these weights to fp16 at every conv (bit-identical, ~700 copies per call: 151.6 -> 148.9 ms
        # at 994 x 1482); NCHW stays, the channels-last decoder ran slower (layout copies around its other ops)
        half_weights(self.net.decoder, channels_last=False)
        cudnn_hacc.load(ctx.device)
        cudnn_hacc.route_convs(self.net.decoder.modules())
        for m in self.net.decoder.modules():
            if isinstance(m, LayerNorm2d):
                m.half()  # the fp16 input's dtype (the statistics stay fp32)
                override(m, _layer_norm_nhwc)
        for m in self.net.decoder.token2feature.modules():
            if isinstance(m, Readout) and m.use_cls_token:
                override(m, _readout_broadcast)
            elif isinstance(m, Token2Feature):
                override(m, _token2feature_nhwc)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Metric depth, normals and confidence of a batch."""
        x, s, pad = _prepare(self.ctx, image)
        ps = self.net.encoder.patch_size
        tokens = self.vit.features(x)
        with torch.autocast("cuda", dtype=torch.float16):
            maps = _decode(self.net.decoder, tokens, x.shape[0], x.shape[2] // ps, x.shape[3] // ps)
        return _restore(image, intrinsics, s, pad, maps)


# The decoder runs as a float32 graph (the portable float16 run keeps it under autocast): a float16 decoder misses the
# depth golden (mean 0.021, tol 0.01; float32 decoder 0.0001).
_Mlx = mlx_wrap.port(
    Portable, attrs=("net.encoder",), methods=("net.decoder.forward",), fp32_methods=("net.decoder.forward",)
)

RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": _Mlx,
    "kernels_mlx": _Mlx,
}
