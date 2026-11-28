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
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.half import fp16_accumulate, half_weights, pure_half
from fastforks._core.patch import override
from fastforks._core.preprocess import mean_std
from fastforks._core.tracing import in_onnx_export
from fastforks.depth._runner import Forward, NoParams, Runner, scale
from fastforks.kernels import dpt_fused
from fastforks.kernels.fastbb import Flash64
from fastforks.shared import mlx_wrap
from fastforks.shared.depth_anything_v2.fast_vit import FastViT

from .net.raft_depth_normal_dpt5 import ConvGRU, RAFTDepthNormalDPT5, Token2Feature, norm_normalize
from .net.vit_dino_reg import Attention, Mlp, vit_large_reg

if TYPE_CHECKING:
    from fastforks.depth._runner import Context

INPUT = (616, 1064)  # fixed: config data_basic.vit_size (multiples of 28)
CANONICAL_FOCAL = 1000.0  # fixed: config data_basic.canonical_space.focal_length
MAX_DEPTH = 300.0  # fixed: hubconf clamp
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
    gru: ConvGRU, hidden: torch.Tensor, cz: torch.Tensor, cr: torch.Tensor, cq: torch.Tensor, *inputs: torch.Tensor
) -> torch.Tensor:
    """Reuse the input channel buffer after its update and reset convolutions."""
    if not _eager_cuda(hidden):
        return ConvGRU.forward(gru, hidden, cz, cr, cq, *inputs)
    packed = torch.cat((hidden, *inputs), dim=1)
    update = torch.sigmoid(gru.convz(packed) + cz)
    reset = torch.sigmoid(gru.convr(packed) + cr)
    packed[:, : hidden.shape[1]].copy_(reset * hidden)
    del reset
    candidate = torch.tanh(gru.convq(packed) + cq)
    del packed
    return (1 - update) * hidden + update * candidate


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


def _geometry(h: int, w: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Resize factor, resized size and padding (top, bottom, left, right) of an `h x w` input (upstream formulas)."""
    s = min(INPUT[0] / h, INPUT[1] / w)
    rh, rw = int(h * s), int(w * s)
    ph, pw = INPUT[0] - rh, INPUT[1] - rw
    return s, (rh, rw), (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2)


def _prepare(ctx: Context, image: torch.Tensor) -> tuple[torch.Tensor, float, tuple[int, int, int, int]]:
    s, size, pad = _geometry(*image.shape[-2:])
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


_fp16_accumulate = fp16_accumulate


class _ViT(FastViT):
    """The shared fast ViT on Metric3D's vendored DINOv2-reg (its own `Mlp` / `Attention` classes, same maths)."""

    def __init__(self, vit: Any, attn: str, fused: dpt_fused.DptFused) -> None:  # noqa: ANN401 - the vendored ViT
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
        self.attn, self.out_dtype = Flash64(attn), None
        self._pos = {}
        self.fused, self._scales = fused, {}

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Normed final tokens (cls, registers, patches), fp16: upstream `forward_features` (`multi_output` off)."""
        with torch.autocast("cuda", enabled=False), _fp16_accumulate():
            t = self.tokens(x)
            for blk in self.blocks:
                t = self.block(blk, t)
            return self.vit.norm(t)


def _decode(dec: Any, tokens: torch.Tensor, b: int, gh: int, gw: int) -> torch.Tensor:  # noqa: ANN401 - the vendored decoder
    """Upstream `RAFTDepthNormalDPT5.forward` (eval): depth, confidence, normal `[B, 1 + 1 + 3, H, W]`.

    Without the NaN / Inf logging (each check is a device sync) and without upsampling the intermediate iterations
    (only the last one is returned).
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
    net = [torch.tanh(x[0]) for x in cnet]
    inp = [torch.relu(x[1]) for x in cnet]
    zqr = dec.context_zqr_convs
    inp = [list(conv(i).split(conv.out_channels // 3, dim=1)) for i, conv in zip(inp, zqr, strict=False)]
    ub = dec.update_block
    mask = None
    for i in range(dec.iters):
        net = ub(net, inp, iter32=True, iter16=False, iter08=False, update=False)
        net = ub(net, inp, iter32=True, iter16=True, iter08=False, update=False)
        net, mask, delta = ub(net, inp, None, flow, iter32=True, iter16=True, return_mask=i + 1 == dec.iters)
        flow = flow + delta
    up = dec.upsample_flow(flow, mask)
    depth = dec.clamp(up[:, :1] * dec.regress_scale + dec.max_val)
    return torch.cat([depth, up[:, 1:2], norm_normalize(up[:, 2:])[:, :3]], 1)


class Kernels(Runner):
    """fastbb ViT (flash attention, fp16-accumulating GEMMs) and the decoder under fp16 autocast.

    The decoder skips upstream's NaN-logging syncs and the upsampling of intermediate iterations.
    """

    intrinsics = "optional"
    assumed_camera = "the canonical camera (focal length 1000 px at the network input)"
    batch = None
    Params = NoParams

    def __init__(self, ctx: Context) -> None:
        """Build the network and convert it."""
        super().__init__(ctx)
        self.net = _net(ctx)
        self.vit = _ViT(self.net.encoder, "hh", dpt_fused.load(ctx.device))
        # autocast casts these weights to fp16 at every conv (bit-identical, ~700 copies per call: 151.6 -> 148.9 ms
        # at 994 x 1482); NCHW stays, the channels-last decoder ran slower (layout copies around its other ops)
        half_weights(self.net.decoder, channels_last=False)

    def __call__(self, image: torch.Tensor, intrinsics: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Metric depth, normals and confidence of a batch."""
        x, s, pad = _prepare(self.ctx, image)
        ps = self.net.encoder.patch_size
        tokens = self.vit.features(x)
        with torch.autocast("cuda", dtype=torch.float16):
            maps = _decode(self.net.decoder, tokens, x.shape[0], x.shape[2] // ps, x.shape[3] // ps)
        return _restore(image, intrinsics, s, pad, maps)


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2-reg ViT-L and the RAFT depth / normal decoder in MLX operations.

    NumPy in and out (`arrays`), no PyTorch network: the keep-ratio resize, normalisation and padding, `mlx_net.Engine`,
    then the crop, the upsampling and the intrinsics scale of `_restore`. The ViT and the GRU run in the run dtype; the
    depth expectation, the normals, the flow state and the convex upsampling are float32.
    """

    intrinsics = "optional"
    assumed_camera = "the canonical camera (focal length 1000 px at the network input)"
    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = NoParams
    cache_mb = 128

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p32 = converted(
            ctx,
            mlx_net.LAYOUT,
            lambda: mlx_net.prepare(ctx.state_dict(key="model_state_dict", strip="depth_model.")),
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
        )
        self.engine = mlx_net.Engine(p32, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"metric3d: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).reshape(1, 3, 1, 1) for v in norm)
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, intrinsics: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Metric depth, normals and confidence of a `[B, 3, H, W]` float32 batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        h, w = image.shape[-2:]
        s, size, pad = _geometry(h, w)
        mean, std = (mx.array(v) for v in self.norm)
        x = mlx_net.network_input(mx.array(image), size, pad, mean, std)
        m = mlx_net.restore(self.engine(x), (h, w), pad)
        d = m[..., 0]
        if intrinsics is not None:
            fx = mx.array(np.asarray(intrinsics, np.float32)[:, 0, 0] * np.float32(s) / np.float32(CANONICAL_FOCAL))
            d = d * fx[:, None, None]
        n = m[..., 2:]
        n = n / mx.sqrt(mx.sum(n * n, axis=-1, keepdims=True))
        out = {"depth": mx.clip(d, 0.0, MAX_DEPTH), "normals": n, "confidence": m[..., 1]}
        mx.eval(out)
        return {k: np.asarray(v) for k, v in out.items()}


# The decoder runs as a float32 graph (the portable float16 run keeps it under autocast): a float16 decoder misses the
# depth golden (mean 0.021, tol 0.01; float32 decoder 0.0001).
_Mlx = mlx_wrap.port(
    Portable, attrs=("net.encoder",), methods=("net.decoder.forward",), fp32_methods=("net.decoder.forward",)
)

RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,
    "kernels_mlx": MlxPortable,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": _Mlx,
    "kernels_mlx": _Mlx,
}
