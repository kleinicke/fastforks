"""LoFTR runners: weights -> the vendored network, and the portable forward pass.

As upstream's MegaDepth / ScanNet loaders and demo: the RGB image is converted to grayscale (0.299 R + 0.587 G +
0.114 B, OpenCV's weights), resized so its longest side is `long_side` (rounded; 0 = the input size) and both sides
cut down to multiples of 8 (bilinear, as `cv2.resize`), then upstream's LoFTR: coarse matches (dual-softmax confidence
above `threshold`, `border_rm` cells off the border, mutual maxima) refined in a 5 x 5 window at 1/2 resolution. The
matched points are scaled back to the input (`x * W / W_resized`, as upstream's loaders' `scale0` / `scale1`); every
match is its own keypoint pair, so `pairs` is `[[0, 0], [1, 1], ...]` and `scores` the coarse confidence. The network
runs in the context dtype; the coarse and fine similarities, the dual-softmax and the outputs are float32.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import InputError
from fastforks._core.patch import override
from fastforks._core.runner import host
from fastforks._core.upload import device_tensor
from fastforks._optimize.conv_ops import LEAKY_001, RELU, conv_fused, lin, linear
from fastforks.kernels import dual_softmax, frame_attn, fvm_conv
from fastforks.matching._pairs import with_features
from fastforks.matching._runner import Forward, Runner
from fastforks.shared import cnn_kernels, mlx_wrap
from fastforks.shared.cnn_kernels import conv_ep

from .net.loftr import (
    BasicBlock,
    FinePreprocess,
    LoFTR,
    LoFTREncoderLayer,
    ResNetFPN_8_2,
    linear_attention,
    sine_encoding,
)
from .params import DIVISOR, GRAY, Params, resized_size

if TYPE_CHECKING:
    from fastforks.matching._pairs import PairCache
    from fastforks.matching._runner import Context

Prepared = tuple[torch.Tensor, torch.Tensor]


class Matcher(nn.Module):
    """LoFTR on an RGB pair: `[1, 3, H1, W1]`, `[1, 3, H2, W2]` in `[0, 1]` -> keypoints, index pairs, scores."""

    gray: torch.Tensor

    def __init__(self, params: Params) -> None:
        """Build the network (no weights)."""
        super().__init__()
        self.params = params
        self.loftr = LoFTR(temp_bug_fix=params.temp_bug_fix, thr=params.threshold, border_rm=params.border_rm)
        self.register_buffer("gray", torch.tensor(GRAY).view(1, 3, 1, 1), persistent=False)

    def prepare(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Grayscale at the matching size and the factors (x, y) back to input pixels."""
        h, w = image.shape[-2:]
        rh, rw = resized_size(h, w, self.params.long_side)
        if min(rh, rw) < DIVISOR * 2:
            msg = f"image of {w} x {h} px is too small for LoFTR (matched at {rw} x {rh}; at least 16 px per side)"
            raise InputError(msg)
        g = (image * self.gray).sum(1, keepdim=True)
        if (rh, rw) != (h, w):
            g = F.interpolate(g, size=(rh, rw), mode="bilinear", align_corners=False)
        return g.to(self.gray.dtype), device_tensor([w / rw, h / rh], device=image.device)

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """The pair's matches (batch 1)."""
        return self.match(self.loftr, self.prepare(image1), self.prepare(image2))

    @staticmethod
    def match(net: LoFTR, first: Prepared, second: Prepared) -> dict[str, torch.Tensor]:
        """Restore matched keypoints to the two original pixel grids."""
        (g1, s1), (g2, s2) = first, second
        out = net(g1, g2)
        n = out["confidence"].shape[0]
        idx = torch.arange(n, device=g1.device)
        return {
            "keypoints1": out["keypoints0"] * s1,
            "keypoints2": out["keypoints1"] * s2,
            "pairs": torch.stack([idx, idx], -1),
            "scores": out["confidence"],
        }


def load_matcher(ctx: Context) -> Matcher:
    """The matcher with the variant's weights (a Lightning checkpoint; the indoor one prefixes `matcher.`)."""
    net = Matcher(ctx.params)
    sd = ctx.state_dict(0, key="state_dict", strip="matcher.")
    net.loftr.load_state_dict(sd, strict=True)
    net = net.eval().requires_grad_(requires_grad=False).to(ctx.device, ctx.torch_dtype)
    if net.gray.is_cuda:  # cuDNN: the backbone channels-last (no layout conversion around every convolution)
        net.loftr.backbone.to(memory_format=torch.channels_last)
    return net


class Portable(Runner):
    """Plain PyTorch; float32 or float16."""

    dtypes = ("float32", "float16")
    Params = Params
    apart = False  # the backbone gives an image the same bits alone as in a batch of two

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = load_matcher(ctx)

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """The matched points of both images, their index pairs and confidences."""
        return self.net(image1, image2)

    match_reads_images = False

    def describe(self, image: torch.Tensor) -> Prepared:
        """Grayscale input and coordinate scale, shared by all pairs containing this image."""
        return self.net.prepare(image)

    def match(self, image1: torch.Tensor, image2: torch.Tensor, described: tuple[Prepared, Prepared]) -> dict:
        """Match two prepared images."""
        del image1, image2
        return self.net.match(self.net.loftr, *described)

    @host
    def match_cached(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        described: tuple[Prepared, Prepared],
        cache: PairCache,
        pair: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        """Keep separate features for the joint and single-image backbone calls."""
        if cache.limit <= 0 or hasattr(self, "_ff_eager"):
            return self.match(image1, image2, described)
        net = self.net.loftr

        def features(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
            def together() -> tuple[Prepared, Prepared]:
                c0, c1, f0, f1 = net.features(x, y)
                return (c0.clone(), f0.clone()), (c1.clone(), f1.clone())

            if x.shape == y.shape and not self.apart:
                (c0, f0), (c1, f1) = cache.paired_stage(pair, 2, together)
            else:
                c0, f0 = cache.stage(pair[0], 1, lambda: net.backbone(x))
                one = pair[0] == pair[1]
                c1, f1 = (c0, f0) if one else cache.stage(pair[1], 1, lambda: net.backbone(y))
            return c0, c1, f0, f1

        return self.net.match(with_features(net, features), *described)

    def module(self) -> torch.nn.Module:
        """The matcher (data-dependent match counts: compiles with graph breaks, does not export)."""
        return Forward(self.net, lambda net, image1, image2: net(image1, image2))


def _fpn_forward(self: ResNetFPN_8_2, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`ResNetFPN_8_2.forward` with the stem conv + BN + ReLU fused (one input channel: `conv_ep`)."""
    return self._pyramid(conv_ep(self.conv1, x, *self.conv1.__dict__["_affine"], cnn_kernels.ACT["relu"]))


def _fvm_prepare(conv: nn.Module, bn: nn.Module | None = None) -> None:
    """Fold `bn` into `conv` in place (fp32 math) as fvm_conv's fp16 channels-last weight and bias.

    The 196-wide maps are zero-padded to 200 channels on both sides (zero weights and bias: the padded channels stay
    zero through ReLU, LeakyReLU and the residuals).
    """
    conv = cast("nn.Conv2d", conv)
    k, c = conv.weight.shape[:2]
    w = F.pad(conv.weight.detach().float(), (0, 0, 0, 0, 0, -c % 8, 0, -k % 8))
    if bn is not None:
        s, b = cnn_kernels.bn_affine(bn, conv)
        w = w * s.view(-1, 1, 1, 1)
    else:
        b = w.new_zeros(w.shape[0]) if conv.bias is None else F.pad(conv.bias.detach().float(), (0, -k % 8))
    conv.weight.data = w.half().contiguous(memory_format=torch.channels_last)
    conv.bias = nn.Parameter(b.half(), requires_grad=False)


def _fvm(conv: nn.Module, x: torch.Tensor, act: int, res: torch.Tensor | None = None) -> torch.Tensor:
    conv = cast("nn.Conv2d", conv)
    return conv_fused(x, conv.weight, conv.bias, res, cast("tuple[int, int]", conv.padding), conv.stride, act)


def _block_fvm(self: BasicBlock, x: torch.Tensor) -> torch.Tensor:
    """`relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut)`: BN folded, ReLU and the residual in the conv epilogues."""
    y = _fvm(self.conv1, x, RELU)
    r = x if self.downsample is None else _fvm(self.downsample[0], x, 0)
    return _fvm(self.conv2, y, RELU, r)


def _pyramid_fvm(self: ResNetFPN_8_2, stem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`ResNetFPN_8_2._pyramid` on fvm_conv: the upsampled map added in the lateral 1 x 1 conv's epilogue."""
    x1 = self.layer1(stem)
    del stem
    x2 = self.layer2(x1)
    coarse = _fvm(self.layer3_outconv, self.layer3(x2), 0)
    up = F.interpolate(coarse, scale_factor=2.0, mode="bilinear", align_corners=True)
    x2 = _fvm(self.layer2_outconv, x2, 0, up)
    x2 = _fvm(self.layer2_outconv2[3], _fvm(self.layer2_outconv2[0], x2, LEAKY_001), 0)
    up = F.interpolate(x2, scale_factor=2.0, mode="bilinear", align_corners=True)
    fine = _fvm(self.layer1_outconv, x1, 0, up)
    fine = _fvm(self.layer1_outconv2[3], _fvm(self.layer1_outconv2[0], fine, LEAKY_001), 0)
    return coarse, fine


def _coarse_matches(
    self: LoFTR, feat0: torch.Tensor, feat1: torch.Tensor, hw0: tuple[int, int], hw1: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The mutual maxima of the dual softmax in two passes over the similarity, tested for the borders afterwards."""
    f0, f1 = feat0[0], feat1[0]
    cols, scores = dual_softmax.matches(f0, f1, 1 / (f0.shape[-1] * self.temperature), self.thr)
    keep = cols >= 0
    if self.border_rm:
        keep &= self._inside(hw0, keep.device) & self._inside(hw1, keep.device)[cols]
    rows = torch.where(keep)[0]
    return rows, cols[rows], scores[rows]


def _fine_preprocess(  # noqa: PLR0913, PLR0917 - FinePreprocess.forward's signature
    self: FinePreprocess,
    feat_f0: torch.Tensor,
    feat_f1: torch.Tensor,
    feat_c0: torch.Tensor,
    feat_c1: torch.Tensor,
    i_ids: torch.Tensor,
    j_ids: torch.Tensor,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`FinePreprocess.forward`: the merge layer split (window part per token + coarse part per window, no cat)."""
    w, r, n = self.W, self.W // 2, i_ids.shape[0]
    cf = self.d_model_f
    c = linear(self.down_proj(torch.cat([feat_c0[0, i_ids], feat_c1[0, j_ids]], 0)), self.merge_feat.weight[:, cf:])
    c = c.add_(self.merge_feat.bias)
    pad = self.__dict__["_pad"]  # without it no window leaves the map
    first = 0 if pad else -r
    out = []
    for feat, ids, coarse in ((feat_f0, i_ids, c[:n]), (feat_f1, j_ids, c[n:])):
        wc = (feat.shape[-1] + 2 * r - w) // stride + 1
        x = feat[0].permute(1, 2, 0)
        if pad:
            x = F.pad(x, (0, 0, r, r, r, r))  # [H + 2r, W + 2r, C]
        d = torch.arange(w, device=feat.device)
        rows = ((ids // wc) * stride)[:, None, None] + first + d[:, None]  # [n, W, 1]
        cols = ((ids % wc) * stride)[:, None, None] + first + d  # [n, 1, W]
        win = x.reshape(-1, cf)[(rows * x.shape[1] + cols).reshape(-1)]  # [n * W * W, C]
        out.append(linear(win, self.merge_feat.weight[:, :cf]).view(n, w * w, cf).add_(coarse[:, None]))
    return out[0], out[1]


def _fine_layer(layer: LoFTREncoderLayer, x: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """`LoFTREncoderLayer.forward` on the fine windows (the MLP's input cat as two GEMMs)."""
    msg = dual_softmax.window_attention(
        linear(x, layer.q_proj.weight), linear(source, layer.k_proj.weight), linear(source, layer.v_proj.weight)
    )
    msg = layer.norm1(linear(msg, layer.merge.weight))
    wx, wm = layer.__dict__["_mlp0"]
    hid = lin(msg, wm, res=lin(x, wx), act=RELU)
    return _norm_add(layer.norm2, linear(hid, cast("nn.Linear", layer.mlp[2]).weight), x)


def _norm_add(norm: nn.LayerNorm, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """`res + norm(x)` in one pass."""
    c = x.shape[-1]
    if not x.numel():
        return res
    y = frame_attn.layer_norm(x.view(-1, c), norm.weight, norm.bias, norm.eps, pe=res.contiguous().view(-1, c))
    return y.view(x.shape)


def _coarse_layer(layer: LoFTREncoderLayer, x: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """`LoFTREncoderLayer.forward` with the projections of self-attention, the ReLU and the sum fused."""
    if x is source:
        q, k, v = linear(x, layer.__dict__["_qkv"]).chunk(3, -1)
    else:
        q = linear(x, layer.q_proj.weight)
        k, v = linear(source, layer.__dict__["_qkv"][len(layer.q_proj.weight) :]).chunk(2, -1)
    msg = layer.norm1(linear(linear_attention(q, k, v, layer.nhead), layer.merge.weight))
    hid = linear(torch.cat([x, msg], -1), cast("nn.Linear", layer.mlp[0]).weight, act=RELU)
    return _norm_add(layer.norm2, linear(hid, cast("nn.Linear", layer.mlp[2]).weight), x)


def _encoding(self: LoFTR, f: torch.Tensor) -> torch.Tensor:
    """`LoFTR.encoding`, kept for the last map sizes."""
    kept = self.__dict__.setdefault("_encodings", {})
    size = tuple(f.shape[-2:])
    if size not in kept:
        if len(kept) >= 4:  # noqa: PLR2004 - two pairs' sizes
            kept.clear()
        pe = sine_encoding(f.shape[1], *size, temp_bug_fix=self.temp_bug_fix, device=f.device)
        kept[size] = pe.to(f.dtype, memory_format=torch.channels_last)
    return kept[size]


def _prepare_transformers(net: LoFTR) -> None:
    for layer in net.loftr_coarse.layers:
        layer = cast("LoFTREncoderLayer", layer)
        projections = layer.q_proj, layer.k_proj, layer.v_proj
        layer.__dict__["_qkv"] = packed = torch.cat([p.weight.detach() for p in projections])
        for p, w in zip(projections, packed.chunk(3), strict=True):
            p.weight.data = w
        override(layer, _coarse_layer)
    override(net, _encoding, "encoding")
    # The matches `border_rm` cells off the border keep their fine windows on the map.
    stride = 4
    net.fine_preprocess.__dict__["_pad"] = net.border_rm * stride < net.fine_preprocess.W // 2
    for layer in net.loftr_fine.layers:
        w = cast("nn.Linear", cast("LoFTREncoderLayer", layer).mlp[0]).weight.detach()
        layer.__dict__["_mlp0"] = [t.contiguous() for t in w.chunk(2, 1)]
        override(layer, _fine_layer)
    override(net.fine_preprocess, _fine_preprocess)


class Kernels(Portable):
    """Portable with the backbone's convs and the transformers' LayerNorms as fp16 kernels.

    Convs: BatchNorm folded; ReLU, the residual and the FPN's upsampled map in the epilogue.
    """

    replays = False  # no CUDA graphs
    apart = True

    def __init__(self, ctx: Context) -> None:
        """Build the network, prepare the backbone."""
        super().__init__(ctx)
        bb = self.net.loftr.backbone
        cnn_kernels.load(ctx.device)
        fvm_conv.load(ctx.device)
        bb.conv1.__dict__["_affine"] = cnn_kernels.bn_affine(bb.bn1, bb.conv1)
        cnn_kernels.prepare_convs(bb.conv1)
        for m in bb.modules():
            if isinstance(m, BasicBlock):
                _fvm_prepare(m.conv1, m.bn1)
                _fvm_prepare(m.conv2, m.bn2)
                if m.downsample is not None:
                    _fvm_prepare(m.downsample[0], m.downsample[1])
                override(m, _block_fvm)
        for conv in (bb.layer3_outconv, bb.layer2_outconv, bb.layer1_outconv):
            _fvm_prepare(conv)
        for seq in (bb.layer2_outconv2, bb.layer1_outconv2):
            _fvm_prepare(seq[0], seq[1])
            _fvm_prepare(seq[3])
        override(bb, _fpn_forward)
        override(bb, _pyramid_fvm, "_pyramid")
        _prepare_transformers(self.net.loftr)
        override(self.net.loftr, _coarse_matches, "coarse_matches")


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {
    # float16: the backbone's ragged 3x3 convs (196 channels) padded into MLX's Winograd, as in float32
    "portable_mlx": mlx_wrap.port(Portable, attrs=("net.loftr.backbone", "net.loftr.loftr_coarse"), half_wino_pad=True)
}
