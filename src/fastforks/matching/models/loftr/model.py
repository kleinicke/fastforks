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
from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import dual_softmax, fvm_conv
from fastforks.matching._pairs import with_features
from fastforks.matching._runner import Forward, Runner
from fastforks.shared import cnn_kernels, mlx_wrap
from fastforks.shared.cnn_kernels import conv_ep
from fastforks.shared.sr_layer_norm import fast_layer_norm

from .net.loftr import BasicBlock, FinePreprocess, LocalFeatureTransformer, LoFTR, LoFTREncoderLayer, ResNetFPN_8_2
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

            if x.shape == y.shape:
                (c0, f0), (c1, f1) = cache.paired_stage(pair, 2, together)
            else:
                c0, f0 = cache.stage(pair[0], 1, lambda: net.backbone(x))
                c1, f1 = cache.stage(pair[1], 1, lambda: net.backbone(y))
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
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else w.new_zeros(w.shape[0])
    if bn is not None:
        s, b = cnn_kernels.bn_affine(bn, conv)
        w = w * s.view(-1, 1, 1, 1)
    k, c = w.shape[:2]
    w = F.pad(w, (0, 0, 0, 0, 0, -c % 8, 0, -k % 8))
    conv.weight.data = w.half().contiguous(memory_format=torch.channels_last)
    conv.bias = nn.Parameter(F.pad(b, (0, -k % 8)).half(), requires_grad=False)


def _fvm(conv: nn.Module, x: torch.Tensor, act: int, res: torch.Tensor | None = None) -> torch.Tensor:
    conv = cast("nn.Conv2d", conv)
    return conv_fused(x, conv.weight, conv.bias, res, cast("tuple[int, int]", conv.padding), conv.stride, act)


def _block_fvm(self: BasicBlock, x: torch.Tensor) -> torch.Tensor:
    """`relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut)`: BN folded, ReLU and the residual in the conv epilogues."""
    y = _fvm(self.conv1, x, 1)
    r = x if self.downsample is None else _fvm(self.downsample[0], x, 0)
    return _fvm(self.conv2, y, 1, r)


def _pyramid_fvm(self: ResNetFPN_8_2, stem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`ResNetFPN_8_2._pyramid` on fvm_conv: the upsampled map added in the lateral 1 x 1 conv's epilogue."""
    x1 = self.layer1(stem)
    del stem
    x2 = self.layer2(x1)
    coarse = _fvm(self.layer3_outconv, self.layer3(x2), 0)
    up = F.interpolate(coarse, scale_factor=2.0, mode="bilinear", align_corners=True)
    x2 = _fvm(self.layer2_outconv, x2, 0, up)
    x2 = _fvm(self.layer2_outconv2[3], F.leaky_relu_(_fvm(self.layer2_outconv2[0], x2, 0)), 0)
    up = F.interpolate(x2, scale_factor=2.0, mode="bilinear", align_corners=True)
    fine = _fvm(self.layer1_outconv, x1, 0, up)
    fine = _fvm(self.layer1_outconv2[3], F.leaky_relu_(_fvm(self.layer1_outconv2[0], fine, 0)), 0)
    return coarse, fine


def _coarse_matches(
    self: LoFTR, feat0: torch.Tensor, feat1: torch.Tensor, hw0: tuple[int, int], hw1: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the upstream first maximum per row, testing borders only after mutual selection.

    The similarity is one float16 GEMM with float32 accumulation and output (exact products), 1 / (C temperature) its
    alpha.
    """
    f0, f1 = feat0[0], feat1[0]
    zero = f0.new_zeros((), dtype=torch.float32)
    logits = torch.addmm(zero, f0, f1.mT, torch.float32, beta=0, alpha=1 / (f0.shape[-1] * self.temperature))
    p = dual_softmax.normalize_(logits)
    scores, cols = p.max(1)
    keep = (scores > self.thr) & (scores == p.amax(0)[cols])
    if self.border_rm:
        keep &= self._inside(hw0, p.device) & self._inside(hw1, p.device)[cols]
    rows = torch.where(keep)[0]
    return rows, cols[rows], scores[rows]


# The fine stage position-major: the windows' tokens stored `[W * W, n, C]` (row `j * n + i`: position j of window
# i), returned as `[n, W * W, C]` views as upstream. Then each (window, head) attention matrix `[W * W, D]` is a
# uniform-stride view (batch stride D), so the per-head GEMMs run on the projections in place (no head transposes).


def _fine_preprocess_pm(  # noqa: PLR0913, PLR0917 - FinePreprocess.forward's signature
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
    c = F.linear(self.down_proj(torch.cat([feat_c0[0, i_ids], feat_c1[0, j_ids]], 0)), self.merge_feat.weight[:, cf:])
    c = c.add_(self.merge_feat.bias)
    out = []
    for k, (feat, ids) in enumerate(((feat_f0, i_ids), (feat_f1, j_ids))):
        wc = (feat.shape[-1] + 2 * r - w) // stride + 1
        x = F.pad(feat[0].permute(1, 2, 0), (0, 0, r, r, r, r))  # [H + 2r, W + 2r, C]
        d = torch.arange(w, device=feat.device)[:, None]
        rows = ((ids // wc) * stride + d)[:, None]  # [W, 1, n]
        cols = ((ids % wc) * stride + d)[None]  # [1, W, n]
        win = x.reshape(-1, cf)[(rows * x.shape[1] + cols).reshape(-1)]  # [W * W * n, C]
        out.append(F.linear(win, self.merge_feat.weight[:, :cf]).view(w * w, n, cf).add_(c[k * n : (k + 1) * n]))
    return out[0].transpose(0, 1), out[1].transpose(0, 1)


def _attention_pm(layer: LoFTREncoderLayer, x: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """`linear_attention` + projections on `[S, n, C]` windows.

    v gets a ones column per head (zero-padded to D + 8), so `k^T v` also gives the keys' mean and `q (k^T v)` the
    normaliser.
    """
    s, n, c = x.shape
    h, eps = layer.nhead, 1e-6
    d = c // h
    da, b = d + 8, n * h
    q = F.elu_(F.linear(x, layer.q_proj.weight)).add_(1)
    k = F.elu_(F.linear(src, layer.k_proj.weight)).add_(1)
    v = F.linear(src, *layer.__dict__["_v_ones"])  # [S, n, H, D + 8]: v / S | 1 / S | 0
    qb = q.as_strided((b, s, d), (d, b * d, 1))
    kv = torch.bmm(k.as_strided((b, s, d), (d, b * d, 1)).mT, v.as_strided((b, s, da), (da, b * da, 1)))
    num = x.new_empty(s, n, h, da)
    torch.bmm(qb, kv, out=num.as_strided((b, s, da), (da, b * da, 1)))
    return torch.div(num[..., :d], num[..., d : d + 1] + eps / s).view(s, n, c)


def _layer_pm(layer: LoFTREncoderLayer, x: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """`LoFTREncoderLayer.forward` on `[S, n, C]` (the MLP's input cat as two GEMMs)."""
    c = x.shape[-1]
    msg = layer.norm1(F.linear(_attention_pm(layer, x, src), layer.merge.weight)).view(-1, c)
    w1 = cast("nn.Linear", layer.mlp[0]).weight
    hid = torch.addmm(F.linear(x.view(-1, c), w1[:, :c]), msg, w1[:, c:].t()).relu_()
    return layer.norm2(F.linear(hid, cast("nn.Linear", layer.mlp[2]).weight)).view_as(x).add_(x)


def _fine_transformer_pm(
    self: LocalFeatureTransformer, feat0: torch.Tensor, feat1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`LocalFeatureTransformer.forward` on `[n, S, C]` views of position-major windows."""
    a, b = feat0.transpose(0, 1).contiguous(), feat1.transpose(0, 1).contiguous()
    for block, name in zip(self.layers, self.layer_names, strict=True):
        layer = cast("LoFTREncoderLayer", block)
        if name == "self":
            a, b = _layer_pm(layer, a, a), _layer_pm(layer, b, b)
        else:
            a = _layer_pm(layer, a, b)
            b = _layer_pm(layer, b, a)
    return a.transpose(0, 1), b.transpose(0, 1)


def _prepare_fine_pm(net: LoFTR) -> None:
    """The fine layers' `[v / S | 1 / S | 0]` projections per head (S = W x W, the upstream scaling of v)."""
    s = net.fine_preprocess.W**2
    for block in net.loftr_fine.layers:
        layer = cast("LoFTREncoderLayer", block)
        wv = layer.v_proj.weight.detach()
        c, h = wv.shape[1], layer.nhead
        d = c // h
        w = wv.new_zeros(h, d + 8, c)
        w[:, :d] = (wv.float() / s).view(h, d, c)
        bias = wv.new_zeros(h, d + 8)
        bias[:, d] = 1 / s
        layer.__dict__["_v_ones"] = (w.view(-1, c), bias.view(-1))
    override(net.fine_preprocess, _fine_preprocess_pm)
    override(net.loftr_fine, _fine_transformer_pm)


class Kernels(Portable):
    """Portable with the backbone's convs and the transformers' LayerNorms as fp16 kernels.

    Convs: BatchNorm folded; ReLU, the residual and the FPN's upsampled map in the epilogue.
    """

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
        fast_layer_norm(self.net.loftr.loftr_coarse, ctx.device)
        fast_layer_norm(self.net.loftr.loftr_fine, ctx.device)
        _prepare_fine_pm(self.net.loftr)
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
