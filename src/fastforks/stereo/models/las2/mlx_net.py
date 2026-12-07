"""LiteAnyStereo V2 (S / M / L feed-forward, H iterative) on Apple MLX, written in `mlx.core` operations.

`MlxLas2(net, dtype, max_disp, iters)`: the vendored network's `test_mode` forward, channels last, every batch norm
folded into its convolution (`fastforks.shared.igev_blocks.mlx_blocks`):

- FasterNet-T0 features (partial 3 x 3 convolution + 1 x 1 MLP blocks) with an FPN up to 1/4; both images in one call;
- the correlation volume (one group, or 8 groups for H, whose mean is the correlation) from `graph_mlx.ops.gwc_volume`,
  then the 2-D FasterNet aggregation with its image-feature attention (depthwise 1 x k / k x 1 chains);
- softmax and regression in float32; the learned convex 4x up-sampling (softmax over the 9 weights and the weighted
  3 x 3 sum) is one Metal kernel;
- the convolutions with 40 output channels run with 64 (zero weights, the extra outputs cut off): the same bits, and
  MLX's convolution kernel takes up to twice as long for 40;
- H: a selective-GRU update loop (4 iterations) over the geometry / correlation lookups (`GeoLookup`: float32 pyramids
  and coordinates, the lookups cast to the run dtype); the superpixel head runs once after the last iteration.

Instance-norm statistics, softmax, the disparity state and the up-sampling are float32; the rest runs in the run dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fastforks._core.mlx import fixed_mean, metal_kernel, mx, runtime_sizes
from fastforks.kernels.graph_mlx.ops import depthwise, gwc_volume
from fastforks.shared.igev_blocks import mlx_blocks as bl
from fastforks.shared.igev_blocks.mlx_blocks import Conv, Weights
from fastforks.shared.mlx_port import tap
from fastforks.shared.mlx_skeleton import is_a

__all__ = ["LAYOUT", "SOURCES", "MlxLas2"]

LAYOUT = "las2-v2"
SOURCES = (Path(__file__), Path(bl.__file__))
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
GROUPS = 8  # LAS2-H's group-wise volume
NARROW, WIDE = 40, 64  # output channels MLX convolves slowly, and what they are zero-padded to

# `context_upsample` of a softmax: per output pixel the 9 weights' float32 softmax times the 3 x 3 neighbours of the
# low-resolution disparity (0 outside the map)
_CONVEX = metal_kernel(
    name="las2_convex_upsample",
    input_names=["logits", "disp", "sizes"],
    output_names=["out"],
    source="""
    const int h = sizes[0], w = sizes[1];
    const int x = thread_position_in_grid.x, y = thread_position_in_grid.y;
    const size_t at = size_t(y) * (4 * w) + x;
    float v[9];
    float top = float(logits[at * 9]);
    for (int i = 0; i < 9; ++i) { v[i] = float(logits[at * 9 + i]); top = max(top, v[i]); }
    float total = 0.0f;
    for (int i = 0; i < 9; ++i) { v[i] = metal::exp(v[i] - top); total += v[i]; }
    const float inv = 1.0f / total;
    float sum = 0.0f;
    for (int i = 0; i < 9; ++i) {
        const int ny = y / 4 + i / 3 - 1, nx = x / 4 + i % 3 - 1;
        const bool inside = ny >= 0 && ny < h && nx >= 0 && nx < w;
        sum += (v[i] * inv) * (inside ? disp[ny * w + nx] : 0.0f);
    }
    out[at] = sum;
    """,
)


def _convex_upsample(disp: mx.array, logits: mx.array) -> mx.array:
    """4x convex up-sampling of `disp` `[h, w]` (float32) with the weight logits `[1, 4h, 4w, 9]`: `[1, 4h, 4w]`."""
    h, w = disp.shape
    return _CONVEX(
        inputs=[logits, disp, runtime_sizes(h, w)],
        template=[("T", logits.dtype)],
        grid=(4 * w, 4 * h, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, 4 * h, 4 * w)],
        output_dtypes=[mx.float32],
    )[0]


def _wide(c: Conv) -> Conv:
    """A convolution larger than 1 x 1 with `NARROW` outputs, its weights padded to `WIDE` (the bias is not).

    The input channels (40 or 80 here) are not both multiples of 32, so MLX keeps the same convolution algorithm.
    """
    w, b, stride, padding = c
    if w.shape[0] != NARROW or w.shape[1] == 1:
        return c
    return mx.pad(w, [(0, WIDE - NARROW), (0, 0), (0, 0), (0, 0)]), b, stride, padding


def _act(x: mx.array, slope: float | None) -> mx.array:
    """`LeakyReLU(slope)` (0: ReLU), or nothing."""
    if slope is None:
        return x
    # the slope as an array: a Python float is written into the compiled Metal code (one library per slope)
    return mx.maximum(x, x * mx.full(x.shape[-2:], slope, x.dtype))


def _conv(x: mx.array, c: Conv, *, replicate: bool = False) -> mx.array:
    """A 2-D convolution; `replicate`: the zero padding is replaced by edge replication."""
    if replicate:
        p = c[3]
        x = mx.pad(x, [(0, 0), (p, p), (p, p), (0, 0)], mode="edge")
        c = (c[0], c[1], c[2], 0)
    return _c(x, c)


def _pw(x: mx.array, c: Conv) -> mx.array:
    """A 1 x 1 convolution as a matrix product (faster than MLX's convolution kernel for these shapes)."""
    w, b = c[0], c[1]
    return mx.addmm(b, x, w.reshape(w.shape[0], w.shape[-1]).T)


def _patch(x: mx.array, c: Conv) -> mx.array:
    """A stride-`k` `k` x `k` convolution without padding (patch embedding / merging) as a matrix product."""
    w, b = c[0], c[1]
    co, k, _, ci = w.shape
    n, h, wd, _ = x.shape
    x = x.reshape(n, h // k, k, wd // k, k, ci).transpose(0, 1, 3, 2, 4, 5).reshape(n, h // k, wd // k, k * k * ci)
    return mx.addmm(b, x, w.reshape(co, k * k * ci).T)


def _c(x: mx.array, c: Conv) -> mx.array:
    """`bl.conv`, with the stride-1 1 x 1 convolutions as matrix products."""
    w = c[0]
    if w.ndim == 4 and w.shape[1] == 1 and w.shape[2] == 1 and c[2] == 1 and c[3] == 0:  # noqa: PLR2004
        return _pw(x, c)
    if w.shape[0] > c[1].size:  # padded outputs (`_wide`)
        return mx.conv2d(x, w, stride=c[2], padding=c[3])[..., : c[1].size] + c[1]
    return bl.conv(x, c)


def _deconv(x: mx.array, c: Conv) -> mx.array:
    """`bl.deconv` of a 2-D transposed convolution whose weights may be padded (`_wide`)."""
    w, b, stride, padding = c
    if w.shape[0] > b.size:
        return mx.conv_transpose2d(x, w, stride=stride, padding=padding)[..., : b.size] + b
    return bl.deconv(x, c)


def _gelu(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.erf(x * 0.7071067811865476))


class _Reader:
    """Copies the vendored modules' weights (`Weights`), folding batch norms."""

    def __init__(self, dtype: mx.Dtype) -> None:
        self.w = Weights(dtype)

    def blk(self, m: Any) -> tuple[Conv, bool, float | None, bool]:  # noqa: ANN401 - `BasicConv2d` / `BasicDeconv2d`
        """`(conv, instance norm, activation slope, replicate padding)` of a `block` Sequential."""
        seq = list(m.block)
        conv = seq[0]
        norm = seq[1] if len(seq) > 1 and is_a(seq[1], "_BatchNorm") else None
        inorm = any(is_a(s, "InstanceNorm2d") for s in seq)
        slope: float | None = None
        for s in seq:
            if is_a(s, "LeakyReLU"):
                slope = float(s.negative_slope)
            elif is_a(s, "ReLU"):
                slope = 0.0
        c = self.w.deconv(conv, norm) if is_a(conv, "ConvTranspose2d") else self.w.conv(conv, norm)
        return _wide(c), inorm, slope, getattr(conv, "padding_mode", "zeros") == "replicate"

    def fblock(self, b: Any) -> tuple[Conv, Conv, Conv]:  # noqa: ANN401 - FasterNetBlock / MLPBlock
        """Partial convolution and the two MLP convolutions."""
        return (
            self.partial(b.spatial_mixing.partial_conv3),
            self.w.conv(b.mlp[0], b.mlp[1]),
            self.w.conv(b.mlp[3]),
        )

    def partial(self, conv: Any) -> Conv:  # noqa: ANN401 - the 3 x 3 convolution of `PartialConv3`
        """The partial convolution padded to a multiple of 8 channels (MLX's convolutions want that): `[kp, 3, 3, kp]`.

        The extra input channels (the next ones of the map) get zero weights; the extra outputs are dropped.
        """
        k = int(conv.weight.shape[0])
        kp = -(-k // 8) * 8

        def make() -> np.ndarray:
            a = conv.weight.detach().float().numpy().transpose(0, 2, 3, 1)  # [k, 3, 3, k]
            return np.pad(a, ((0, kp - k), (0, 0), (0, 0), (0, kp - k)))

        return _wide((self.w.t((kp, 3, 3, kp), make), self.w.t((kp,), lambda: np.zeros(kp, np.float32)), 1, 1))

    def resid(self, b: Any) -> tuple[Conv | None, tuple[Conv, Conv, Conv]]:  # noqa: ANN401 - FasterNetResidual
        """`FasterNetResidual`: the optional strided projection and the block."""
        proj = None if len(list(b.proj.children())) == 0 else self.w.conv(b.proj[0], b.proj[1])
        return proj, self.fblock(b.block)

    def fnet(self, f: Any) -> dict[str, Any]:  # noqa: ANN401 - FeatureNetFasterNet
        """FasterNet-T0 stages and the FPN."""
        bb = f.backbone
        stages = []
        for i in range(bb.num_stages):
            st = getattr(bb, f"stages_{i}")
            down = None if i == 0 else self.w.conv(st.downsample.reduction, st.downsample.norm)
            stages.append((down, [self.fblock(b) for b in st.blocks]))
        return {
            "embed": self.w.conv(bb.patch_embed.proj, bb.patch_embed.norm),
            "stages": stages,
            "fpn": [self.fpn(m) for m in (f.fpn_layer4, f.fpn_layer3, f.fpn_layer2)],
            "out": self.blk(f.out_conv),
        }

    def fpn(self, m: Any) -> tuple[Any, Any]:  # noqa: ANN401 - FPNLayer
        """`FPNLayer`: the up-sampling transposed convolution and the merge convolution."""
        return self.blk(m.deconv), self.blk(m.conv)

    def att(self, m: Any) -> dict[str, Any]:  # noqa: ANN401 - AttentionModule
        """`AttentionModule`: 1 x 1 in / out and three depthwise (1 x k, k x 1) chains."""
        out: dict[str, Any] = {"c0": self.w.conv(m.conv0), "c3": self.w.conv(m.conv3), "chains": []}
        for a, b in (("conv0_1", "conv0_2"), ("conv1_1", "conv1_2"), ("conv2_1", "conv2_2")):
            out["chains"].append([self.dw(getattr(m, a)), self.dw(getattr(m, b))])
        return out

    def dw(self, c: Any) -> tuple[mx.array, mx.array, tuple[int, int]]:  # noqa: ANN401
        """A depthwise convolution `([kh, kw, C], bias, padding)`."""
        w, b, _ = self.w.dw(c)
        return w, b, (int(c.padding[0]), int(c.padding[1]))

    def agg(self, a: Any) -> dict[str, Any]:  # noqa: ANN401 - fasternet `Aggregation`
        """The 2-D cost aggregation."""
        return {
            "conv0": [self.resid(b) for b in a.conv0],
            "conv1": self.resid(a.conv1),
            "conv2": [self.resid(b) for b in a.conv2],
            "conv3": self.resid(a.conv3),
            "conv4": [self.resid(b) for b in a.conv4],
            "conv5": self.w.deconv(a.conv5[0], a.conv5[1]),
            "conv6": self.w.deconv(a.conv6[0], a.conv6[1]),
            "redir1": self.resid(a.redir1),
            "redir2": self.resid(a.redir2),
            "att": [self.att(a.att0), self.att(a.att2), self.att(a.att4)],
        }

    def gru(self, g: Any) -> dict[str, Any]:  # noqa: ANN401 - SelectiveConvGRU
        """The selective GRU: z / r of the 3 x 3 and 1 x 1 branches as one 3 x 3 convolution, the two q convolutions."""
        w = self.w
        small, large = g.small_gru, g.large_gru
        o, i = (int(n) for n in large.convz.weight.shape[:2])
        mods = (large.convz, large.convr, small.convz, small.convr)

        def wz() -> np.ndarray:
            ws = []
            for m in mods:
                a = m.weight.detach().float().numpy()
                if a.shape[2] == 1:  # a 1 x 1 kernel sits in the centre of a 3 x 3 one
                    a = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)))
                ws.append(a)
            return np.concatenate(ws).transpose(0, 2, 3, 1)

        def bz() -> np.ndarray:
            return np.concatenate([m.bias.detach().float().numpy() for m in mods])

        return {
            "conv0": w.conv(g.conv0[0]),
            "conv1": w.conv(g.conv1[0]),
            "zr": (w.t((4 * o, 3, 3, i), wz), w.t((4 * o,), bz), 1, 1),
            "q_large": w.conv(large.convq),
            "q_small": w.conv(small.convq),
        }


def _pblock(x: mx.array, b: tuple[Conv, Conv, Conv]) -> mx.array:
    """`FasterNetBlock`: partial 3 x 3 convolution on the first quarter of the channels, then the 1 x 1 MLP."""
    pc, m1, m2 = b
    k = x.shape[-1] // 4  # `n_div` 4
    y = mx.concatenate([_c(x[..., : pc[0].shape[-1]], pc)[..., :k], x[..., k:]], axis=-1)
    return x + _pw(_gelu(_pw(y, m1)), m2)


def _resid(x: mx.array, r: tuple[Conv | None, tuple[Conv, Conv, Conv]]) -> mx.array:
    proj, block = r
    return _pblock(x if proj is None else _c(x, proj), block)


def _blk(x: mx.array, m: tuple[Conv, bool, float | None, bool], *, up: bool = False) -> mx.array:
    c, inorm, slope, replicate = m
    y = _deconv(x, c) if up else _conv(x, c, replicate=replicate)
    return _act(bl.inorm(y) if inorm else y, slope)


def _fpn(low: mx.array, high: mx.array, m: tuple[Any, Any]) -> mx.array:
    return _blk(mx.concatenate([high, _blk(low, m[0], up=True)], axis=-1), m[1])


def _chain(x: mx.array, chain: list[tuple[mx.array, mx.array, tuple[int, int]]]) -> mx.array:
    for w, b, pad in chain:
        x = depthwise(x, w, b, (1, 1), pad, (1, 1))
    return x


def _attention(cost: mx.array, img: mx.array, m: dict[str, Any]) -> mx.array:
    a = _pw(img, m["c0"])
    total = a
    for chain in m["chains"]:
        total = total + _chain(a, chain)
    return _pw(total, m["c3"]) * cost


def _up(x: mx.array, c: Conv) -> mx.array:
    """The aggregation's transposed 3 x 3 convolution (stride 2, padding 1, output padding 1)."""
    w, b, s, p = c
    return mx.conv_transpose2d(x, w, stride=s, padding=p, output_padding=1) + b


class MlxLas2:
    """The LiteAnyStereo V2 network `net` (eval, float32 weights) in `dtype` (the name)."""

    def __init__(self, net: Any, dtype: str, max_disp: int, iters: int) -> None:  # noqa: ANN401 - LiteAnyStereoV2 / H
        """Copy the weights of `net` to MLX."""
        self.dtype = getattr(mx, dtype)
        self.depth = max_disp // 4
        self.iters = iters
        self.h = net.model_size == "h"
        rd = _Reader(self.dtype)
        self.fnet = rd.fnet(net.fnet)
        self.agg = rd.agg(net.cost_agg)
        self.stem_2 = [rd.blk(m) for m in net.stem_2]
        if self.h:
            self.levels, self.radius = int(net.corr_levels), int(net.corr_radius)
            self.cnet = [rd.w.conv(net.cnet.hidden_conv), rd.w.conv(net.cnet.input_conv)]
            self.cam = [rd.w.conv(net.cam.fc[0]), rd.w.conv(net.cam.fc[2])]
            self.sam = rd.w.conv(net.sam.conv)
            ub = net.update_block
            enc = ub.encoder
            self.enc = [rd.w.conv(getattr(enc, n)) for n in ("convc1", "convc2", "convd1", "convd2", "conv")]
            self.gru = rd.gru(ub.gru04)
            dh = ub.disp_head.conv
            self.head = (rd.w.conv(dh[0]), rd.fblock(dh[2].block), rd.fblock(dh[3].block), rd.w.conv(dh[4]))
            self.mask = [rd.w.conv(ub.mask[0]), rd.w.conv(ub.mask[2])]
            self.spx2 = (rd.blk(net.spx_2_gru.conv1), rd.blk(net.spx_2_gru.conv2))
            self.spx = rd.w.deconv(net.spx_gru)
            self._step = mx.compile(self._iteration)
            self._front_c = mx.compile(self._front_h)
            self._tail_c = mx.compile(self._tail_h)
        else:
            self.refine = [rd.blk(m) for m in net.refine_1]
            self.refine_2 = rd.fpn(net.refine_2)
            self.refine_3 = rd.w.deconv(net.refine_3.block[0])
            self._whole = mx.compile(self._forward)
        mx.eval(bl.arrays(self.__dict__))

    # features -----------------------------------------------------------------------------------------------------

    def _normalize(self, x: mx.array) -> mx.array:
        """A 0-255 NCHW image -> the normalized NHWC image in the run dtype."""
        x = x.transpose(0, 2, 3, 1) / 255.0
        mean, std = mx.array(MEAN), mx.array(STD)
        return ((x - mean) / std).astype(self.dtype)

    def _features(self, im: mx.array) -> list[mx.array]:
        """`FeatureNetFasterNet`: `[p2 (1/4), p3 (1/8), p4 (1/16), c5 (1/32)]`."""
        f = self.fnet
        x = _patch(im, f["embed"])
        outs = []
        for down, blocks in f["stages"]:
            if down is not None:
                x = _patch(x, down)
            for b in blocks:
                x = _pblock(x, b)
            outs.append(x)
        c2, c3, c4, c5 = outs
        p4 = _fpn(c5, c4, f["fpn"][0])
        p3 = _fpn(p4, c3, f["fpn"][1])
        p2 = _blk(_fpn(p3, c2, f["fpn"][2]), f["out"])
        return [tap("fnet", p2), p3, p4, c5]

    def _pair(self, iml: mx.array, imr: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        """The features of both images as one batch of two."""
        outs = self._features(mx.concatenate([iml, imr], axis=0))
        return [o[:1] for o in outs], [o[1:] for o in outs]

    def _stem(self, im: mx.array) -> mx.array:
        x = im
        for m in self.stem_2:
            x = _blk(x, m)
        return x

    # volume + aggregation -----------------------------------------------------------------------------------------

    def _aggregate(self, cost: mx.array, feats: list[mx.array]) -> mx.array:
        """`Aggregation` of the cost `[1, H, W, D]`; the left features gate three levels."""
        a = self.agg
        x = cost
        for r in a["conv0"]:
            x = _resid(x, r)
        x = tap("cost_agg.att0", _attention(x, feats[0], a["att"][0]))
        conv1 = _resid(x, a["conv1"])
        conv2 = conv1
        for r in a["conv2"]:
            conv2 = _resid(conv2, r)
        conv2 = tap("cost_agg.att2", _attention(conv2, feats[1], a["att"][1]))
        conv4 = _resid(conv2, a["conv3"])
        for r in a["conv4"]:
            conv4 = _resid(conv4, r)
        conv4 = tap("cost_agg.att4", _attention(conv4, feats[2], a["att"][2]))
        conv5 = bl.relu(_up(conv4, a["conv5"]) + _resid(conv2, a["redir2"]))
        return tap("cost_agg", bl.relu(_up(conv5, a["conv6"]) + _resid(x, a["redir1"])))

    def _regress(self, cv: mx.array) -> mx.array:
        """Softmax over the hypotheses and their expectation, float32: `[1, H, W, 1]`."""
        prob = mx.softmax(cv.astype(mx.float32), axis=-1)
        return (prob * mx.arange(self.depth, dtype=mx.float32)).sum(axis=-1, keepdims=True)

    @staticmethod
    def _upsample(disp: mx.array, xspx: mx.array) -> mx.array:
        return _convex_upsample(disp[0, :, :, 0] * 4.0, xspx)

    # S / M / L ------------------------------------------------------------------------------------------------------

    def _forward(self, left: mx.array, right: mx.array) -> mx.array:
        iml, imr = self._normalize(left), self._normalize(right)
        fl, fr = self._pair(iml, imr)
        vol = gwc_volume(fl[0], fr[0], self.depth, 1)  # [1, D, H, W, 1]
        cost = vol[..., 0].transpose(0, 2, 3, 1)
        disp = self._regress(self._aggregate(cost, fl))
        x = _blk(fl[0], self.refine[0])
        x = _blk(x, self.refine[1])
        x = _fpn(x, self._stem(iml), self.refine_2)
        xspx = bl.deconv(x, self.refine_3)
        return self._upsample(disp, xspx)

    # H ----------------------------------------------------------------------------------------------------------------

    def _front_h(self, left: mx.array, right: mx.array) -> tuple[mx.array, ...]:
        iml, imr = self._normalize(left), self._normalize(right)
        stem = self._stem(iml)
        fl, fr = self._pair(iml, imr)
        vol = gwc_volume(fl[0], fr[0], self.depth, GROUPS)  # [1, D, H, W, G]
        cost = vol.mean(axis=-1).transpose(0, 2, 3, 1)
        disp = self._regress(self._aggregate(cost, fl))
        h = mx.tanh(_c(fl[0], self.cnet[0]))
        inp = bl.relu(_c(fl[0], self.cnet[1]))
        avg = _c(fixed_mean(inp.astype(mx.float32), (1, 2)).astype(inp.dtype), self.cam[0])
        mxp = _c(inp.max(axis=(1, 2), keepdims=True), self.cam[0])
        fc = lambda t: _c(bl.relu(t), self.cam[1])  # noqa: E731 - the shared second convolution
        inp = mx.sigmoid(fc(avg) + fc(mxp)) * inp
        sa = mx.concatenate([inp.mean(axis=-1, keepdims=True), inp.max(axis=-1, keepdims=True)], axis=-1)
        att = mx.sigmoid(_c(sa, self.sam))
        return fl[0], fr[0], vol, disp, h, inp, att, stem

    def _gru_h(self, att: mx.array, h: mx.array, x: mx.array) -> mx.array:
        g = self.gru
        x = bl.relu(_c(x, g["conv0"]))
        hx = bl.relu(_c(mx.concatenate([x, h], axis=-1), g["conv1"]))
        zr = mx.sigmoid(_c(hx, g["zr"]))
        k = h.shape[-1]
        zl, rl, zs, rs = (zr[..., i * k : (i + 1) * k] for i in range(4))
        ql = mx.tanh(_c(mx.concatenate([rl * h, x], axis=-1), g["q_large"]))
        qs = mx.tanh(_c(mx.concatenate([rs * h, x], axis=-1), g["q_small"]))
        small = h + zs * (qs - h)
        large = h + zl * (ql - h)
        return small * att + large * (1 - att)

    def _iteration(self, h: mx.array, disp: mx.array, inp: mx.array, att: mx.array, *lookups: mx.array) -> tuple:
        """One update: the lookups around `disp` (float32), the motion encoder, the GRU, the disparity head."""
        corr = bl.GeoLookup.lookup(disp, list(lookups)).astype(self.dtype)
        dh = disp.astype(self.dtype)
        c1, c2, d1, d2, cv = self.enc
        cor = bl.relu(_c(bl.relu(_c(corr, c1)), c2))
        flo = bl.relu(_c(bl.relu(_c(dh, d1)), d2))
        motion = mx.concatenate([bl.relu(_c(mx.concatenate([cor, flo], axis=-1), cv)), dh], axis=-1)
        h = self._gru_h(att, h, mx.concatenate([inp, motion], axis=-1))
        c_in, b1, b2, c_out = self.head
        y = _pblock(_pblock(bl.relu(_c(h, c_in)), b1), b2)
        return h, disp + _c(y, c_out).astype(mx.float32)

    def _tail_h(self, h: mx.array, disp: mx.array, stem: mx.array) -> mx.array:
        mask = 0.25 * bl.relu(_c(bl.relu(_c(h, self.mask[0])), self.mask[1]))
        x = _blk(mask, self.spx2[0], up=True)
        x = _blk(mx.concatenate([x, stem], axis=-1), self.spx2[1])
        return self._upsample(disp, bl.deconv(x, self.spx))

    def _run_h(self, left: mx.array, right: mx.array) -> mx.array:
        f1, f2, vol, disp, h, inp, att, stem = self._front_c(left, right)
        mx.eval(f1, f2, vol, disp, h, inp, att, stem)
        c = f1.shape[-1]
        lookups = bl.GeoLookup(f1 * (1.0 / c), f2, vol, self.levels, self.radius, self.dtype).state()
        del vol
        mx.eval(lookups)
        for _ in range(self.iters):
            h, disp = self._step(h, disp, inp, att, *lookups)
            mx.async_eval(h, disp)
        out = self._tail_c(h, disp, stem)
        mx.eval(out)
        return out

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """Disparity `[1, H, W]` (float32) of a padded 0-255 float32 pair `[1, 3, H, W]` (multiples of 32)."""
        if self.h:
            return self._run_h(left, right)
        return self._whole(left, right)
