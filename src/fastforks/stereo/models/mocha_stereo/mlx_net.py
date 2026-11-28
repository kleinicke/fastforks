"""MoCha-Stereo on Apple MLX, written in `mlx.core` operations (`MlxMocha(net, dtype, iters, mccv)`).

The maths of `net/inference.py`'s `forward_fast`, channels last. The IGEV frame (`igev_blocks.mlx_stereo.MlxIgevBase`)
holds the 1/4 stems, the group-wise volume with its gate and hourglass, the geometry / correlation lookups and the
convex upsampling; this module adds what differs:

- the EfficientNetV2-L trunk (`tf_` variant: SiLU, squeeze-excite, TensorFlow "same" padding for the stride-2 convs)
  with the instance-norm up-sampling merges;
- the motif channel correlation volume (V1; V2 feeds the plain left features to the hourglass);
- the LSTM update (the four gate convolutions as one, their biases in the context; Mogrifier at 1/16, upstream's
  "cell = previous hidden state" quirk) in place of the GRU;
- REMP, the refinement at full resolution (fp32 warp and residual).

Instance-norm statistics, softmaxes, the disparity state, the warp and the residual are float32; the rest runs in the
run dtype.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.shared import mlx_port
from fastforks.shared.igev_blocks import mlx_blocks as bl
from fastforks.shared.igev_blocks import mlx_stereo
from fastforks.shared.igev_blocks.mlx_stereo import MlxIgevBase

__all__ = ["LAYOUT", "SOURCES", "MlxMocha"]

LAYOUT = "mocha_stereo-v1"  # bump on any change of the converted arrays (names, shapes, folds)
SOURCES = (Path(__file__), Path(bl.__file__), Path(mlx_stereo.__file__))
F32 = mx.float32
Conv = bl.Conv


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _same(x: mx.array, k: int, s: int) -> mx.array:
    """The `pad_same` of timm: TensorFlow "same" padding (the extra pixel at the bottom / right)."""
    h, w = x.shape[1:3]
    ph = max((-(-h // s) - 1) * s + k - h, 0)
    pw = max((-(-w // s) - 1) * s + k - w, 0)
    if ph or pw:
        x = mx.pad(x, [(0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)])
    return x


def _pw(x: mx.array, c: Conv) -> mx.array:
    """A 1 x 1 convolution as a matrix product."""
    w, b = c[0], c[1]
    return mx.addmm(b, x, w.reshape(w.shape[0], w.shape[-1]).T)


def _cv(x: mx.array, c: Conv) -> mx.array:
    """A convolution of the trunk: "same" padding for stride 2, 1 x 1 as a matrix product."""
    w, b, stride, pad = c
    if w.shape[1] == 1 and w.shape[2] == 1 and stride == 1:
        return _pw(x, c)
    if stride == 2:  # noqa: PLR2004
        x = _same(x, w.shape[1], 2)
        pad = 0
    return mx.conv2d(x, w, stride=stride, padding=pad) + b


def _dwc(x: mx.array, d: tuple[mx.array, mx.array, int]) -> mx.array:
    w, b, stride = d
    if stride == 2:  # noqa: PLR2004
        return bl.depthwise(_same(x, w.shape[0], 2), w, b, (2, 2), (0, 0), (1, 1))
    return bl.depthwise(x, w, b, (1, 1), (w.shape[0] // 2, w.shape[1] // 2), (1, 1))


def _block(x: mx.array, m: tuple[Any, ...]) -> mx.array:
    kind = m[0]
    if kind == "cn":
        y = _silu(_cv(x, m[1]))
        return x + y if m[2] else y
    if kind == "er":
        y = _cv(_silu(_cv(x, m[1])), m[2])
        return x + y if m[3] else y
    _, pw, dw, se, pwl, skip = m
    y = _silu(_dwc(_silu(_cv(x, pw)), dw))
    s = _pw(_silu(_pw(y.astype(F32).mean(axis=(1, 2), keepdims=True).astype(y.dtype), se[0])), se[1])
    y = _cv(y * mx.sigmoid(s), pwl)
    return x + y if skip else y


def _up(x: mx.array, rem: mx.array, m: tuple[Any, Any]) -> mx.array:
    """`Conv2x_IN` (transposed, concatenated): the pair is padded to 32s, so the sizes match."""
    return bl.basic(mx.concatenate([bl.basic(x, m[0], transposed=True), rem], axis=-1), m[1])


def _trunk(x: mx.array, f: dict[str, Any]) -> list[mx.array]:
    """`Feature`: `[x4 (128), x8 (192), x16 (448), x32 (384)]` of an NHWC image."""
    x = _silu(_cv(x, f["stem"]))
    outs = []
    for i, blocks in enumerate(f["blocks"]):
        for m in blocks:
            x = _block(x, m)
        outs.append(mlx_port.tap(f"feature.block{i}", x))
    _, x4, x8, x16, x32 = outs
    x16 = _up(x32, x16, f["up"][0])
    x8 = _up(x16, x8, f["up"][1])
    x4 = mlx_port.tap("feature.conv4", bl.basic(_up(x8, x4, f["up"][2]), f["conv4"]))
    return [x4, x8, x16, x32]


def _lstm(h: mx.array, ctx: mx.array, x: mx.array, m: tuple[Conv, tuple[Conv, Conv] | None]) -> mx.array:
    """`update.LSTM` with the merged gate convolution (`ctx` holds the context and the gate biases: i, f, c~, o)."""
    hm = h
    if m[1] is not None and x.shape[-1] == h.shape[-1]:  # Mogrifier (lstm16 only)
        q, r = m[1]
        for i in range(5):
            if i % 2 == 0:
                x = 2 * mx.sigmoid(bl.conv(hm, q)) * x
            else:
                hm = 2 * mx.sigmoid(bl.conv(x, r)) * hm
    g = bl.conv(mx.concatenate([hm, x], axis=-1), m[0]) + ctx
    k = h.shape[-1]
    i, f, c, o = (g[..., j * k : (j + 1) * k] for j in range(4))
    ct = h * mx.sigmoid(f) + mx.sigmoid(i) * mx.tanh(c)  # upstream: the cell input is the previous hidden state
    return mx.sigmoid(o) * mx.tanh(ct)


def _box3(x: mx.array) -> mx.array:
    """`F.avg_pool2d(x, 3, 1, 1)` (zeros counted) of an NHWC map."""
    h, w = x.shape[1:3]
    p = mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)])
    return sum(p[:, i : i + h, j : j + w] for i in range(3) for j in range(3)) / 9.0


def _warp(img: mx.array, disp: mx.array) -> mx.array:
    """`warp.disp_warp(img, disp)[0]`: bilinear, border padding, `align_corners=False` of the normalised grid (fp32)."""
    _, h, w, c = img.shape
    ys = mx.clip(mx.arange(h, dtype=F32) * (h / (h - 1)) - 0.5, 0, h - 1)
    y0 = mx.floor(ys)
    wy = (ys - y0)[:, None, None]
    y0i = y0.astype(mx.int32)
    y1i = mx.minimum(y0i + 1, h - 1)
    rows = img[0][y0i] * (1 - wy) + img[0][y1i] * wy  # [H, W, C]
    xs = mx.clip((mx.arange(w, dtype=F32)[None, :] - disp[0]) * (w / (w - 1)) - 0.5, 0, w - 1)
    x0 = mx.floor(xs)
    wx = (xs - x0)[..., None]
    x0i = x0.astype(mx.int32)
    x1i = mx.minimum(x0i + 1, w - 1)
    a = mx.take_along_axis(rows, mx.broadcast_to(x0i[..., None], (h, w, c)), axis=1)
    b = mx.take_along_axis(rows, mx.broadcast_to(x1i[..., None], (h, w, c)), axis=1)
    return (a * (1 - wx) + b * wx)[None]


def _dil(x: mx.array, c: Conv, dilation: int) -> mx.array:
    w, b, stride, pad = c
    return mx.conv2d(x, w, stride=stride, padding=pad, dilation=dilation) + b


def _leaky2(x: mx.array) -> mx.array:
    return mx.maximum(x, 0.2 * x)


# weights --------------------------------------------------------------------------------------------------------------


def _blocks(w: bl.Weights, f: Any) -> list[list[tuple[Any, ...]]]:  # noqa: ANN401 - extractor.Feature
    def one(m: Any) -> tuple[Any, ...]:  # noqa: ANN401
        if hasattr(m, "conv_pw"):
            se = (w.conv(m.se.conv_reduce), w.conv(m.se.conv_expand))
            return ("ir", w.conv(m.conv_pw, m.bn1), w.dw(m.conv_dw, m.bn2), se, w.conv(m.conv_pwl, m.bn3), m.has_skip)
        if hasattr(m, "conv_exp"):
            return ("er", w.conv(m.conv_exp, m.bn1), w.conv(m.conv_pwl, m.bn2), m.has_skip)
        return ("cn", w.conv(m.conv, m.bn1), m.has_skip)

    return [[one(b) for stage in getattr(f, f"block{i}") for b in stage] for i in range(5)]


def _rconv(w: bl.Weights, m: Any) -> tuple[Conv, int]:  # noqa: ANN401 - feature.BasicConv
    """A REMP `BasicConv` (batch norm folded) and its dilation."""
    return w.conv(m.conv, m.bn), int(m.conv.dilation[0])


class MlxMocha(MlxIgevBase):
    """`forward_fast` of `net` (a loaded `Mocha`, float32 weights) in `dtype` (the name), `iters` updates."""

    def __init__(self, net: Any, dtype: str, iters: int, mccv: bool) -> None:  # noqa: ANN401, FBT001 - `Mocha`
        """Copy the weights of `net` to MLX (the frame's `__init__` is not used: the trunk and the update differ)."""
        self.dtype, self.iters, self.mccv = getattr(mx, dtype), iters, mccv
        self.depth, self.radius, self.levels = net.args.max_disp // 4, net.args.corr_radius, net.args.corr_levels
        w = bl.Weights(self.dtype)
        f = net.feature
        self.trunk: dict[str, Any] = {
            "stem": w.conv(f.conv_stem, f.bn1),
            "blocks": _blocks(w, f),
            "up": [w.conv2x(m) for m in (f.deconv32_16, f.deconv16_8, f.deconv8_4)],
            "conv4": w.basic(f.conv4),
        }
        self.stem_2 = (w.basic(net.stem_2[0]), w.conv(net.stem_2[1]))
        self.stem_4 = (w.basic(net.stem_4[0]), w.conv(net.stem_4[1]))
        self.conv, self.desc = w.basic(net.conv), w.conv(net.desc)
        self.classifier = w.conv(net.classifier)
        self.corr_stem, self.corr_att = w.basic(net.corr_stem), w.att(net.corr_feature_att)
        self.hg = w.hourglass(net.cost_agg)
        if mccv:
            m = net.mccv
            self.camp = [
                (w.conv(m.sw_8x), w.basic(m.Conv3d_layer_8x)),
                (w.conv(m.sw_16x), w.basic(m.Conv3d_layer_16x)),
            ]
        ub = net.update_block
        enc = ub.encoder
        self.enc = [w.conv(getattr(enc, n)) for n in ("convc1", "convc2", "convd1", "convd2", "conv")]
        self.head = (w.conv(ub.disp_head.conv1), w.conv(ub.disp_head.conv2))
        self.mask = w.conv(ub.mask_feat_4[0])
        self.spx2, self.spx = w.conv2x(net.spx_2_gru), w.deconv(net.spx_gru[0])
        self.cnet = w.context(net.cnet, [])
        self.zqr, self.lstm = [], []
        for conv, g in zip(net.context_zqr_convs, (ub.lstm04, ub.lstm08, ub.lstm16), strict=True):
            gates = (g.conv_it, g.conv_ft, g.conv_c_t, g.conv_ot)
            o, i, kh, kw = (int(v) for v in g.conv_it.weight.shape)
            wz = w.t(
                (int(conv.weight.shape[0]), kh, kw, int(conv.weight.shape[1])),
                lambda conv=conv: conv.weight.detach().float().numpy().transpose(0, 2, 3, 1),
            )
            bz = w.t(
                (4 * o,),
                lambda conv=conv, gates=gates: (
                    conv.bias.detach().float().numpy()
                    + np.concatenate([c.bias.detach().float().numpy() for c in gates])
                ),
            )
            self.zqr.append((wz, bz, 1, 1))
            w4 = w.t(
                (4 * o, kh, kw, i),
                lambda gates=gates: np.concatenate([c.weight.detach().float().numpy() for c in gates]).transpose(
                    0, 2, 3, 1
                ),
            )
            mog = (w.conv(g.m.Q), w.conv(g.m.R)) if g.conv_it.in_channels == 2 * g.conv_it.out_channels else None
            self.lstm.append(((w4, mx.zeros((4 * o,), self.dtype), 1, 1), mog))
        r = net.REMP
        self.remp: dict[str, Any] = {
            "c1": w.conv(r.conv1[0], r.conv1[1]),
            "c2": w.conv(r.conv2[0], r.conv2[1]),
            "start": _rconv(w, r.conv_start),
            "lfe": [w.conv(r.LFE[0]), w.conv(r.LFE[2])],
            "lmc": [w.conv(r.LMC[i]) for i in (0, 1, 3)],
            "final": w.conv(r.final_conv),
            "unet": {
                n: _rconv(w, m) if n.endswith("a") and n.startswith("conv") else w.conv2x(m)
                for n, m in r.RefinementBlock.named_children()
            },
        }
        mx.eval(bl.arrays(self.__dict__))
        self._step = mx.compile(self._iteration)
        self._volume = mx.compile(self._cost)

    # pieces -----------------------------------------------------------------------------------------------------------

    def _camp(self, fl: list[mx.array], fr: list[mx.array]) -> list[mx.array]:
        """`Mca_Camp.forward` for the levels the hourglass reads: `[None, 1/8, 1/16, fl[3]]` (the first unused)."""
        out = [fl[0]]
        for i, (sw, c3) in enumerate(self.camp, 1):
            x = mx.concatenate([fl[i], fr[i]], axis=-1).astype(F32)
            nf = (x - _box3(x.sum(axis=-1, keepdims=True))).astype(self.dtype)
            motif = mx.softmax(bl.conv(nf, sw).astype(F32), axis=-1).astype(self.dtype)  # [1, H, W, 4]
            camp = fl[i].transpose(0, 3, 1, 2)[..., None] * motif[:, None]  # [1, C, H, W, 4]
            out.append(bl.basic(camp, c3)[..., 0].transpose(0, 2, 3, 1))
        return [*out, fl[3]]

    def _context(self, im: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        context = bl.context(im, self.cnet)
        return [n for n, _ in context], [bl.conv(c[0], z) for (_, c), z in zip(context, self.zqr, strict=True)]

    def _iteration(self, *state: mx.array) -> tuple[mx.array, ...]:
        """One update (`LSTMMultiUpdateBlock`, three levels) and the disparity step."""
        net0, net1, net2, disp = state[:4]
        ctx, lookups = state[4:7], list(state[7:])
        net2 = _lstm(net2, ctx[2], bl.pool2x(net1), self.lstm[2])
        x = mx.concatenate([bl.pool2x(net0), bl.interp(net2, net1.shape[1:3])], axis=-1)
        net1 = _lstm(net1, ctx[1], x, self.lstm[1])
        x = mx.concatenate([self._motion(disp, lookups), bl.interp(net1, net0.shape[1:3])], axis=-1)
        net0 = _lstm(net0, ctx[0], x, self.lstm[0])
        return net0, net1, net2, disp + self._delta(net0)

    def _rb(self, x: mx.array, m: tuple[Conv, bool, bool], *, up: bool = False) -> mx.array:
        """A REMP `BasicConv` (batch norm folded, ReLU)."""
        return bl.relu(bl.deconv(x, m[0]) if up else bl.conv(x, m[0]))

    def _c2x(self, x: mx.array, rem: mx.array, m: tuple[Any, Any], *, up: bool) -> mx.array:
        """A REMP `Conv2x` (concatenated)."""
        return self._rb(mx.concatenate([self._rb(x, m[0], up=up), rem], axis=-1), m[1])

    def _unet(self, x: mx.array) -> mx.array:
        u = self.remp["unet"]
        rem0 = x
        x = bl.relu(_dil(x, *u["conv1a"]))
        rem1 = x
        x = bl.relu(_dil(x, *u["conv2a"]))
        rem2 = x
        x = bl.relu(_dil(x, *u["conv3a"]))
        rem3 = x
        x = bl.relu(_dil(x, *u["conv4a"]))
        rem4 = x
        x = self._c2x(x, rem3, u["deconv4a"], up=True)
        rem3 = x
        x = self._c2x(x, rem2, u["deconv3a"], up=True)
        rem2 = x
        x = self._c2x(x, rem1, u["deconv2a"], up=True)
        rem1 = x
        x = self._c2x(x, rem0, u["deconv1a"], up=True)
        rem0 = x
        x = self._c2x(x, rem1, u["conv1b"], up=False)
        rem1 = x
        x = self._c2x(x, rem2, u["conv2b"], up=False)
        rem2 = x
        x = self._c2x(x, rem3, u["conv3b"], up=False)
        rem3 = x
        x = self._c2x(x, rem4, u["conv4b"], up=False)
        x = self._c2x(x, rem3, u["deconv4b"], up=True)
        x = self._c2x(x, rem2, u["deconv3b"], up=True)
        x = self._c2x(x, rem1, u["deconv2b"], up=True)
        return self._c2x(x, rem0, u["deconv1b"], up=True)

    def _refine(self, disp: mx.array, left: mx.array, right: mx.array) -> mx.array:
        """`remp`: the correction of the full-resolution disparity `[1, H, W, 1]` (fp32) by REMP."""
        r = self.remp
        ref = mx.concatenate([_warp(right, disp[..., 0]) - left, left], axis=-1).astype(self.dtype)
        x = mx.concatenate(
            [_leaky2(bl.conv(ref, r["c1"])), _leaky2(bl.conv(disp.astype(self.dtype), r["c2"]))], axis=-1
        )
        x = bl.relu(_dil(x, *r["start"]))
        x = self._unet(x)
        low = mx.sigmoid(
            bl.conv(
                bl.relu(bl.conv(x.astype(F32).mean(axis=(1, 2), keepdims=True).astype(self.dtype), r["lfe"][0])),
                r["lfe"][1],
            )
        )
        m = bl.conv(bl.relu(bl.conv(bl.conv(x, r["lmc"][0]), r["lmc"][1])), r["lmc"][2])
        motif = mx.sigmoid(m)
        x = bl.conv((1 - motif) * low + motif * x, r["final"])
        return -mx.maximum(disp + x.astype(F32), 0)

    def __call__(self, left: mx.array, right: mx.array) -> mx.array:
        """Disparity `[1, H, W]` (float32) of a padded float32 pair `[1, 3, H, W]` (multiples of 32)."""
        imf1, imf2 = (2 * (x / 255.0) - 1.0 for x in (left.transpose(0, 2, 3, 1), right.transpose(0, 2, 3, 1)))
        im1, im2 = imf1.astype(self.dtype), imf2.astype(self.dtype)
        nets, constants = self._context(im1)  # first: its transients end before the volumes exist
        mx.eval(nets, constants)
        fr = _trunk(im2, self.trunk)
        match_r = self._match(mx.concatenate([fr[0], self._stem4(im2)[1]], axis=-1))
        mx.eval(match_r, fr[1:3] if self.mccv else [])
        fl = _trunk(im1, self.trunk)
        stem_2x, stem_4x = self._stem4(im1)
        fl[0] = mx.concatenate([fl[0], stem_4x], axis=-1)
        match_l = self._match(fl[0])
        mx.eval(match_l, stem_2x, fl)
        feats = self._camp(fl, fr) if self.mccv else fl
        del fr
        mx.eval(feats)
        lookups, disp, _ = self._geometry(match_l, match_r, feats)
        del fl, feats, match_l, match_r
        state = (*nets, disp)
        for _ in range(self.iters):
            state = self._step(*state, *constants, *lookups)
            mx.eval(state)  # one step in flight: the lagged evaluation raised the peak without a measurable gain
        net0, disp = state[0], state[-1]
        mask = bl.relu(bl.conv(net0, self.mask))
        x = bl.basic(mx.concatenate([bl.basic(mask, self.spx2[0], transposed=True), stem_2x], axis=-1), self.spx2[1])
        prob = mx.softmax(bl.deconv(x, self.spx).astype(F32), axis=-1)  # [1, 4H, 4W, 9]
        up = bl.context_upsample(disp[0, :, :, 0] * 4.0, prob)[..., None]  # [1, 4H, 4W, 1]
        out = (up + self._refine(up, imf1, imf2))[..., 0]
        mx.eval(out)
        return out
