"""The PP-OCRv5 networks on Apple MLX, hand-written (`fastforks.shared.mlx_conv`): NHWC, batch norms folded.

`Detector` (DB text detector: PP-HGNetV2-B4 + LKPAN + IntraCL + local-refinement head for the server model, PP-LCNetV3 +
RSE-FPN for the mobile one) and `Recognizer` (the same backbones, SVTR neck and CTC head) follow `net/`. Every weight is
read through the conversion cache; the folds happen in the conversion (float64 numpy), none in a cache hit:

- batch norms go into the convolutions before them (the biasless `ConvBN`s) and into the transposed convolutions;
- PP-LCNetV3's learnable affine blocks (`s x + b`) go into the convolution before them, and a depthwise layer's
  second one into the pointwise convolution after it where no SE sits between (a 1 x 1 convolution has no zero
  padding, so `W (a x + c) = a W x + c W 1` everywhere; `ocr/models/ppocrv5/model.py:fold_affine`);
- the server detector in float16 runs its neck scaled by `1 / FP16_NECK_SCALE` (activations reach ~1.5e6, past float16)
  and the head's first convolution takes the factor back (`Detector.scale_neck`); the biases and the IntraCL batch
  norm shifts scale with it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, fixed_mean, mx, runtime_scalar
from fastforks.shared import mlx_conv
from fastforks.shared.mlx_skeleton import class_name
from fastforks.shared.swin_sr import mlx_net as swin

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["LAYOUT", "SOURCES", "Detector", "Recognizer"]

LAYOUT = "ppocrv5-v1"
SOURCES = (Path(__file__), Path(mlx_conv.__file__), Path(__file__).with_name("net") / "layers.py")
NECK_SCALE = 256.0  # = model.FP16_NECK_SCALE


def _relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _hardswish(x: mx.array) -> mx.array:
    return x * mx.clip(x + 3, 0, 6) * (1 / 6)


def _hardsigmoid(x: mx.array, slope: float) -> mx.array:
    return mx.clip(x * slope + 0.5, 0, 1)


def _up(x: mx.array, f: int) -> mx.array:
    """Nearest-neighbour upsampling of the NHWC map by `f`."""
    n, h, w, c = x.shape
    return mx.broadcast_to(x[:, :, None, :, None, :], (n, h, f, w, f, c)).reshape(n, h * f, w * f, c)


def _scalar(v: Callable[[], float], dtype: mx.Dtype) -> mx.array:
    return swin.derived((1,), dtype, lambda: np.array([v()]))


def _act(layer: Any) -> Callable[[mx.array], mx.array] | None:  # noqa: ANN401 - a torch module
    return {"ReLU": _relu, "SiLU": _silu}.get(class_name(layer))


class _Conv(mlx_conv.Conv):
    """An `nn.Conv2d` with everything that can fold into it folded (see the module docstring).

    `bn`: the batch norm after it. `wscale` / `bscale`: the weights / the folded bias times these. `post`: the
    `LearnableAffineBlock` after it (`s x + b`); `pre`: the one before it (`a x + c`, a dense convolution only).
    """

    def __init__(  # noqa: PLR0913
        self,
        layer: Any,  # noqa: ANN401 - torch modules
        dtype: mx.Dtype,
        *,
        bn: Any = None,  # noqa: ANN401
        wscale: float = 1.0,
        bscale: float = 1.0,
        post: Any = None,  # noqa: ANN401
        pre: Any = None,  # noqa: ANN401
    ) -> None:
        """The arrays of `layer` (float32, or the meta skeleton on a cache hit)."""
        w = layer.weight
        has_bias = layer.bias is not None or bn is not None or post is not None or pre is not None
        memo: list[tuple[np.ndarray, np.ndarray]] = []

        def fold() -> tuple[np.ndarray, np.ndarray]:
            if memo:
                return memo[0]
            wd = w.detach().double().numpy()
            bd = np.zeros(wd.shape[0]) if layer.bias is None else layer.bias.detach().double().numpy()
            if bn is not None:
                k = bn.weight.detach().double().numpy() / np.sqrt(bn.running_var.detach().double().numpy() + bn.eps)
                wd = wd * k[:, None, None, None]
                bd = bd * k + bn.bias.detach().double().numpy() - bn.running_mean.detach().double().numpy() * k
            wd, bd = wd * wscale, bd * bscale
            if post is not None:
                s, c = float(post.scale.detach()), float(post.bias.detach())
                wd, bd = wd * s, bd * s + c
            if pre is not None:
                a, c = float(pre.scale.detach()), float(pre.bias.detach())
                bd = bd + c * wd.sum((1, 2, 3))
                wd = wd * a
            memo.append((wd.transpose(0, 2, 3, 1), bd))
            return memo[0]

        co, ci, kh, kw = (int(n) for n in w.shape)
        self.w = swin.derived((co, kh, kw, ci), dtype, lambda: fold()[0])
        self.b = swin.derived((co,), dtype, lambda: fold()[1]) if has_bias else None
        self.stride, self.padding = mlx_conv._pair(layer.stride), mlx_conv._pad(layer.padding)  # noqa: SLF001
        self.dilation, self.groups = mlx_conv._pair(layer.dilation), int(layer.groups)  # noqa: SLF001
        self.depthwise = self.groups > 1 and ci == 1 and co == self.groups and kh * kw > 1
        self.gemm = self.groups == 1 and kh * kw == 1 and self.stride == (1, 1) and self.padding == (0, 0)
        self.wm = self.w.reshape(co, ci).T if self.gemm else None


def _cbn(layer: Any, dtype: mx.Dtype, **kw: Any) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - torch module
    """`ConvBN`: convolution, batch norm folded, activation."""
    conv, act = _Conv(layer.conv, dtype, bn=layer.bn, **kw), _act(layer.act)
    return (lambda x: act(conv(x))) if act else conv


class _Deconv:
    """`nn.ConvTranspose2d(k=2, stride=2)` (+ the batch norm after it, folded): one GEMM, then a pixel shuffle."""

    def __init__(self, layer: Any, dtype: mx.Dtype, *, bn: Any = None) -> None:  # noqa: ANN401 - torch modules
        """The arrays of `layer` (float32, or the meta skeleton on a cache hit)."""
        ci, co = (int(n) for n in layer.weight.shape[:2])
        memo: list[tuple[np.ndarray, np.ndarray]] = []

        def fold() -> tuple[np.ndarray, np.ndarray]:
            if memo:
                return memo[0]
            wd = layer.weight.detach().double().numpy()  # [ci, co, 2, 2]
            bd = np.zeros(co) if layer.bias is None else layer.bias.detach().double().numpy()
            if bn is not None:
                k = bn.weight.detach().double().numpy() / np.sqrt(bn.running_var.detach().double().numpy() + bn.eps)
                wd = wd * k[None, :, None, None]
                bd = bd * k + bn.bias.detach().double().numpy() - bn.running_mean.detach().double().numpy() * k
            memo.append((wd.transpose(0, 2, 3, 1).reshape(ci, 4 * co), np.tile(bd, 4)))
            return memo[0]

        self.co = co
        self.w = swin.derived((ci, 4 * co), dtype, lambda: fold()[0])
        self.b = swin.derived((4 * co,), dtype, lambda: fold()[1])

    def __call__(self, x: mx.array) -> mx.array:
        """The transposed convolution of the NHWC map `x`."""
        n, h, w, _ = x.shape
        y = swin.dense(x, self.w, self.b).reshape(n, h, w, 2, 2, self.co)
        return y.transpose(0, 1, 3, 2, 4, 5).reshape(n, 2 * h, 2 * w, self.co)


class _Affine:
    """A `LearnableAffineBlock`'s `scale * x + bias` (scalars in the run dtype)."""

    def __init__(self, lab: Any, dtype: mx.Dtype) -> None:  # noqa: ANN401 - torch module
        self.s = _scalar(lambda: float(lab.scale.detach()), dtype)
        self.b = _scalar(lambda: float(lab.bias.detach()), dtype)
        self.values: tuple[float, float] | None = None  # `s`, `b` read back, on the first call

    def __call__(self, x: mx.array) -> mx.array:
        # as captured arrays `mx.compile` writes them into the Metal code: one library per block instead of one for all
        if self.values is None:
            self.values = (self.s.item(), self.b.item())
        s, b = self.values
        return x * runtime_scalar(s, self.s.dtype) + runtime_scalar(b, self.b.dtype)


def _se(layer: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - torch module
    """The squeeze-excitation gate `x * hardsigmoid(conv2(relu(conv1(mean x))))`."""
    c1, c2, slope = _Conv(layer.conv1, dtype), _Conv(layer.conv2, dtype), float(layer.slope)

    def run(x: mx.array) -> mx.array:
        # summed in float32: MLX accumulates a float16 mean in float16, which overflows on larger images (NaN maps)
        s = c2(_relu(c1(fixed_mean(x.astype(mx.float32), (1, 2)).astype(x.dtype))))
        return x * _hardsigmoid(s, slope)

    return run


def _lc_block(block: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - torch module
    """PP-LCNetV3's `_LCBlock`: depthwise rep layer, SE, pointwise rep layer."""
    dw, pw = block.dw_conv, block.pw_conv
    has_se = class_name(block.se) != "Identity"
    fold_act = not has_se and dw.act_lab is not None  # the depthwise activation's affine goes into the pointwise conv
    dconv = _Conv(dw.conv, dtype, post=dw.lab)
    pconv = _Conv(pw.conv, dtype, post=pw.lab, pre=dw.act_lab if fold_act else None)
    dact = _Affine(dw.act_lab, dtype) if dw.act_lab is not None and not fold_act else None
    pact = _Affine(pw.act_lab, dtype)
    se = _se(block.se, dtype) if has_se else None
    dw_act = dw.act_lab is not None

    def run(x: mx.array) -> mx.array:
        y = dconv(x)
        if dw_act:
            y = _hardswish(y)
            y = dact(y) if dact else y
        if se:
            y = se(y)
        return pact(_hardswish(pconv(y)))

    return run


def _lcnet(net: Any, dtype: mx.Dtype) -> Callable[[mx.array], Any]:  # noqa: ANN401 - torch module
    """PP-LCNetV3: the 4 projected stage outputs (detector) or the pooled `[B, 1, T, C]` feature (recogniser)."""
    stem = _cbn(net.conv1, dtype)
    stages = [[_lc_block(b, dtype) for b in seq] for seq in net.blocks]
    proj = [_Conv(c, dtype) for c in net.layer_list] if net.det else []

    def run(x: mx.array) -> Any:  # noqa: ANN401
        x = stem(x)
        for blk in stages[0]:
            x = blk(x)
        outs = []
        for seq in stages[1:]:
            for blk in seq:
                x = blk(x)
            outs.append(x)
        return [c(o) for c, o in zip(proj, outs, strict=True)] if net.det else _pool(x)

    return run


def _pool(x: mx.array) -> mx.array:
    """`avg_pool2d((3, 2))` of the NHWC map (cells cut at the border dropped)."""
    n, h, w, c = x.shape
    x = x[:, : h // 3 * 3, : w // 2 * 2]
    return x.reshape(n, h // 3, 3, w // 2, 2, c).mean(axis=(2, 4))


def _hg_stem(stem: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - torch module
    s1, s2a, s2b = _cbn(stem.stem1, dtype), _cbn(stem.stem2a, dtype), _cbn(stem.stem2b, dtype)
    s3, s4 = _cbn(stem.stem3, dtype), _cbn(stem.stem4, dtype)
    pad = [(0, 0), (0, 1), (0, 1), (0, 0)]

    def run(x: mx.array) -> mx.array:
        x = s1(x)
        xp = mx.pad(x, pad)  # SAME padding right / bottom; x >= 0 after the ReLU, so zero padding is exact for the pool
        h, w = x.shape[1:3]
        x2 = s2b(mx.pad(s2a(xp), pad))
        x1 = mx.maximum(
            mx.maximum(xp[:, :h, :w], xp[:, 1 : h + 1, :w]),
            mx.maximum(xp[:, :h, 1 : w + 1], xp[:, 1 : h + 1, 1 : w + 1]),
        )
        return s4(s3(mx.concatenate([x1, x2], axis=-1)))

    return run


def _hg_conv(layer: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - torch module
    """A `ConvBN` or a light `_LightConvBN` (1 x 1, then depthwise + ReLU)."""
    if hasattr(layer, "conv1"):
        a, b = _cbn(layer.conv1, dtype), _cbn(layer.conv2, dtype)
        return lambda x: b(a(x))
    return _cbn(layer, dtype)


def _hg_block(block: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - torch module
    layers = [_hg_conv(m, dtype) for m in block.layers]
    squeeze, excite, identity = _cbn(block.squeeze, dtype), _cbn(block.excitation, dtype), block.identity

    def run(x: mx.array) -> mx.array:
        outs, y = [x], x
        for layer in layers:
            y = layer(y)
            outs.append(y)
        y = excite(squeeze(mx.concatenate(outs, axis=-1)))
        return y + x if identity else y

    return run


def _hgnet(net: Any, dtype: mx.Dtype) -> Callable[[mx.array], Any]:  # noqa: ANN401 - torch module
    stem = _hg_stem(net.stem, dtype)
    stages = []
    for stage in net.stages:
        down = None if class_name(stage.downsample) == "Identity" else _cbn(stage.downsample, dtype)
        stages.append((down, [_hg_block(b, dtype) for b in stage.blocks]))

    def run(x: mx.array) -> Any:  # noqa: ANN401
        x = stem(x)
        outs = []
        for down, blocks in stages:
            x = down(x) if down else x
            for blk in blocks:
                x = blk(x)
            outs.append(x)
        return outs if net.det else _pool(x)

    return run


def _backbone(net: Any, dtype: mx.Dtype) -> Callable[[mx.array], Any]:  # noqa: ANN401 - torch module
    return _hgnet(net, dtype) if hasattr(net, "stages") else _lcnet(net, dtype)


def _rse_layer(layer: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - torch module
    conv, se = _Conv(layer.in_conv, dtype), _se(layer.se_block, dtype)

    def run(x: mx.array) -> mx.array:
        x = conv(x)
        return x + se(x)

    return run


def _intra(block: Any, dtype: mx.Dtype, s: float) -> Callable[[mx.array], mx.array]:  # noqa: ANN401 - torch module
    """An IntraCL block on a neck scaled by `1 / s` (its biases and the batch norm's shift scale with it)."""
    b = 1 / s
    reduce = _Conv(block.reduce, dtype, bscale=b)
    ret = _Conv(block.ret, dtype, bn=block.bn, bscale=b)
    sets = [tuple(_Conv(getattr(block, f"{p}{k}"), dtype, bscale=b) for p in ("c", "v", "q")) for k in (7, 5, 3)]

    def run(x: mx.array) -> mx.array:
        y = reduce(x)
        for c, v, q in sets:
            y = c(y) + v(y) + q(y)
        return x + _relu(ret(y))

    return run


def _neck(net: Any, dtype: mx.Dtype, s: float) -> Callable[[list[mx.array]], mx.array]:  # noqa: ANN401 - torch module
    if class_name(net) == "RSEFPN":
        ins = [_rse_layer(m, dtype) for m in net.ins_conv]
        inp = [_rse_layer(m, dtype) for m in net.inp_conv]
        incl = None
    else:
        ins = [_Conv(m, dtype, wscale=1 / s) for m in net.ins_conv]
        inp = [_Conv(m, dtype) for m in net.inp_conv]
        head = [_Conv(m, dtype) for m in net.pan_head_conv]
        lat = [_Conv(m, dtype) for m in net.pan_lat_conv]
        incl = [_intra(m, dtype, s) for m in net.incl]

    def run(x: list[mx.array]) -> mx.array:
        in2, in3, in4, in5 = (f(c) for f, c in zip(ins, x, strict=True))
        out4 = in4 + _up(in5, 2)
        out3 = in3 + _up(out4, 2)
        out2 = in2 + _up(out3, 2)
        f2, f3, f4, f5 = (f(c) for f, c in zip(inp, (out2, out3, out4, in5), strict=True))
        if incl is None:
            p2, p3, p4, p5 = f2, f3, f4, f5
        else:
            pan3 = f3 + head[0](f2)
            pan4 = f4 + head[1](pan3)
            pan5 = f5 + head[2](pan4)
            p = [f(c) for f, c in zip(lat, (f2, pan3, pan4, pan5), strict=True)]
            p2, p3, p4, p5 = (f(t) for f, t in zip(incl, p, strict=True))
        return mx.concatenate([_up(p5, 8), _up(p4, 4), _up(p3, 2), p2], axis=-1)

    return run


class Detector:
    """`net.Detector`: the normalised BGR `[B, H, W, 3]` (H, W multiples of 32) -> the shrink map `[B, H, W]`."""

    def __init__(self, net: Any, dtype: str) -> None:  # noqa: ANN401 - torch module
        """The arrays of `net` (float32, or the meta skeleton on a cache hit) in `dtype`."""
        dt = getattr(mx, dtype)
        server = class_name(net.neck) == "LKPAN"
        s = NECK_SCALE if server and dtype == "float16" else 1.0
        self.backbone, self.neck = _backbone(net.backbone, dt), _neck(net.neck, dt, s)
        branch = net.head.binarize
        self.conv1 = _Conv(branch.conv1, dt, bn=branch.conv_bn1, wscale=s)
        self.deconv2 = _Deconv(branch.conv2, dt, bn=branch.conv_bn2)
        self.deconv3 = _Deconv(branch.conv3, dt)
        self.local = bool(net.head.local)
        if self.local:
            self.last_3 = _Conv(net.head.last_3.conv, dt, bn=net.head.last_3.bn)
            self.last_1 = _Conv(net.head.last_1, dt)
        self._forward = mx.compile(self._run)

    def _run(self, x: mx.array) -> mx.array:
        with mlx_conv.mode():
            f = _relu(self.deconv2(_relu(self.conv1(self.neck(self.backbone(x))))))
            shrink = mx.sigmoid(self.deconv3(f))
            if self.local:
                cbn = mx.sigmoid(self.last_1(_relu(self.last_3(mx.concatenate([shrink, _up(f, 2)], axis=-1)))))
                shrink = 0.5 * (shrink + cbn)
        return shrink[..., 0].astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        """The shrink map of the normalised NHWC BGR image `x` (in the run dtype)."""
        return self._forward(x)


class _Block:
    def __init__(self, block: Any, dtype: mx.Dtype) -> None:  # noqa: ANN401 - torch module
        self.norm1, self.norm2 = swin.layer_norm(block.norm1, dtype), swin.layer_norm(block.norm2, dtype)
        self.qkv, self.proj = swin.linear(block.mixer.qkv, dtype), swin.linear(block.mixer.proj, dtype)
        self.fc1, self.fc2 = swin.linear(block.fc1, dtype), swin.linear(block.fc2, dtype)
        self.heads = int(block.mixer.heads)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, c = x.shape
        h = self.heads
        q, k, v = swin.dense(self.norm1(x), *self.qkv).reshape(b, n, 3, h, c // h).transpose(2, 0, 3, 1, 4)
        y = attention(q, k, v, scale=(c // h) ** -0.5).transpose(0, 2, 1, 3).reshape(b, n, c)
        x = x + swin.dense(y, *self.proj)
        return x + swin.dense(_silu(swin.dense(self.norm2(x), *self.fc1)), *self.fc2)


class Recognizer:
    """`net.Recognizer`: the BGR crops `[B, 48, W, 3]` in [-1, 1] -> CTC probabilities `[B, W / 8, classes]`."""

    def __init__(self, net: Any, dtype: str) -> None:  # noqa: ANN401 - torch module
        """The arrays of `net` (float32, or the meta skeleton on a cache hit) in `dtype`."""
        dt = getattr(mx, dtype)
        self.backbone = _backbone(net.backbone, dt)
        h = net.head
        self.conv1, self.conv2, self.conv3 = _cbn(h.conv1, dt), _cbn(h.conv2, dt), _cbn(h.conv3, dt)
        self.conv4, self.conv1x1 = _cbn(h.conv4, dt), _cbn(h.conv1x1, dt)
        self.blocks = [_Block(b, dt) for b in h.blocks]
        self.norm, self.fc = swin.layer_norm(h.norm, dt), swin.linear(h.fc, dt)
        self._forward = mx.compile(self._run)

    def _run(self, x: mx.array) -> mx.array:
        with mlx_conv.mode():
            f = self.backbone(x)  # [B, 1, T, C]
            z = self.conv2(self.conv1(f))
            b, h, w, c = z.shape
            t = z.reshape(b, h * w, c)
            for blk in self.blocks:
                t = blk(t)
            z = self.norm(t).reshape(b, h, w, c)
            z = self.conv1x1(self.conv4(mx.concatenate([f, self.conv3(z)], axis=-1)))
            logits = swin.dense(z.reshape(b, h * w, -1), *self.fc)
        return mx.softmax(logits.astype(mx.float32), axis=-1)

    def __call__(self, x: mx.array) -> mx.array:
        """The class probabilities of the NHWC BGR batch `x` (in the run dtype)."""
        return self._forward(x)
