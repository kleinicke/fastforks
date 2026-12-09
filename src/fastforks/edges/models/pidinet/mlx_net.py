"""PiDiNet (ControlNet 1.1 soft edge) on Apple MLX, hand-written: NHWC, the run dtype, plain convolutions only.

The network of `net.pidinet` (`carv4`: 60 channels, dilation 24, spatial attention) with the pixel-difference
convolutions folded into plain kernels in the conversion (`vanilla`: the authors' re-parameterization, in float64
numpy): a stem convolution and 15 blocks of a depthwise 3 x 3 (`rd` layers: 5 x 5) convolution, a ReLU and a 1 x 1
convolution with the block's input added (2 x 2 max pool and a 1 x 1 shortcut at the first block of stages 2-4). Each
stage's output goes through upstream's `CDCM` (ReLU, 1 x 1, four dilated 3 x 3 summed), `CSAM` (spatial attention) and
`MapReduce` (1 x 1 to one channel); the runner uses the fused map only, `sigmoid(classifier(cat(e1..e4)))`.

What is folded in the conversion (exact algebra, no extra rounding beyond the weights' cast): the classifier's four
weights into the maps' reduce kernels (the resize is linear and keeps constants), the BGR flip into the stem kernel's
input channels. The reduce is applied before the attention's gate (`y * (r . x) + b`, the gate is one channel), which
saves the gated 24-channel map. The residual add rides in the GEMM (`addmm`). The four single-channel maps are resized
and summed in float32; the output is the float32 map `[B, H, W]` before the sigmoid is applied in float32 too.
"""

from __future__ import annotations

import functools
import operator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_convcore as cc
from fastforks.shared.mlx_conv import resize

if TYPE_CHECKING:
    from collections.abc import Callable


LAYOUT = "pidinet-v1"
SOURCES = (Path(__file__),)
# carv4: the pixel-difference operator of each of the 16 layers (stem, then the blocks)
OPS = ("cd", "ad", "rd", "cv") * 4
AD = (3, 0, 1, 6, 4, 2, 7, 8, 5)  # the angular difference's clockwise neighbour of each tap
STAGES = (3, 4, 4, 4)  # blocks per stage
DILATIONS = (5, 7, 9, 11)
WIDTH = 60  # channels of stage 1; the next stages double, the last stays at 4 x
DIL = 24  # channels of the CDCM / CSAM / reduce
SPLIT = 2  # stages (from the first) whose head is evaluated in pieces
# The trunk's activations reach 1e4 on a photo and 7e4 on a checkerboard (float16 overflows at 65504). Without the
# gate the net is positively homogeneous (bias-free but for the shortcuts'), so it runs at SCALE (a power of two:
# exact) of its true size: the stem and the shortcuts' biases carry the factor, the head's first bias too, and the
# gate and the reduce read the scaled map through weights divided by it.
SCALE = 2.0**-4


def vanilla(op: str, w: np.ndarray) -> np.ndarray:
    """A pixel-difference kernel `[O, I, 3, 3]` as the plain kernel of the same function (`createConvFunc`)."""
    if op == "cv":
        return w
    if op == "cd":  # conv(x, w) - conv(x, sum(w)) at the centre tap
        w = w.copy()
        w[:, :, 1, 1] -= w.sum((2, 3))
        return w
    flat = w.reshape(*w.shape[:2], 9)
    if op == "ad":
        return (flat - flat[:, :, list(AD)]).reshape(w.shape)
    out = np.zeros((*w.shape[:2], 25), w.dtype)  # rd: the 5 x 5 radial difference
    out[:, :, [0, 2, 4, 10, 14, 20, 22, 24]] = flat[:, :, 1:]
    out[:, :, [6, 7, 8, 11, 13, 16, 17, 18]] = -flat[:, :, 1:]
    return out.reshape(*w.shape[:2], 5, 5)


def fp32(k: str) -> bool:
    """Arrays the conversion cache keeps float32 whatever the run dtype: the sum's bias (the sum runs in float32)."""
    return k == "bias"


def _a(x: np.ndarray) -> mx.array:
    return mx.array(np.ascontiguousarray(x, dtype=np.float32))


def prepare(state: dict[str, Any]) -> dict[str, mx.array]:
    """The checkpoint (controlnet_aux's, `module.` stripped) -> the float32 arrays `Network` uses (OHWI kernels)."""

    def get(k: str) -> np.ndarray:
        return state[k].astype(np.float64)

    blocks = [f"block{s}_{j}" for s, n in enumerate(STAGES, 1) for j in range(1, n + 1)]
    out: dict[str, mx.array] = {}
    stem = vanilla(OPS[0], get("init_block.weight"))[:, ::-1]  # the BGR flip: the input is RGB
    out["stem"] = _a(stem.transpose(0, 2, 3, 1) * SCALE)
    for name, op in zip(blocks, OPS[1:], strict=True):
        dw = vanilla(op, get(f"{name}.conv1.weight"))  # [C, 1, k, k]
        out[f"{name}.dw"] = _a(dw[:, 0].transpose(1, 2, 0))  # [k, k, C]
        pw = get(f"{name}.conv2.weight")[:, :, 0, 0]
        out[f"{name}.pw"] = _a(pw.T)  # [in, out]
        if f"{name}.shortcut.weight" in state:
            out[f"{name}.sc"] = _a(get(f"{name}.shortcut.weight")[:, :, 0, 0].T)
            out[f"{name}.sc.b"] = _a(get(f"{name}.shortcut.bias") * SCALE)
    cw = get("classifier.weight")[0, :, 0, 0]  # the four maps' weights
    cb = get("classifier.bias")
    for i in range(4):
        d = f"dilations.{i}"
        out[f"head{i}.in"] = _a(get(f"{d}.conv1.weight").transpose(0, 2, 3, 1))
        out[f"head{i}.in.b"] = _a(get(f"{d}.conv1.bias") * SCALE)
        for j in range(4):
            out[f"head{i}.d{j}"] = _a(get(f"{d}.conv2_{j + 1}.weight").transpose(0, 2, 3, 1))
        a = f"attentions.{i}"
        out[f"head{i}.a1"] = _a(get(f"{a}.conv1.weight").transpose(0, 2, 3, 1) / SCALE)
        out[f"head{i}.a1.b"] = _a(get(f"{a}.conv1.bias"))
        out[f"head{i}.a2"] = _a(get(f"{a}.conv2.weight").transpose(0, 2, 3, 1))
        out[f"head{i}.r"] = _a(get(f"conv_reduces.{i}.conv.weight")[0, :, 0, 0, None] * cw[i] / SCALE)  # [24, 1]
        out[f"head{i}.r.b"] = _a(get(f"conv_reduces.{i}.conv.bias") * cw[i])
    out["bias"] = _a(cb)
    return out


def _conv(x: mx.array, w: mx.array, b: mx.array | None = None, *, pad: int = 0, dil: int = 1) -> mx.array:
    """A dense convolution of the NHWC map `x` with the OHWI kernel `w` (MLX's, ragged channel counts padded)."""
    y = cc._conv2d(x, w, (1, 1), (pad, pad), (dil, dil), 1)  # noqa: SLF001
    return y if b is None else y + b


def _gemm(x: mx.array, w: mx.array, b: mx.array | None = None, add: mx.array | None = None) -> mx.array:
    """A 1 x 1 convolution as one matrix product, `w` `[in, out]`; `add` (the residual) rides in the product."""
    n, h, wd, c = x.shape
    x2 = x.reshape(-1, c)
    if add is not None:
        y = mx.addmm(add.reshape(-1, w.shape[1]), x2, w)
    elif b is not None:
        y = mx.addmm(b, x2, w)
    else:
        y = x2 @ w
    return y.reshape(n, h, wd, w.shape[1])


def _dw(x: mx.array, w: mx.array) -> mx.array:
    """The depthwise `k x k` convolution (same padding) with the `[k, k, C]` kernel `w`."""
    p = w.shape[0] // 2
    return ops.depthwise(x, w, mx.zeros((w.shape[2],), dtype=x.dtype), (1, 1), (p, p), (1, 1))


class Network:
    """The fused edge map of `PiDiNet`: `[B, H, W, 3]` RGB levels 0..255 -> `[B, H, W]` float32 in `(0, 1)`."""

    def __init__(self, p: dict[str, mx.array], dtype: str) -> None:
        """The arrays `prepare` made (in the run dtype)."""
        self.p = p
        self.dtype = getattr(mx, dtype)
        # The two large stages run in pieces (the stem, each block, then the head's 1 x 1, the dilated branches in two
        # halves and the attention), evaluated one by one: the live maps of one fused graph were the call's peak.
        self.parts = [
            [mx.compile(lambda x, n=f"block{i + 1}_{j}": self._block(x, n)) for j in range(1, STAGES[i] + 1)]
            for i in range(SPLIT)
        ]
        self.parts[0].insert(
            0, mx.compile(lambda x: _conv((x.astype(mx.float32) / 255).astype(self.dtype), self.p["stem"], pad=1))
        )
        self.heads = [
            (
                mx.compile(lambda x, i=i: self._t(x, i)),
                mx.compile(lambda t, i=i: self._dil(t, i, (0, 1))),
                mx.compile(lambda z, t, i=i: z + self._dil(t, i, (2, 3))),
                mx.compile(lambda z, i=i: self._tail(z, i)),
            )
            for i in range(SPLIT)
        ]
        self.steps: list[Callable[..., Any]] = [mx.compile(self._stage(i)) for i in range(SPLIT, 4)]
        self.final = mx.compile(self._final)

    def _block(self, x: mx.array, name: str) -> mx.array:
        p = self.p
        if f"{name}.sc" in p:  # the first block of stages 2-4: pool, 1 x 1 shortcut as the residual
            n, h, w, c = x.shape
            x = x[:, : h // 2 * 2, : w // 2 * 2].reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))
            res = _gemm(x, p[f"{name}.sc"], p[f"{name}.sc.b"])
        else:
            res = x
        y = mx.maximum(_dw(x, p[f"{name}.dw"]), 0)
        return _gemm(y, p[f"{name}.pw"], add=res)

    def _t(self, x: mx.array, i: int) -> mx.array:
        """CDCM's 1 x 1 on the ReLU of the stage output."""
        return _conv(mx.maximum(x, 0), self.p[f"head{i}.in"], self.p[f"head{i}.in.b"])

    def _dil(self, t: mx.array, i: int, js: tuple[int, ...]) -> mx.array:
        """The sum of CDCM's dilated 3 x 3 convolutions `js` of `t`."""
        p = self.p
        parts = [_conv(t, p[f"head{i}.d{j}"], pad=DILATIONS[j], dil=DILATIONS[j]) for j in js]
        return functools.reduce(operator.add, parts)

    def _tail(self, z: mx.array, i: int) -> mx.array:
        """CSAM and the (weighted) MapReduce of CDCM's output `z`: `[B, h, w, 1]` float32."""
        p = self.p
        g = _conv(mx.maximum(z, 0), p[f"head{i}.a1"], p[f"head{i}.a1.b"])
        gate = mx.sigmoid(_conv(g, p[f"head{i}.a2"], pad=1))
        y = gate * _gemm(z, p[f"head{i}.r"])
        # a size-1 bias is written into the compiled Metal code (one library per head): a column of it is an input
        return (y + mx.full(y.shape[-2:], p[f"head{i}.r.b"].item(), y.dtype)).astype(mx.float32)

    def _head(self, x: mx.array, i: int) -> mx.array:
        t = self._t(x, i)
        return self._tail(self._dil(t, i, (0, 1, 2, 3)), i)

    def _stage(self, i: int) -> Callable[[mx.array], tuple[mx.array, mx.array]]:
        def step(x: mx.array) -> tuple[mx.array, mx.array]:
            for j in range(1, STAGES[i] + 1):
                x = self._block(x, f"block{i + 1}_{j}")
            return x, self._head(x, i)

        return step

    def _final(self, sides: list[mx.array]) -> mx.array:
        size = (int(sides[0].shape[1]), int(sides[0].shape[2]))
        acc = sides[0]
        for s in sides[1:]:
            acc = acc + resize(s, size)
        return mx.sigmoid(acc + self.p["bias"].astype(mx.float32))[..., 0]

    def __call__(self, x: mx.array) -> mx.array:
        """The soft edge map of the NHWC levels `x`, evaluated."""
        sides = []
        for i in range(SPLIT):
            for part in self.parts[i]:
                x = part(x)
                mx.eval(x)
            t_fn, z1_fn, z2_fn, tail_fn = self.heads[i]
            t = t_fn(x)
            mx.eval(t)
            z = z1_fn(t)
            mx.eval(z)
            z = z2_fn(z, t)
            del t
            mx.eval(z)
            sides.append(tail_fn(z))
            mx.eval(sides[-1])
        for step in self.steps:
            x, side = step(x)
            mx.eval(x, side)
            sides.append(side)
        out = self.final(sides)
        mx.eval(out)
        return out


def network(p: dict[str, mx.array], dtype: str) -> Network:
    """The MLX network of the converted arrays `p` in `dtype`."""
    return Network(p, dtype)
