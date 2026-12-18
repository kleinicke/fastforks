"""DeepForest's RetinaNet (ResNet-50, FPN P3 .. P7, shared heads) on Apple MLX, hand-written: NHWC, the run dtype.

The dense network of `net.RetinaNet.forward`: the normalised, padded image `[1, 3, H, W]` float32 -> per level the
class logits `[h * w * 9, K]` and box deltas `[h * w * 9, 4]` (float32) and the map size. The convs (FrozenBatchNorm
folded) dispatch as the graph translator's (`shared.cspnext.mlx_net.conv`, `graph="portable"`); bias, ReLU and residual
fuse into one compiled pass per block. The stem, each ResNet bottleneck, the FPN and each level's heads are a step.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.shared.cspnext import mlx_net as csp

if TYPE_CHECKING:
    from collections.abc import Callable

    Layer = Callable[[mx.array], mx.array]

LAYOUT = "deepforest-v1"
SOURCES = (Path(__file__), Path(__file__).with_name("net.py"), Path(csp.__file__))
GRAPH = "portable"  # the translator's conv dispatch (`csp.conv`)
ANCHORS = 9  # 3 sizes x 3 aspect ratios per cell (`net.ANCHORS`)


def _relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)


def max_pool(x: mx.array) -> mx.array:
    """`F.max_pool2d(x, 3, 2, 1)` on NHWC: maxima of the strided slices of the -inf-padded map."""
    n, h, w, c = x.shape
    oh, ow = (h - 1) // 2 + 1, (w - 1) // 2 + 1
    y = mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)], constant_values=-math.inf)
    rows = y[:, 0 : 2 * oh - 1 : 2]
    for i in (1, 2):
        rows = mx.maximum(rows, y[:, i : i + 2 * oh - 1 : 2])
    out = rows[:, :, 0 : 2 * ow - 1 : 2]
    for j in (1, 2):
        out = mx.maximum(out, rows[:, :, j : j + 2 * ow - 1 : 2])
    return out.reshape(n, oh, ow, c)


def nearest(x: mx.array, size: tuple[int, int]) -> mx.array:
    """`F.interpolate(mode="nearest", size=size)` on NHWC (source index `floor(dst * in / out)`)."""
    h, w = x.shape[1:3]
    if (h, w) == size:
        return x
    if size == (2 * h, 2 * w):
        n, _, _, c = x.shape
        return mx.broadcast_to(x[:, :, None, :, None], (n, h, 2, w, 2, c)).reshape(n, 2 * h, 2 * w, c)
    ry = mx.array((np.arange(size[0]) * h // size[0]).astype(np.int32))
    rx = mx.array((np.arange(size[1]) * w // size[1]).astype(np.int32))
    return mx.take(mx.take(x, ry, axis=1), rx, axis=2)


def _bottleneck(blk: Any, dtype: mx.Dtype) -> Layer:
    """Torchvision `Bottleneck`: `relu(conv3(relu(conv2(relu(conv1 x)))) + shortcut x)`."""
    c1, c2, c3 = (csp.conv(getattr(blk, n), dtype, GRAPH) for n in ("conv1", "conv2", "conv3"))
    down = None if blk.downsample is None else csp.conv(blk.downsample[0], dtype, GRAPH)

    def apply(x: mx.array) -> mx.array:
        return _relu(c3(_relu(c2(_relu(c1(x))))) + (x if down is None else down(x)))

    return apply


def _head(head: Any, name: str, k: int, dtype: mx.Dtype) -> Layer:
    """Four 3 x 3 conv + ReLU, the output conv; NHWC `[1, h, w, 9 k]` -> `[h * w * 9, k]` float32."""
    convs = [csp.conv(block[0], dtype, GRAPH) for block in head.conv]
    out = csp.conv(getattr(head, name), dtype, GRAPH)

    def apply(x: mx.array) -> mx.array:
        for c in convs:
            x = _relu(c(x))
        return out(x).reshape(-1, k).astype(mx.float32)  # the 9 anchors of a cell are consecutive

    return apply


class Network:
    """`RetinaNet.forward`: normalised padded `[1, 3, H, W]` float32 -> per level (logits, deltas), the map sizes."""

    def __init__(self, net: Any, dtype: str) -> None:
        """The arrays of `net` (float32, or the meta skeleton on a cache hit) in `dtype`."""
        dt = getattr(mx, dtype)
        body, fpn = net.backbone.body, net.backbone.fpn
        c1 = csp.conv(body.conv1, dt, GRAPH)
        self.stem = csp.stepped(lambda x: max_pool(_relu(c1(x.transpose(0, 2, 3, 1).astype(dt)))))
        self.stages = [
            [csp.stepped(_bottleneck(b, dt)) for b in layer]
            for layer in (body.layer1, body.layer2, body.layer3, body.layer4)
        ]
        self.inner = [csp.conv(b[0], dt, GRAPH) for b in fpn.inner_blocks]
        self.outer = [csp.conv(b[0], dt, GRAPH) for b in fpn.layer_blocks]
        self.p6, self.p7 = csp.conv(fpn.extra_blocks.p6, dt, GRAPH), csp.conv(fpn.extra_blocks.p7, dt, GRAPH)
        self.fpn = csp.stepped(self._fpn)
        k = int(net.head.num_classes)
        cls = _head(net.head.classification_head, "cls_logits", k, dt)
        reg = _head(net.head.regression_head, "bbox_reg", 4, dt)
        self.heads = csp.stepped(lambda f: (cls(f), reg(f)))

    def _fpn(self, c3: mx.array, c4: mx.array, c5: mx.array) -> list[mx.array]:
        """Torchvision `FeaturePyramidNetwork` + `LastLevelP6P7`: `[c3, c4, c5]` -> `[p3, ..., p7]`."""
        c = (c3, c4, c5)
        last = self.inner[2](c5)
        outs = [self.outer[2](last)]
        for i in (1, 0):
            last = self.inner[i](c[i]) + nearest(last, c[i].shape[1:3])
            outs.insert(0, self.outer[i](last))
        p6 = self.p6(outs[-1])
        return [*outs, p6, self.p7(_relu(p6))]

    def forward(self, x: mx.array) -> tuple[list[mx.array], list[mx.array]]:
        """The network on `[1, 3, H, W]` float32 (the steps)."""
        y = self.stem(x)
        feats = []
        for i, stage in enumerate(self.stages):
            for b in stage:
                y = b(y)
            if i:
                feats.append(y)
        levels = [self.heads(f) for f in self.fpn(*feats)]
        return [lv[0] for lv in levels], [lv[1] for lv in levels]

    def __call__(self, x: mx.array) -> tuple[list[mx.array], list[mx.array], list[tuple[int, int]]]:
        """`forward` with its steps, evaluated; the level map sizes from the padded input size."""
        csp.options(GRAPH)
        logits, deltas = csp.steps(self.forward, x)
        mx.eval(logits, deltas)
        return logits, deltas, _level_sizes(*x.shape[-2:])


def _level_sizes(h: int, w: int) -> list[tuple[int, int]]:
    """The P3 .. P7 map sizes of a padded `h x w` input (each stride-2 layer: `(n - 1) // 2 + 1`)."""

    def half(n: int) -> int:
        return (n - 1) // 2 + 1

    for _ in range(3):  # conv1, the max pool, layer2
        h, w = half(h), half(w)
    out = [(h, w)]
    for _ in range(4):  # layer3, layer4, P6, P7
        h, w = half(h), half(w)
        out.append((h, w))
    return out


def network(net: Any, dtype: str) -> Network:
    """The MLX network of a `RetinaNet` (float32 or meta skeleton) in `dtype`."""
    return Network(net, dtype)
