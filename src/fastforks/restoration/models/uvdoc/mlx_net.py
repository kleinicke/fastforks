"""UVDoc on Apple MLX, hand-written (`fastforks.shared.mlx_conv`'s convolutions): the unwarping of `model.unwarp`.

The network of `net.UVDocnet` as far as the output uses it: the head, the dilated ResNet, the six dilated bridges and
the 2-D grid head (the 3-D head is upstream's auxiliary output and is not computed). Every BatchNorm is folded into
the convolution in front of it in the conversion; the grid head's convolutions reflect-pad their input. The photo is
resized with a matrix product per axis, the coarse grid of source positions upsampled the same way (corners aligned)
and the photo resampled through it by `graph_mlx`'s `grid_sample` kernel, all in float32. NHWC in the run dtype.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_conv as mc
from fastforks.shared.swin_sr import mlx_net as swin

if TYPE_CHECKING:
    from collections.abc import Callable

    from . import net as tnet  # imports torch: annotations only

LAYOUT = "uvdoc-v1"
SOURCES = (Path(__file__), Path(mc.__file__), Path(swin.__file__), Path(__file__).parent / "net" / "__init__.py")


def _conv(m: Any) -> Any:
    """The `nn.Conv2d` of `m` (`dilated_conv` wraps it in a `Sequential`)."""
    return m if hasattr(m, "weight") else m[0]


def _relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)


class _Conv:
    """A convolution + BatchNorm (folded) + ReLU of the net: `conv`, `bn`, `act` of a `Sequential`."""

    def __init__(self, conv: Any, bn: Any, dtype: mx.Dtype) -> None:
        self.conv = mc.Conv(_conv(conv), dtype, bn=bn)

    def __call__(self, x: mx.array, *, relu: bool = True) -> mx.array:
        y = self.conv(x)
        return _relu(y) if relu else y


class _Block:
    """`ResidualBlockWithDilation`: conv-BN-ReLU, conv-BN, the (downsampled) input added, ReLU."""

    def __init__(self, m: Any, dtype: mx.Dtype) -> None:
        self.conv1, self.conv2 = _Conv(m.conv1, m.bn1, dtype), _Conv(m.conv2, m.bn2, dtype)
        down = m.downsample
        self.down = None if down is None else _Conv(down[0], down[1], dtype)

    def __call__(self, x: mx.array) -> mx.array:
        res = x if self.down is None else self.down(x, relu=False)
        return _relu(self.conv2.conv(self.conv1(x), add=res))


class _Bridge:
    """A bridge: a chain of dilated conv-BN-ReLU."""

    def __init__(self, seq: Any, dtype: mx.Dtype) -> None:
        self.steps = [_Conv(s[0], s[1], dtype) for s in seq]

    def __call__(self, x: mx.array) -> mx.array:
        for s in self.steps:
            x = s(x)
        return x


class _Head:
    """The 2-D grid head: reflect-padded 5 x 5 conv + BatchNorm + PReLU, reflect-padded 5 x 5 conv to the two axes."""

    def __init__(self, seq: Any, dtype: mx.Dtype) -> None:
        conv1, bn, act, conv2 = seq
        self.pad = int(conv1.padding[0])
        self.conv1 = mc.Conv(conv1, dtype, bn=bn)
        self.slope = swin.arr(act.weight, dtype)
        self.conv2 = mc.Conv(conv2, mx.float32)  # the grid's coordinates in float32: a float16 ulp is ~0.15 px
        self.conv1.padding = self.conv2.padding = (0, 0)  # reflect padding, applied by hand

    def __call__(self, x: mx.array) -> mx.array:
        y = self.conv1(mc.reflect_pad(x, self.pad))
        return self.conv2(mc.reflect_pad(mx.where(y > 0, y, self.slope * y).astype(mx.float32), self.pad))


class Network:
    """The UVDoc network of one loaded model: `[B, 3, H, W]` float32 in `[0, 1]` -> the unwarped photo, same shape."""

    def __init__(self, net: tnet.UVDocnet, dtype: str, size: tuple[int, int]) -> None:
        """The arrays of the torch `UVDocnet` (or its meta skeleton on a cache hit); `size`: the network input."""
        dt = getattr(mx, dtype)
        self.dtype, self.size = dt, size
        head = net.resnet_head
        self.head = [_Conv(head[0], head[1], dt), _Conv(head[3], head[4], dt)]
        self.blocks = [
            _Block(b, dt)
            for layer in (net.resnet_down.layer1, net.resnet_down.layer2, net.resnet_down.layer3)
            for b in layer
        ]
        self.bridges = [
            _Bridge(b, dt) for b in (net.bridge_1, net.bridge_2, net.bridge_3, net.bridge_4, net.bridge_5, net.bridge_6)
        ]
        self.concat = _Conv(net.bridge_concat[0], net.bridge_concat[1], dt)
        self.points = _Head(net.out_point_positions2D, dt)
        self._run: Callable[[mx.array], mx.array] = mx.compile(self._points)

    def _points(self, x: mx.array) -> mx.array:
        """The coarse grid `[B, h, w, 2]` of source positions in `[-1, 1]`, from the resized NHWC input."""
        for h in self.head:
            x = h(x)
        for b in self.blocks:
            x = b(x)
        x = self.concat(mx.concatenate([b(x) for b in self.bridges], axis=-1))
        return self.points(x)

    def __call__(self, image: mx.array) -> mx.array:
        """Unwarp the NCHW float32 photo (evaluated)."""
        x = image.transpose(0, 2, 3, 1)
        small = mc.resize(x, self.size, align_corners=False)
        with mc.mode():
            points = self._run(small.astype(self.dtype))
        grid = mc.resize(points, x.shape[1:3], align_corners=True)
        out = ops.grid_sample(x, grid, align_corners=True, border=False)
        out = out.transpose(0, 3, 1, 2)
        mx.eval(out)
        return out


def network(net: tnet.UVDocnet, dtype: str, size: tuple[int, int]) -> Network:
    """The MLX network of a `UVDocnet` (float32 or the meta skeleton) in `dtype`."""
    return Network(net, dtype, size)
