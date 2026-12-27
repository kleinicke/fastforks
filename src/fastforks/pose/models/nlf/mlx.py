"""NLF-L on Apple MLX: NumPy in and out, no torch (the checkpoint and its conversion are read with NumPy).

The same steps as `model.Portable`, channels last: the float16 linear-light pyramid and crop warp, EfficientNetV2-L
with batch norms folded into its convolutions, the localizer field (evaluated once, at conversion) and the heatmap
decode in float32; `host` places the person in the image's camera.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import convert_cached, mx
from fastforks.kernels.graph_mlx import ops
from fastforks.pose._runner import Pose3DRunner
from fastforks.shared.libnet.mlx_cnn import _chain, _segmented
from fastforks.shared.mlx_convcore import conv1x1

from . import host

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fastforks.pose._runner import Context

CHUNKS = {"float32": 16, "float16": 8}  # fixed: crops per network call (peak memory measured on MLX)
LAYOUT = "nlf-v1"
BATCH_NORM_EPS = 1e-3  # fixed
WEIGHTS, BIASES = "field.weights", "field.biases"  # `[512, P * MAPS]` and `[P * MAPS]`, stored float32


def _folded(state: Mapping[str, np.ndarray], unit: str) -> tuple[np.ndarray, np.ndarray]:
    """The convolution `{unit}.0` with the batch norm `{unit}.1` folded in: OIHW weight and bias, float32."""
    weight = state[f"{unit}.0.weight"].astype(np.float32)
    scale = state[f"{unit}.1.weight"] / np.sqrt(state[f"{unit}.1.running_var"] + np.float32(BATCH_NORM_EPS))
    bias = state[f"{unit}.1.bias"] - state[f"{unit}.1.running_mean"] * scale
    return weight * scale[:, None, None, None], bias.astype(np.float32)


def _layout(weight: np.ndarray) -> np.ndarray:
    """OIHW as the port runs it: `[in, out]` (1x1), `[k, k, C]` (depthwise) or OHWI."""
    outputs, inputs, k, _ = weight.shape
    if k == 1:
        return np.ascontiguousarray(weight[:, :, 0, 0].T)
    if inputs == 1 and outputs > 1:
        return np.ascontiguousarray(weight[:, 0].transpose(1, 2, 0))
    return np.ascontiguousarray(weight.transpose(0, 2, 3, 1))


def _units(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """`Network`'s `state_dict` -> `{unit}.weight` / `{unit}.bias` of every convolution, batch norms folded."""
    out = {}
    for key in state:
        if key.endswith(".running_var"):
            unit = key.removesuffix(".1.running_var")
            weight, bias = _folded(state, unit)
        elif ".fc" in key and key.endswith(".weight"):
            unit = key.removesuffix(".weight")
            weight, bias = state[key].astype(np.float32), state[f"{unit}.bias"].astype(np.float32)
        else:
            continue
        out[f"{unit}.weight"], out[f"{unit}.bias"] = _layout(weight), bias
    return out


def field(state: Mapping[str, np.ndarray], nodes: np.ndarray, eigenvalues: np.ndarray, points: np.ndarray) -> tuple:
    """`net.Field` of the canonical `points` `[P, 3]`: weights `[512, P * MAPS]` and biases `[P * MAPS]`, float32."""

    def dense(name: str, x: mx.array) -> mx.array:
        y = x @ mx.array(state[f"{name}.weight"].astype(np.float32).T)
        bias = state.get(f"{name}.bias")
        return y if bias is None else y + mx.array(bias.astype(np.float32))

    def gelu(x: mx.array) -> mx.array:
        return 0.5 * x * (1 + mx.erf(x * float(1 / np.sqrt(2))))

    low, high = np.min(nodes, axis=0).astype(np.float32), np.max(nodes, axis=0).astype(np.float32)
    normalised = (points.astype(np.float32) - (low + high) / 2) / (high - low)
    waves = dense("fourier", mx.array(normalised))
    waves = mx.concatenate((mx.sin(waves), mx.cos(waves)), -1) * float(1 / np.sqrt(np.float32(2 * host.FOURIER)))
    scale = mx.array(np.ascontiguousarray(eigenvalues[1 : host.POSENC + 1], np.float32))
    encoded = dense("encoding.2", gelu(dense("encoding.0", waves)))[..., : host.POSENC]
    encoded = encoded * (1 / mx.sqrt(scale)) * host.EIGEN_SCALE
    out = dense("predictor.2", gelu(dense("predictor.0", encoded)))
    out = out.astype(mx.float16).astype(mx.float32).reshape(len(points), host.FEATURES + 1, host.MAPS)
    weights = out[:, :-1].transpose(1, 0, 2).reshape(host.FEATURES, -1)
    biases = out[:, -1].reshape(-1)
    mx.eval(weights, biases)
    return weights, biases


def arrays(
    state: Mapping[str, np.ndarray], nodes: np.ndarray, eigenvalues: np.ndarray, joints: np.ndarray
) -> dict[str, mx.array]:
    """The checkpoint and the body constants -> the folded convolutions and the field's output convolution."""
    backbone = host.backbone_state(state)
    units = _units({k: v for k, v in backbone.items() if k.startswith("features.")})
    weight, bias = _folded(backbone, "head")  # the head is itself a unit: `head.0` and `head.1`
    units["head.weight"], units["head.bias"] = _layout(weight), bias
    out = {k: mx.array(v) for k, v in units.items()}
    out[WEIGHTS], out[BIASES] = field(host.field_state(state), nodes, eigenvalues, joints)
    return out


def _conv(
    a: Mapping[str, mx.array], unit: str, *, stride: int = 1, shifted: bool = False, act: bool = True
) -> Callable:
    """The folded convolution `unit` (`kernel // 2` padding; `shifted`: two zero rows below and columns right)."""
    weight, bias = a[f"{unit}.weight"], a[f"{unit}.bias"]
    if weight.ndim == 2:  # noqa: PLR2004 - pointwise
        op = lambda x: conv1x1(x, weight, bias)  # noqa: E731
    else:
        k = weight.shape[0] if weight.ndim == 3 else weight.shape[1]  # noqa: PLR2004 - depthwise or OHWI
        pad = 0 if shifted else k // 2
        if weight.ndim == 3:  # noqa: PLR2004 - depthwise
            op = lambda x: ops.depthwise(x, weight, bias, (stride, stride), (pad, pad), (1, 1))  # noqa: E731
        else:
            op = lambda x: mx.conv2d(x, weight, stride=stride, padding=pad) + bias  # noqa: E731

    def apply(x: mx.array) -> mx.array:
        if shifted:
            x = mx.pad(x, [(0, 0), (0, 2), (0, 2), (0, 0)])
        y = op(x)
        return y * mx.sigmoid(y) if act else y

    return apply


def _excite(a: Mapping[str, mx.array], name: str) -> Callable:
    reduce_w, reduce_b = a[f"{name}.fc1.weight"], a[f"{name}.fc1.bias"]
    expand_w, expand_b = a[f"{name}.fc2.weight"], a[f"{name}.fc2.bias"]

    def apply(x: mx.array) -> mx.array:
        pooled = mx.mean(x.astype(mx.float32), axis=(1, 2)).astype(x.dtype)
        y = mx.addmm(reduce_b, pooled, reduce_w)
        y = mx.addmm(expand_b, y * mx.sigmoid(y), expand_w)
        return x * mx.sigmoid(y)[:, None, None, :]

    return apply


def _block(a: Mapping[str, mx.array], name: str, stage: tuple, index: int, *, shifted: bool) -> Callable:
    """`net._Block` `index` of a `host.STAGES` row."""
    fused, expansion, stride, inputs, outputs, _ = stage
    if index:
        stride, inputs = 1, outputs
    layer = f"{name}.block"
    if fused and expansion == 1:
        path = [_conv(a, f"{layer}.0", stride=stride, shifted=shifted)]
    elif fused:
        path = [_conv(a, f"{layer}.0", stride=stride, shifted=shifted), _conv(a, f"{layer}.1", act=False)]
    else:
        path = [
            _conv(a, f"{layer}.0"),
            _conv(a, f"{layer}.1", stride=stride, shifted=shifted),
            _excite(a, f"{layer}.2"),
            _conv(a, f"{layer}.3", act=False),
        ]
    body = _chain(*path)
    return (lambda x: x + body(x)) if stride == 1 and inputs == outputs else body


def backbone(a: Mapping[str, mx.array]) -> tuple[Callable, Callable]:
    """`(features, head)` of `net.Network` on NHWC: crops in [0, 1] -> last map, -> the head's features."""
    stem = _conv(a, "features.0", stride=2)
    blocks = [
        _block(a, f"features.{number + 1}.{i}", stage, i, shifted=i == 0 and number == host.SHIFTED_STAGE)
        for number, stage in enumerate(host.STAGES)
        for i in range(stage[-1])
    ]
    last = _conv(a, f"features.{len(host.STAGES) + 1}")
    return _chain(lambda x: stem(2 * x - 1), *blocks, last), _conv(a, "head")


def _expectation(p: mx.array, axis: int) -> mx.array:
    """`net._expectation`: the mean position in [0, 1] along `axis` of probabilities over the dims from 2 on."""
    marginal = p.sum(axis=tuple(d for d in range(2, p.ndim) if d != axis))
    return marginal @ mx.linspace(0, 1, marginal.shape[-1])


def decode(features: mx.array, weights: mx.array, biases: mx.array) -> mx.array:
    """`net.decode` of NHWC features, in float32: `[N, P, 6]` (2D crop position, metric point, uncertainty)."""
    n, h, w, _ = features.shape
    logits = conv1x1(features.astype(mx.float32), weights, biases)
    logits = logits.reshape(n, h, w, -1, host.MAPS).transpose(0, 3, 4, 1, 2)  # [N, P, MAPS, h, w]
    points = logits.shape[1]
    metric = mx.softmax(logits[:, :, 1].reshape(n, points, h * w), -1, precise=True).reshape(n, points, h, w)
    volume = mx.softmax(logits[:, :, 2:].reshape(n, points, -1), -1, precise=True)
    volume = volume.reshape(n, points, host.DEPTH, h, w)
    uncertainty = (logits[:, :, 0] * volume.sum(2)).sum((-1, -2))
    uncertainty = mx.logaddexp(uncertainty, mx.array(0.0)) + host.UNCERTAINTY_BIAS
    offset = host.STRIDE // 2
    pixels = mx.stack((_expectation(volume, 4), _expectation(volume, 3)), -1) * host.SPAN + offset
    xy = mx.stack((_expectation(metric, 3), _expectation(metric, 2)), -1)
    xy = (xy * host.SPAN + offset) * (host.BOX_METRES / host.SIZE)
    depth = _expectation(volume, 2) * host.BOX_METRES
    return mx.concatenate((pixels, xy, depth[..., None], uncertainty[..., None]), -1)


def pyramid(image: np.ndarray) -> list[mx.array]:
    """`model.pyramid` of an input `[1, 3, H, W]` in [0, 1]: float16 linear-light levels `[H, W, 3]`."""
    x = mx.array(np.ascontiguousarray(image[0], np.float32)).transpose(1, 2, 0)  # interleaved on the GPU
    linear = (x * 255).astype(mx.float16) * mx.array(1 / 255, mx.float16)
    levels = [mx.power(linear.astype(mx.float32), host.DISPLAY_GAMMA).astype(mx.float16)]
    while len(levels) < host.LEVELS and min(levels[-1].shape[:2]) >= 2:  # noqa: PLR2004 - 2x2 pooling
        h, w = levels[-1].shape[0] // 2, levels[-1].shape[1] // 2
        quads = levels[-1][: 2 * h, : 2 * w].astype(mx.float32).reshape(h, 2, w, 2, 3)
        levels.append(quads.mean((1, 3)).astype(mx.float16))
    mx.eval(levels)
    return levels


def sample(levels: list[mx.array], cameras: host.Crops) -> mx.array:
    """`model.sample`: the crops `[P, 384, 384, 3]` (float16) of the cameras from the image pyramid."""
    side = mx.arange(host.SIZE, dtype=mx.float32)
    x = mx.broadcast_to(side[None, :], (host.SIZE, host.SIZE))
    y = mx.broadcast_to(side[:, None], (host.SIZE, host.SIZE))
    pixels = mx.stack((x, y, mx.ones_like(x)), -1).reshape(-1, 3)
    crops: dict[int, mx.array] = {}
    for level in np.unique(cameras.levels).tolist():
        which = np.nonzero(cameras.levels == level)[0]
        image = levels[level]
        seen = pixels @ mx.array(cameras.homographies[which]).transpose(0, 2, 1)  # [K, 384 * 384, 3]
        position = seen[..., :2] / seen[..., 2:]
        size = mx.array([image.shape[1], image.shape[0]], mx.float32)
        grid = mx.clip(
            mx.nan_to_num(position * (2 / mx.maximum(size - 1, 1)) - 1, nan=-2.0), -2.0, 2.0
        )  # `model.sample`
        grid = grid.astype(mx.float16)  # upstream rounds the grid
        got = ops.grid_sample(
            image.astype(mx.float32)[None],
            grid.astype(mx.float32).reshape(1, -1, host.SIZE, 2),
            align_corners=True,
            border=False,
        )
        got = got.reshape(len(which), host.SIZE, host.SIZE, 3).astype(mx.float16)
        crops.update(zip(which.tolist(), got, strict=True))
    out = mx.stack([crops[i] for i in range(len(cameras.levels))])
    return mx.power(out.astype(mx.float32), host.exponent()).astype(mx.float16)


class MlxPortable(Pose3DRunner):
    """Apple MLX. float16: the network's weights and activations; the crops are float16, the decode float32."""

    dtypes = ("float32", "float16")
    takes_intrinsics = True
    arrays = "numpy"

    def __init__(self, ctx: Context) -> None:
        """The folded network and the localizer field's output convolution from the conversion cache."""
        super().__init__(ctx)

        def build() -> tuple[dict[str, mx.array], dict[str, str]]:
            constants = (np.load(p, allow_pickle=False) for p in ctx.weights()[1:4])
            return arrays(ctx.state_arrays(0, strip=""), *constants), {}

        a = convert_cached(ctx, LAYOUT, build, dtype=ctx.dtype, fp32=("field.",)).arrays
        self.dtype = getattr(mx, ctx.dtype)
        features, head = backbone(a)
        weights, biases = a[WEIGHTS], a[BIASES]
        self.net = _segmented(features, lambda x: decode(head(x), weights, biases))
        self.extra_shapes = host.extra_shapes()

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, boxes: np.ndarray | None, intrinsics: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """2D and 3D joints of the people in `boxes` `[P, 4]` `(x0, y0, x1, y1)`."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        height, width = image.shape[-2:]
        camera = host.default_intrinsics(width, height) if intrinsics is None else np.asarray(intrinsics, np.float32)
        cameras = host.crop_cameras(boxes.astype(np.float32), camera, width, height)
        levels = pyramid(image)
        chunk_size = CHUNKS[self.ctx.dtype]
        parts = []
        for s in range(0, len(boxes), chunk_size):
            chunk = host.Crops(*(a[s : s + chunk_size] for a in cameras))
            got = self.net(sample(levels, chunk).astype(self.dtype))
            mx.eval(got)
            parts.append(np.array(got))
        got = np.concatenate(parts)
        return host.people(got[..., :2], got[..., 2:5], got[..., 5], cameras, camera)


RUNNERS = {"portable_mlx": MlxPortable}
