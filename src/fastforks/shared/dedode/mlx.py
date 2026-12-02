"""DeDoDe's networks on Apple MLX, written in `mlx.core` operations.

The VGG encoders, the `ConvRefiner` decoders, the detector's multi-scale logits and the descriptor sampled at
keypoints (`sparse.sample`'s maths).

Channels last. The eval BatchNorms are folded into the convolutions (float64 on the host, stored once in the run
dtype). In float16 the dense 3 x 3 convolutions that MLX would run as its own Winograd transform (17x the error of the
direct convolution) run as `conv_mlx`'s F(2,3) Winograd instead (about 2x the direct error); the depthwise 5 x 5
convolutions are `graph_mlx`'s kernel. The detector's logits are float32 throughout (their output channel too) and
resized bicubic between scales as upstream; the description values are sampled and blended in float32.

The weights are converted once (`prepare`: float64 folds, the Winograd transforms, the DINOv2 of -G) into the run
dtype and read back from the conversion cache (`fastforks._core.mlx.convert_cached`) with the structure as its
`config`: a hit builds `MlxDetector` / `MlxDescriptor` from arrays only, with no PyTorch network. LoMa converts its
networks' modules in memory (`prepare` + `cast`).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.kernels.conv_mlx import ops as conv_mlx
from fastforks.kernels.graph_mlx.ops import depthwise
from fastforks.shared import mlx_vit
from fastforks.shared.mlx_convcore import _mlx_winograd
from fastforks.shared.mlx_vit import dinov2_layers, dinov2_params, dinov2_table

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .net.dedode import Descriptor, Detector

__all__ = [
    "SOURCES",
    "MlxDescriptor",
    "MlxDetector",
    "cast",
    "dual_softmax_match",
    "fp32_names",
    "prepare",
    "resize",
    "sample_keypoints",
]

SOURCES = (Path(__file__), Path(mlx_vit.__file__))
WINO_M = 2  # F(2,3): the float16 detector logits pick the keypoints; F(4,3) costs recall
PATCH, HEADS, DEPTH = 14, 16, 24  # DINOv2 ViT-L/14
IM2COL_BAND = 1 << 28  # bytes: a bigger im2col matrix runs in bands
EAGER_PIXELS = 1 << 18  # a float32 VGG map above this many pixels is evaluated per stage


def _folded(conv: Any, bn: Any) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN401 - torch modules
    """`conv` followed by the eval `bn`: weight `[O, I/g, kh, kw]` and bias `[O]` (float64)."""
    w = conv.weight.detach().double().numpy()
    b = conv.bias.detach().double().numpy() if conv.bias is not None else np.zeros(w.shape[0])
    if bn is None:
        return w, b
    s = bn.weight.detach().double().numpy() / np.sqrt(bn.running_var.detach().double().numpy() + bn.eps)
    mean, shift = bn.running_mean.detach().double().numpy(), bn.bias.detach().double().numpy()
    return w * s[:, None, None, None], (b - mean) * s + shift


def _arr(a: np.ndarray) -> mx.array:
    return mx.array(np.ascontiguousarray(a, dtype=np.float32))


def _lin(conv: Any) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN401 - a 1 x 1 `nn.Conv2d`: `[I, O]`, `[O]` (float64)
    return conv.weight.detach().double().numpy()[:, :, 0, 0].T, conv.bias.detach().double().numpy()


def fp32_names(k: str) -> bool:
    """The arrays kept float32 whatever the run dtype: the detector's logit head, the DINOv2's position table."""
    return (k.startswith("det.") and ".head." in k) or k.startswith(("desc.dino.pos.", "desc.dino.patch.bias"))


def _prepare_vgg(
    vgg: Any,  # noqa: ANN401 - a torch module
    name: str,
    out: dict[str, mx.array],
    *,
    wino: bool,
) -> list[int]:
    ops: list[int] = []  # 1: a conv + BatchNorm + ReLU, 0: a max-pool
    layers = list(vgg.layers)
    for i, layer in enumerate(layers):
        if hasattr(layer, "weight"):
            if not hasattr(layer, "running_var"):  # the conv (its BatchNorm follows)
                w, b = _folded(layer, layers[i + 1])
                ohwi = w.transpose(0, 2, 3, 1)
                out[f"{name}.enc.{len(ops)}.w"], out[f"{name}.enc.{len(ops)}.b"] = _arr(ohwi), _arr(b)
                if wino:
                    out[f"{name}.enc.{len(ops)}.u"] = conv_mlx.weights(_arr(ohwi), WINO_M, mx.float32)
                ops.append(1)
        elif hasattr(layer, "kernel_size"):
            ops.append(0)
    return ops


def _prepare_refiner(
    m: Any,  # noqa: ANN401 - a torch module
    split: int,
    key: str,
    out: dict[str, mx.array],
) -> int:
    """`ConvRefiner` (BatchNorms folded) -> `key.*`; its hidden block count."""
    b1: Any = m.block1
    w, b = _folded(b1[0], b1[1])  # 1 x 1
    w2, b2 = _lin(b1[3])
    out[f"{key}.in.w"], out[f"{key}.in.b"], out[f"{key}.in.w2"], out[f"{key}.in.b2"] = (
        _arr(w[:, :, 0, 0].T),
        _arr(b),
        _arr(w2),
        _arr(b2),
    )
    for j, blk in enumerate(m.hidden_blocks):
        w, b = _folded(blk[0], blk[1])  # depthwise 5 x 5: [C, 1, 5, 5]
        wp, bp = _lin(blk[3])
        out[f"{key}.hid.{j}.wd"], out[f"{key}.hid.{j}.bd"] = _arr(w[:, 0].transpose(1, 2, 0)), _arr(b)
        out[f"{key}.hid.{j}.wp"], out[f"{key}.hid.{j}.bp"] = _arr(wp), _arr(bp)
    w, b = _lin(m.out_conv)
    out[f"{key}.head.w"], out[f"{key}.head.b"] = _arr(w[:, :split]), _arr(b[:split])  # logits / descriptions
    out[f"{key}.rest.w"], out[f"{key}.rest.b"] = _arr(w[:, split:]), _arr(b[split:])  # the context
    return len(m.hidden_blocks)


def prepare(
    net: Detector | Descriptor, name: str, *, wino: bool, out: dict[str, mx.array] | None = None
) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """The float32 arrays (`name.*`: `det` or `desc`) of a detector / descriptor and the structure to rebuild it.

    `wino`: also the Winograd-domain weights `.u` of the 3 x 3 convolutions (float16 runs). The DINOv2 of a -G
    descriptor is `name.dino.*` (`mlx_vit.dinov2_params`). Arrays are float32 here: `cast` or the conversion cache
    stores them in the run dtype (`fp32_names` stay float32).
    """
    out = {} if out is None else out
    enc: Any = net.encoder
    cfg: dict[str, Any] = {"dino": hasattr(enc, "dinov2")}
    if cfg["dino"]:
        state = {k: v.detach().float() for k, v in enc.dinov2[0].state_dict().items()}
        out.update({f"{name}.dino.{k}": v for k, v in dinov2_params(state, PATCH).items()})
        enc = enc.vgg
    cfg["ops"] = _prepare_vgg(enc, name, out, wino=wino)
    dec: Any = net.decoder
    cfg["split"] = int(dec.num_prototypes)
    cfg["hidden"] = [
        _prepare_refiner(m, cfg["split"], f"{name}.dec.{i}", out) for i, m in enumerate(dec.layers.values())
    ]
    return out, cfg


def cast(arrays: Mapping[str, mx.array], dtype: mx.Dtype) -> dict[str, mx.array]:
    """`arrays` (float32) in the run `dtype` except `fp32_names`, evaluated one by one."""
    out = {}
    for k, a in arrays.items():
        out[k] = a if fp32_names(k) else a.astype(dtype)
        mx.eval(out[k])
    return out


class _Conv3:
    """A dense 3 x 3 conv (padding 1, stride 1) with a folded BatchNorm and ReLU."""

    def __init__(self, a: Mapping[str, mx.array], key: str) -> None:
        self.w, self.b, self.u = a[f"{key}.w"], a[f"{key}.b"], a.get(f"{key}.u")
        self.cout = self.w.shape[0]
        self.w32 = None  # float32 weights for a float16 Winograd-shaped conv `conv_mlx` declines (built on demand)

    def __call__(self, x: mx.array) -> mx.array:
        if self.u is not None and conv_mlx.supported(x.shape, self.cout):
            return conv_mlx.conv3x3(x, self.u, self.b, m=WINO_M, act=1)
        positions = x.shape[1] * x.shape[2]
        if x.dtype == mx.float16 and _mlx_winograd(self.w.shape, self.cout, (1, 1), (1, 1), 1, positions):
            if self.w32 is None:
                self.w32 = self.w.astype(mx.float32), self.b.astype(mx.float32)
            w, b = self.w32
            return mx.maximum(mx.conv2d(x.astype(mx.float32), w, padding=1) + b, 0).astype(x.dtype)
        cols = x.size * 9 * x.dtype.size  # the im2col matrix of this convolution
        bands = min(-(-cols // IM2COL_BAND), x.shape[1] // 8)
        if bands <= 1:
            return mx.maximum(mx.conv2d(x, self.w, padding=1) + self.b, 0)
        # eager use only (a `_Vgg` call): output-row bands, each evaluated, bound the im2col transient
        xp = mx.pad(x, [(0, 0), (1, 1), (0, 0), (0, 0)])
        rows, outs = -(-x.shape[1] // bands), []
        for r in range(0, x.shape[1], rows):
            outs.append(mx.maximum(mx.conv2d(xp[:, r : r + rows + 2], self.w, padding=(0, 1)) + self.b, 0))
            mx.eval(outs[-1])
        return mx.concatenate(outs, 1)


def _pool(x: mx.array) -> mx.array:
    """`nn.MaxPool2d(2, 2)` (floor)."""
    _, h, w, c = x.shape
    x = x[:, : h // 2 * 2, : w // 2 * 2]
    return x.reshape(1, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


class _Vgg:
    """`VGG`: the features before each max-pool (channels last) and their sizes."""

    def __init__(self, a: Mapping[str, mx.array], name: str, ops: list[int]) -> None:
        self.ops = [_Conv3(a, f"{name}.enc.{i}") if op else None for i, op in enumerate(ops)]

    def __call__(self, x: mx.array) -> list[mx.array]:
        feats = []
        pools = self.ops.count(None)
        for op in self.ops:
            if op is None:
                if x.dtype == mx.float16 or x.shape[1] * x.shape[2] > EAGER_PIXELS:
                    mx.eval(x)  # one stage's temporaries at a time (small float32 maps are faster as one graph)
                feats.append(x)
                if len(feats) == pools:
                    break  # the last max-pool's output is not a feature
                x = _pool(x)
            else:
                x = op(x)
        return feats


class _Refiner:
    """`ConvRefiner` (BatchNorms folded): `[1, H, W, in]` -> its 1 x 1 output, split at the prototypes."""

    def __init__(self, a: Mapping[str, mx.array], key: str, hidden: int) -> None:
        self.b1 = tuple(a[f"{key}.in.{n}"] for n in ("w", "b", "w2", "b2"))
        self.hidden = [tuple(a[f"{key}.hid.{j}.{n}"] for n in ("wd", "bd", "wp", "bp")) for j in range(hidden)]
        self.head = a[f"{key}.head.w"], a[f"{key}.head.b"]  # the prototypes (logits / descriptions)
        self.rest = a[f"{key}.rest.w"], a[f"{key}.rest.b"]  # the context

    def hidden_map(self, x: mx.array) -> mx.array:
        """`(hidden_blocks(block1(x)) + block1(x)) / 1.4`, the input of `out_conv`."""
        w1, b1, w2, b2 = self.b1
        x0 = mx.maximum(x @ w1 + b1, 0) @ w2 + b2
        h = x0
        for wd, bd, wp, bp in self.hidden:
            h = mx.maximum(depthwise(h, wd, bd, (1, 1), (2, 2), (1, 1)), 0) @ wp + bp
        return (h + x0) / 1.4

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        h = self.hidden_map(x)
        w, b = self.head
        return h.astype(w.dtype) @ w + b, h @ self.rest[0] + self.rest[1]


def _taps(n_in: int, n_out: int, *, cubic: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """`F.interpolate(align_corners=False)` along one axis: (input index, weight) per tap, as torch computes them."""
    scale = np.float32(n_in / n_out)
    real = scale * (np.arange(n_out, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5)
    if not cubic:
        real = np.maximum(real, np.float32(0))
        i0 = np.floor(real).astype(np.int32)
        t = (real - i0).astype(np.float32)
        return [(np.minimum(i0, n_in - 1), 1 - t), (np.minimum(i0 + 1, n_in - 1), t)]
    i0 = np.floor(real).astype(np.int32)
    t = (real - i0).astype(np.float32)
    a = np.float32(-0.75)

    def c1(x: np.ndarray) -> np.ndarray:
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def c2(x: np.ndarray) -> np.ndarray:
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    weights = [c2(t + 1), c1(t), c1(1 - t), c2(2 - t)]
    return [(np.clip(i0 + k - 1, 0, n_in - 1), wk.astype(np.float32)) for k, wk in enumerate(weights)]


def resize(x: mx.array, size: tuple[int, int], *, cubic: bool = False) -> mx.array:
    """`F.interpolate(mode="bilinear" | "bicubic", align_corners=False)` of `[1, H, W, C]` to `size`, in x's dtype."""
    for axis, n in ((1, size[0]), (2, size[1])):
        if x.shape[axis] == n:
            continue
        shape = [1, 1, 1, 1]
        shape[axis] = n
        terms = [
            mx.take(x, mx.array(idx), axis=axis) * mx.array(wt.reshape(shape)).astype(x.dtype)
            for idx, wt in _taps(x.shape[axis], n, cubic=cubic)
        ]
        x = sum(terms[1:], terms[0])
    return x


class MlxDetector:
    """`Detector` (DeDoDe-L or DaD's S): a normalised `[1, H, W, 3]` float32 image -> float32 logits `[H, W]`."""

    def __init__(self, arrays: Mapping[str, mx.array], cfg: Mapping[str, Any], dtype: str) -> None:
        """The detector from `prepare`'s arrays (`det.*`, in `dtype` as `cast` or the conversion cache give them)."""
        self.dtype = getattr(mx, dtype)
        self.encoder = _Vgg(arrays, "det", cfg["ops"])
        self.layers = [_Refiner(arrays, f"det.dec.{i}", n) for i, n in enumerate(cfg["hidden"])]

    @classmethod
    def from_torch(cls, net: Detector, dtype: str) -> MlxDetector:
        """Copy the weights of `net` (eval, float32) to MLX in `dtype` (the name)."""
        dt = getattr(mx, dtype)
        arrays, cfg = prepare(net, "det", wino=dt == mx.float16)
        return cls(cast(arrays, dt), cfg, dtype)

    def __call__(self, x: mx.array) -> mx.array:
        """The logits of `x`, each scale evaluated in turn."""
        feats = self.encoder(x.astype(self.dtype))
        logits = context = None
        last = len(self.layers) - 1
        for i, layer in enumerate(self.layers):
            f = feats.pop()
            delta, context = layer(f if context is None else mx.concatenate([f, context], axis=-1))
            logits = delta if logits is None else logits + delta
            if i < last:
                size = feats[-1].shape[1:3]
                logits = resize(logits, size, cubic=True)
                context = resize(context.astype(mx.float32), size).astype(self.dtype)
            mx.eval(logits, context)
        assert logits is not None  # noqa: S101 - every detector has scales
        return logits[0, ..., 0]


class MlxDescriptor:
    """`Descriptor` (DeDoDe-B / -G, LoMa's small ones) sampled at keypoints.

    A `[1, S, S, 3]` float32 image and normalised keypoints `[N, 2]` -> their float32 descriptions
    `[N, num_prototypes]` (`sparse.sample`: the finest scale's projection only at the four pixels around each
    keypoint).
    """

    def __init__(self, arrays: Mapping[str, mx.array], cfg: Mapping[str, Any], dtype: str) -> None:
        """The descriptor from `prepare`'s arrays (`desc.*`, in `dtype` as `cast` or the conversion cache give them)."""
        self.dtype = getattr(mx, dtype)
        self.dino = None
        if cfg["dino"]:
            dino = {k.removeprefix("desc.dino."): v for k, v in arrays.items() if k.startswith("desc.dino.")}
            self._host = {k: np.array(dino.pop(k)) for k in ("pos.cls", "pos.grid", "patch.bias")}
            self._tables: dict[tuple[int, int], mx.array] = {}
            self.dino = dino
        self.encoder = _Vgg(arrays, "desc", cfg["ops"])
        self.protos = cfg["split"]
        self.layers = [_Refiner(arrays, f"desc.dec.{i}", n) for i, n in enumerate(cfg["hidden"])]

    @classmethod
    def from_torch(cls, net: Descriptor, dtype: str) -> MlxDescriptor:
        """Copy the weights of `net` (eval, float32; its DINOv2 too) to MLX in `dtype` (the name)."""
        dt = getattr(mx, dtype)
        arrays, cfg = prepare(net, "desc", wino=dt == mx.float16)
        return cls(cast(arrays, dt), cfg, dtype)

    def _tokens(self, x: mx.array) -> mx.array:
        """The DINOv2's normalised patch tokens as a `[1, h/14, w/14, 1024]` map."""
        assert self.dino is not None  # noqa: S101 - only with a DINOv2
        h0, w0 = x.shape[1] // PATCH, x.shape[2] // PATCH
        if (h0, w0) not in self._tables:
            h = self._host
            self._tables[h0, w0] = mx.array(dinov2_table(h["pos.cls"], h["pos.grid"], h["patch.bias"], h0, w0))
        table = self._tables[h0, w0].astype(self.dtype)
        tokens = dinov2_layers(self.dino, HEADS, x.transpose(0, 3, 1, 2), table, (DEPTH,))[0][:, 1:]
        return tokens.reshape(1, h0, w0, -1)

    def __call__(self, x: mx.array, keypoints: mx.array) -> mx.array:
        """The descriptions of `keypoints` in the image `x`."""
        x = x.astype(self.dtype)
        feats = self.encoder(x)
        if self.dino is not None:
            feats.append(self._tokens(x))
            mx.eval(feats[-1])
        prior = context = None
        n = len(self.layers)
        for i, layer in enumerate(self.layers[:-1]):
            f = feats.pop()
            delta, context = layer(f if context is None else mx.concatenate([f, context], axis=-1))
            prior = delta if prior is None else delta + prior
            size = feats[-1].shape[1:3]
            context = resize(context, size)
            if i < n - 2:
                prior = resize(prior, size)
            mx.eval(prior, context)
        assert prior is not None  # noqa: S101 - multi-scale decoders only
        assert context is not None  # noqa: S101
        f = feats.pop()
        hidden = self.layers[-1].hidden_map(mx.concatenate([f, context], axis=-1))
        return self._sample(hidden, prior, keypoints)

    def _sample(self, hidden: mx.array, prior: mx.array, keypoints: mx.array) -> mx.array:
        """`sparse.sample` from the finest map's `out_conv` input: the four neighbours, blended with the prior."""
        _, h, w, c = hidden.shape
        kp = keypoints.astype(mx.float32)
        x = ((kp[:, 0] + 1) * w - 1) / 2
        y = ((kp[:, 1] + 1) * h - 1) / 2
        x0, y0 = mx.floor(x), mx.floor(y)
        wx, wy = x - x0, y - y0
        ix = mx.stack([x0, x0 + 1, x0, x0 + 1])
        iy = mx.stack([y0, y0, y0 + 1, y0 + 1])
        weights = mx.stack([(1 - wx) * (1 - wy), wx * (1 - wy), (1 - wx) * wy, wx * wy])
        weights = mx.where((ix < 0) | (ix >= w) | (iy < 0) | (iy >= h), 0, weights)
        ix, iy = mx.clip(ix, 0, w - 1), mx.clip(iy, 0, h - 1)
        points = hidden.reshape(h * w, c)[(iy * w + ix).astype(mx.int32)]  # [4, N, C]
        wo, bo = self.layers[-1].head
        delta = points @ wo + bo
        # the prior resized bilinear (border replicated) at the same pixel centres
        _, ch, cw, cp = prior.shape
        cx = mx.maximum((ix + 0.5) * (cw / w) - 0.5, 0)
        cy = mx.maximum((iy + 0.5) * (ch / h) - 0.5, 0)
        left, top = mx.floor(cx), mx.floor(cy)
        fx, fy = (cx - left)[..., None], (cy - top)[..., None]
        right, bottom = mx.minimum(left + 1, cw - 1), mx.minimum(top + 1, ch - 1)
        flat = prior.reshape(ch * cw, cp)

        def at(r: mx.array, col: mx.array) -> mx.array:
            return flat[(r * cw + col).astype(mx.int32)].astype(mx.float32)

        upper = (1 - fx) * at(top, left) + fx * at(top, right)
        lower = (1 - fx) * at(bottom, left) + fx * at(bottom, right)
        resized = ((1 - fy) * upper + fy * lower).astype(prior.dtype)
        values = (delta + resized).astype(mx.float32)
        return (values * weights[..., None]).sum(axis=0)


def _linspace(n: int) -> np.ndarray:
    """`torch.linspace(-1 + 1 / n, 1 - 1 / n, n)`: the normalised pixel centres (float32)."""
    return np.linspace(-1 + 1 / n, 1 - 1 / n, n).astype(np.float32)


def sample_keypoints(logits: mx.array, k: int) -> tuple[mx.array, mx.array]:
    """Upstream `detect` (`net.dedode.sample_keypoints`): float32 logits `[H, W]` -> normalised keypoints `[k, 2]`.

    The softmax over all pixels reweighted by the inverse square root of the local density (51-tap Gaussian along
    both axes), the `k` best pixels (best first). Also their scores `[k]`.
    """
    h, w = logits.shape
    score = mx.softmax(logits.reshape(-1)).reshape(1, h, w, 1)
    taps = mx.array(np.exp(-(np.linspace(-2, 2, 51, dtype=np.float32) ** 2)))
    density = mx.conv2d((score + 1e-6) * 10000, taps.reshape(1, 1, 51, 1), padding=(0, 25))
    density = mx.conv2d(density, taps.reshape(1, 51, 1, 1), padding=(25, 0))
    flat = (score * (density + 1e-8) ** -0.5).reshape(-1)
    k = min(k, h * w)
    top = mx.argpartition(-flat, k - 1)[:k]
    inds = top[mx.argsort(-flat[top])]  # `torch.topk`'s order: best first
    xs, ys = mx.array(_linspace(w)), mx.array(_linspace(h))
    return mx.stack([xs[inds % w], ys[inds // w]], axis=-1), flat[inds]


def dual_softmax_match(
    desc_a: mx.array, desc_b: mx.array, inv_temp: float, threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    """Upstream `DualSoftMaxMatcher.match(normalize=True)`: mutual maxima of the dual softmax above `threshold`.

    The two softmaxes are one expression of log-sum-exps, so no `[N, M]` matrix beyond the correlation and the
    probabilities is made; mutual maxima are read from the row and column arg-maxima (ties keep the first). Returns
    the index pairs `[K, 2]` (row-major order) and their probability `[K]` as NumPy.
    """
    a = desc_a / mx.linalg.norm(desc_a, axis=-1, keepdims=True)
    b = desc_b / mx.linalg.norm(desc_b, axis=-1, keepdims=True)
    corr = (a @ b.T) * inv_temp
    p = mx.exp(2 * corr - mx.logsumexp(corr, axis=0, keepdims=True) - mx.logsumexp(corr, axis=1, keepdims=True))
    best_col, best_row = mx.argmax(p, axis=1), mx.argmax(p, axis=0)
    rows = mx.arange(p.shape[0])
    score = mx.take_along_axis(p, best_col[:, None], axis=1)[:, 0]
    keep = (best_row[best_col] == rows) & (score > threshold)
    mx.eval(keep, best_col, score)
    idx = np.flatnonzero(np.array(keep))
    cols = np.array(best_col)[idx]
    return np.stack([idx, cols], axis=-1).astype(np.int64), np.array(score)[idx]
