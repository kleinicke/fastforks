"""RoMa v1 in MLX operations, channels last, no exported graph.

The DINOv2 + VGG19-BN encoder, the Gaussian-process match, the transformer classifier and the convolutional refiners
(`net/roma.py`).

Both images of a pair go through the encoders as one batch. The eval BatchNorms are folded into their convolutions in
float64 at conversion (the VGG, the projections and the refiners' depthwise convolutions). A refiner's channel count
(1377, 1137, 569, ...) is padded to a multiple of 4 with zero channels, which the depthwise kernel needs; they stay zero
through every block.

float16: the DINOv2 trunk, the VGG, the projections, the transformer classifier and the refiner blocks run in float16;
float32 stays for the Gaussian process (cosine kernel, Cholesky solve), the warps and the certainty logit with
everything derived from them, and the displacement embedding. The local correlation and the bilinear sampling read the
features in the run dtype and accumulate in float32.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm, bilinear_nhwc, depthwise
from fastforks.kernels.roma_mlx.ops import correlation, sample
from fastforks.shared import mlx_resize, mlx_vit

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

LAYOUT = "romav1-v1"  # roma_outdoor.pth: the VGG, the decoder
DINO_LAYOUT = "romav1-dino-v1"  # dinov2_vitl14_pretrain.pth (`mlx_vit.dinov2_params`)
SOURCES = (Path(__file__),)
DINO_SOURCES = (Path(__file__), Path(mlx_vit.__file__))
DINO_FP32 = ("pos.cls", "pos.grid", "patch.bias")  # the host tables (`mlx_vit.dinov2_table`)

TRAIN_RES = 560  # upstream's training resolution: the denominator of the refiners' displacement scale
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PATCH, HEADS, DEPTH = 14, 16, 24  # DINOv2 ViT-L/14
VGG = (64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512)
SCALES = ("16", "8", "4", "2", "1")
DIMS = {"16": (1024, 512), "8": (512, 512), "4": (256, 256), "2": (128, 64), "1": (64, 9)}  # proj: (in, out)
REFINERS = {"16": (128, 7), "8": (64, 3), "4": (32, 2), "2": (16, 0), "1": (6, 0)}  # (displacement embedding, radius)
BLOCKS = 9  # block1 + 8 hidden blocks
CLASSIFIER_DEPTH, CLASSIFIER_HEADS, CLASSIFIER_EPS = 5, 8, 1e-5
ANCHORS = 64  # the classifier's 64 x 64 anchors (+ 1 certainty logit)
REFINE_INIT = 4  # upstream Decoder.refine_init
STEP = 2  # refiner blocks per evaluation


def refiner_dim(scale: str) -> int:
    """Channels of the refiner's blocks: 2 projections, the displacement embedding, the correlation window."""
    emb, radius = REFINERS[scale]
    out = DIMS[scale][1]
    return 2 * out + emb + ((2 * radius + 1) ** 2 if radius else 0)


def padded(c: int) -> int:
    """`c` rounded up to a multiple of 4 (the depthwise kernel's vector width)."""
    return c + (-c) % 4


def fp32(k: str) -> bool:
    """Arrays kept float32 whatever the run dtype: the Gaussian process, the displacement embedding."""
    return k.startswith("gp.") or ".disp." in k


# --------------------------------------------------------------------------- conversion


class _Converter:
    """The checkpoint's tensors in float64 numpy, each read once; `put` stores the converted float32 arrays."""

    def __init__(self, state: Mapping[str, torch.Tensor]) -> None:
        self.state = state
        self.used: set[str] = set()
        self.out: dict[str, mx.array] = {}

    def take(self, k: str) -> np.ndarray:
        self.used.add(k)
        return f64(self.state[k])

    def put(self, k: str, a: np.ndarray) -> None:
        self.out[k] = mx.array(np.ascontiguousarray(a, dtype=np.float32))

    def folded(self, conv: str, bn: str) -> tuple[np.ndarray, np.ndarray]:
        """A convolution's weight `[O, I, kh, kw]` and bias with the eval BatchNorm after it folded in."""
        w, b = self.take(f"{conv}.weight"), self.take(f"{conv}.bias")
        s = self.take(f"{bn}.weight") / np.sqrt(self.take(f"{bn}.running_var") + 1e-5)
        return w * s.reshape(-1, 1, 1, 1), (b - self.take(f"{bn}.running_mean")) * s + self.take(f"{bn}.bias")

    def vgg(self) -> None:
        i = 0  # the layer index in upstream's `features` list (conv, BatchNorm, ReLU; max-pools in between)
        n = 0
        for v in VGG:
            if v == "M":
                i += 1
                continue
            w, b = self.folded(f"encoder.cnn.layers.{i}", f"encoder.cnn.layers.{i + 1}")
            self.put(f"vgg.{n}.w", w.transpose(0, 2, 3, 1))  # [O, 3, 3, I]
            self.put(f"vgg.{n}.b", b)
            i, n = i + 3, n + 1

    def refiner(self, s: str) -> None:
        w, b = self.folded(f"decoder.proj.{s}.0", f"decoder.proj.{s}.1")
        self.put(f"proj.{s}.w", w[:, :, 0, 0].T)
        self.put(f"proj.{s}.b", b)
        r, cp = f"decoder.conv_refiner.{s}", padded(refiner_dim(s))
        for k in range(BLOCKS):
            blk = f"{r}.block1" if k == 0 else f"{r}.hidden_blocks.{k - 1}"
            w, b = self.folded(f"{blk}.0", f"{blk}.1")  # depthwise 5 x 5: [C, 1, 5, 5]
            self.put(f"ref.{s}.{k}.dw.w", _pad_to(w[:, 0].transpose(1, 2, 0), 2, cp))  # [5, 5, Cp]
            self.put(f"ref.{s}.{k}.dw.b", _pad_to(b, 0, cp))
            w = self.take(f"{blk}.3.weight")[:, :, 0, 0].T  # [I, O]
            self.put(f"ref.{s}.{k}.pw.w", _pad_to(_pad_to(w, 0, cp), 1, cp))
            self.put(f"ref.{s}.{k}.pw.b", _pad_to(self.take(f"{blk}.3.bias"), 0, cp))
        self.put(f"ref.{s}.out.w", _pad_to(self.take(f"{r}.out_conv.weight")[:, :, 0, 0].T, 0, cp))  # [Cp, 3]
        self.put(f"ref.{s}.out.b", self.take(f"{r}.out_conv.bias"))
        self.put(f"ref.{s}.disp.w", self.take(f"{r}.disp_emb.weight")[:, :, 0, 0].T)  # [2, E]
        self.put(f"ref.{s}.disp.b", self.take(f"{r}.disp_emb.bias"))

    def classifier(self) -> None:
        ed = "decoder.embedding_decoder"
        for i in range(CLASSIFIER_DEPTH):
            b = f"{ed}.blocks.{i}"
            for name in ("norm1", "norm2"):
                self.put(f"blocks.{i}.{name}.weight", self.take(f"{b}.{name}.weight"))
                self.put(f"blocks.{i}.{name}.bias", self.take(f"{b}.{name}.bias"))
            self.put(f"blocks.{i}.qkv.weight", self.take(f"{b}.attn.qkv.weight").T)
            self.put(f"blocks.{i}.qkv.bias", np.zeros(3 * 1024))  # upstream's qkv has no bias
            self.put(f"blocks.{i}.proj.weight", self.take(f"{b}.attn.proj.weight").T)
            self.put(f"blocks.{i}.proj.bias", self.take(f"{b}.attn.proj.bias"))
            for name in ("fc1", "fc2"):
                self.put(f"blocks.{i}.{name}.weight", self.take(f"{b}.mlp.{name}.weight").T)
                self.put(f"blocks.{i}.{name}.bias", self.take(f"{b}.mlp.{name}.bias"))
        self.put("to_out.w", self.take(f"{ed}.to_out.weight").T)  # [1024, 4097]
        self.put("to_out.b", self.take(f"{ed}.to_out.bias"))
        self.put("gp.w", self.take("decoder.gps.16.pos_conv.weight")[:, :, 0, 0].T)  # [2, 512]
        self.put("gp.b", self.take("decoder.gps.16.pos_conv.bias"))


def _pad_to(a: np.ndarray, axis: int, size: int) -> np.ndarray:
    width = [(0, 0)] * a.ndim
    width[axis] = (0, size - a.shape[axis])
    return np.pad(a, width)


def prepare(state: Mapping[str, torch.Tensor]) -> dict[str, mx.array]:
    """`roma_outdoor.pth` (torch tensors) -> float32 arrays: BatchNorms folded (float64), linear weights `[in, out]`."""
    c = _Converter(state)
    c.vgg()
    for s in SCALES:
        c.refiner(s)
    c.classifier()
    left = {k for k in state if not k.endswith("num_batches_tracked")} - c.used
    if left:
        msg = f"romav1: checkpoint tensors not converted: {sorted(left)[:5]}"
        raise ValueError(msg)
    return c.out


def prepare_dino(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:
    """`dinov2_vitl14_pretrain.pth` -> `mlx_vit.dinov2_params`' arrays (float32)."""
    return mlx_vit.dinov2_params(state, PATCH)


# --------------------------------------------------------------------------- small ops


def _pool(x: mx.array) -> mx.array:
    """`nn.MaxPool2d(2, 2)` (floor) of `[N, H, W, C]`."""
    n, h, w, c = x.shape
    return x[:, : h // 2 * 2, : w // 2 * 2].reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


_bias_relu = mx.compile(lambda y, b: mx.maximum(y + b, 0), shapeless=True)


def _linspace(n: int) -> np.ndarray:
    return np.linspace(-1 + 1 / n, 1 - 1 / n, n, dtype=np.float32)


def _anchors() -> mx.array:
    """The classifier's anchor grid `[4096, 2]` (x, y), row-major over y."""
    a = _linspace(ANCHORS)
    gy, gx = np.meshgrid(a, a, indexing="ij")
    return mx.array(np.stack((gx, gy), -1).reshape(-1, 2))


def cls_to_flow(cls: mx.array, anchors: mx.array) -> mx.array:
    """Upstream `cls_to_flow_refine`: `[B, N, 4096]` logits -> `[B, N, 2]` (the mode's and 4 neighbours' anchors)."""
    c = cls.shape[-1]
    p = mx.softmax(cls.astype(mx.float32), axis=-1)
    mode = mx.argmax(p, axis=-1).astype(mx.int32)
    index = mx.clip(mx.stack([mode - 1, mode, mode + 1, mode - ANCHORS, mode + ANCHORS], axis=-1), 0, c - 1)
    near = mx.take_along_axis(p, index, axis=-1)  # [B, N, 5]
    flow = mx.sum(near[..., None] * anchors[index], axis=-2)
    return flow / mx.sum(near, axis=-1, keepdims=True)


def resize(x: mx.array, size: tuple[int, int]) -> mx.array:
    """Bilinear (`align_corners=False`, no antialiasing) of `[N, H, W, C]` float32."""
    h, w = x.shape[1:3]
    if (h, w) == tuple(size):
        return x
    return bilinear_nhwc(
        x,
        tuple(size),
        (float(np.float32(h) / np.float32(size[0])), float(np.float32(w) / np.float32(size[1]))),
        align=False,
    )


# --------------------------------------------------------------------------- the network


class MlxRoma:
    """The matcher of one loaded model: `(image1, image2, coarse, fine)` -> pixel warp and certainty."""

    def __init__(self, arrays: dict[str, mx.array], dino: dict[str, mx.array], dtype: str) -> None:
        """`arrays`, `dino`: the conversion caches' arrays (in the run dtype, the float32 tables aside)."""
        self.dtype = getattr(mx, dtype)
        self.host = {k: np.array(dino.pop(k)) for k in DINO_FP32}  # float32 tables, interpolated on the host
        self.dino = dino
        self.a = arrays
        mx.eval(list(dino.values()), list(arrays.values()))
        self.trunk = mlx_vit.Stepped(dino, DEPTH, HEADS, mlx_vit.EPS)
        self.classifier = mlx_vit.Stepped(arrays, CLASSIFIER_DEPTH, CLASSIFIER_HEADS, CLASSIFIER_EPS)
        self.anchors = _anchors()
        self.tables: dict[tuple[int, int], mx.array] = {}
        self.grids: dict[tuple[int, int], mx.array] = {}

    # ---- inputs
    def _prep(self, image: mx.array, size: int) -> mx.array:
        """`[B, 3, H, W]` in 0..1 -> `[B, size, size, 3]` normalised (bicubic antialiased, as upstream's transform)."""
        y = mlx_resize.antialias(image, (size, size), "bicubic", MEAN, STD)
        return y.transpose(0, 2, 3, 1).astype(self.dtype)

    def _grid(self, h: int, w: int) -> mx.array:
        """Pixel centres in normalised `(x, y)`, `[1, h, w, 2]` float32."""
        if (h, w) not in self.grids:
            yy, xx = np.meshgrid(_linspace(h), _linspace(w), indexing="ij")
            self.grids[h, w] = mx.array(np.stack((xx, yy), -1)[None])
        return self.grids[h, w]

    # ---- encoders
    def _table(self, h0: int, w0: int) -> mx.array:
        if (h0, w0) not in self.tables:
            t = mlx_vit.dinov2_table(self.host["pos.cls"], self.host["pos.grid"], self.host["patch.bias"], h0, w0)
            self.tables = {(h0, w0): mx.array(t).astype(self.dtype)}
            mx.eval(self.tables[h0, w0])
        return self.tables[h0, w0]

    def _dino(self, x: mx.array) -> mx.array:
        """Normalised `[N, H, W, 3]` -> the last block's normalised patch tokens `[N, H/14, W/14, 1024]`."""
        n, h, w, _ = x.shape
        h0, w0 = h // PATCH, w // PATCH
        table = self._table(h0, w0)
        t = x.reshape(n, h0, PATCH, w0, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, h0 * w0, PATCH * PATCH * 3)
        t = t @ self.dino["patch.weight"] + table[1:]
        t = mx.concatenate([mx.broadcast_to(table[:1], (n, 1, table.shape[1])), t], axis=1)
        t, _ = self.trunk(t)
        t = auto_layer_norm(t, self.dino["norm.weight"], self.dino["norm.bias"], mlx_vit.EPS)
        return t[:, 1:].reshape(n, h0, w0, -1)

    def _vgg(self, x: mx.array) -> dict[int, mx.array]:
        """The features before each max-pool and the last one (strides 1, 2, 4, 8), channels last."""
        feats: dict[int, mx.array] = {}
        scale, n = 1, 0
        for v in VGG:
            if v == "M":
                mx.eval(x)  # one stage's temporaries at a time
                feats[scale] = x
                x = _pool(x)
                scale *= 2
            else:
                x = _bias_relu(mx.conv2d(x, self.a[f"vgg.{n}.w"], padding=1), self.a[f"vgg.{n}.b"])
                n += 1
        mx.eval(x)
        feats[scale] = x
        return feats

    # ---- decoder
    def _proj(self, s: str, f: mx.array) -> mx.array:
        n, h, w, c = f.shape
        y = mx.addmm(self.a[f"proj.{s}.b"], f.reshape(-1, c), self.a[f"proj.{s}.w"])
        return y.reshape(n, h, w, -1)

    def _gp(self, x: mx.array, y: mx.array) -> mx.array:
        """The Gaussian-process posterior mean of `x` given `y` (`[B, h, w, 512]` features), float32 throughout."""
        b, h, w, c = x.shape
        n = h * w
        grid = self._grid(h, w).reshape(1, n, 2)
        f = mx.cos(8 * math.pi * (grid @ self.a["gp.w"] + self.a["gp.b"]))  # [1, N, 512]
        x, y = x.reshape(b, n, c).astype(mx.float32), y.reshape(b, n, c).astype(mx.float32)

        def kernel(p: mx.array, q: mx.array) -> mx.array:
            norms = mx.sqrt(mx.sum(p * p, axis=-1))[..., None] * mx.sqrt(mx.sum(q * q, axis=-1))[:, None]
            return mx.exp((p @ q.transpose(0, 2, 1) / (norms + 1e-6) - 1.0) / 0.2)

        cov = kernel(y, y) + 0.1 * mx.eye(n)[None]
        lower = mx.linalg.cholesky(cov, stream=mx.cpu)
        z = mx.linalg.solve_triangular(lower, mx.broadcast_to(f, (b, n, f.shape[-1])), upper=False, stream=mx.cpu)
        sol = mx.linalg.solve_triangular(lower.transpose(0, 2, 1), z, upper=True, stream=mx.cpu)
        return (kernel(x, y) @ sol).reshape(b, h, w, -1)

    def _classify(self, post: mx.array, x: mx.array) -> mx.array:
        """The transformer classifier over `concat(posterior, x)`: `[B, h, w, 4097]` logits."""
        b, h, w, _ = x.shape
        t = mx.concatenate([post.astype(self.dtype), x], axis=-1).reshape(b, h * w, -1)
        t, _ = self.classifier(t)
        out = mx.addmm(self.a["to_out.b"], t, self.a["to_out.w"])
        return out.reshape(b, h, w, -1)

    def _refine(self, s: str, x: mx.array, y: mx.array, flow: mx.array, factor: float) -> mx.array:
        """`ConvRefiner`: `(delta_flow, delta_certainty)` as `[B, h, w, 3]` float32."""
        a, dt = self.a, self.dtype
        b, h, w, _ = x.shape
        radius = REFINERS[s][1]
        emb = ((flow - self._grid(h, w)) * (40 / 32 * factor)) @ a[f"ref.{s}.disp.w"] + a[f"ref.{s}.disp.b"]
        parts = [x, sample(y, flow).astype(dt), emb.astype(dt)]
        if radius:
            parts.append(correlation(x, y, flow, radius).astype(dt))
        c = refiner_dim(s)
        if padded(c) != c:
            parts.append(mx.zeros((b, h, w, padded(c) - c), dt))
        d = mx.concatenate(parts, axis=-1)
        cp = d.shape[-1]
        for k in range(BLOCKS):
            d = _relu(depthwise(d, a[f"ref.{s}.{k}.dw.w"], a[f"ref.{s}.{k}.dw.b"], (1, 1), (2, 2), (1, 1)))
            d = mx.addmm(a[f"ref.{s}.{k}.pw.b"], d.reshape(-1, cp), a[f"ref.{s}.{k}.pw.w"]).reshape(b, h, w, cp)
            if (k + 1) % STEP == 0:
                mx.eval(d)  # free the blocks' temporaries (a lazy chain of the 27 maps is the stride-4 peak)
        out = d.reshape(-1, cp) @ a[f"ref.{s}.out.w"]
        return out.astype(mx.float32).reshape(b, h, w, 3) + a[f"ref.{s}.out.b"].astype(mx.float32)

    def _decode(
        self,
        feats: dict[int, tuple[mx.array, mx.array]],
        batch: int,
        factor: float,
        scales: tuple[str, ...],
        state: mx.array | None,
    ) -> tuple[mx.array, mx.array | None]:
        """The refinement passes: `([B, h, w, 3] flow + certainty logit at stride 1, the stride-16 certainty)`."""
        sizes = {k: v[0].shape[1:3] for k, v in feats.items()}
        h, w = sizes[1]
        low = None
        if state is not None:
            state = resize(state, sizes[int(scales[0])])
        for s in scales:
            ins = int(s)
            f1, f2 = feats.pop(ins)
            x, y = self._proj(s, f1), self._proj(s, f2)
            del f1, f2
            mx.eval(x, y)  # the encoder's maps are freed before the refiner's blocks run
            if s == "16":
                logits = self._classify(self._gp(x, y), x)
                state = mx.concatenate(
                    [
                        cls_to_flow(logits[..., :-1].reshape(batch, -1, ANCHORS**2), self.anchors).reshape(
                            *x.shape[:3], 2
                        ),
                        logits[..., -1:].astype(mx.float32),
                    ],
                    axis=-1,
                )
            assert state is not None  # noqa: S101 - set by the stride-16 scale or passed in
            delta = self._refine(s, x, y, state[..., :2], factor)
            scale = mx.array([ins / (REFINE_INIT * w), ins / (REFINE_INIT * h), 1.0], dtype=mx.float32)
            state = state + delta * scale
            mx.eval(state)
            if s == "16":
                low = state[..., 2:]
            if s != "1":
                state = resize(state, sizes[ins // 2])
        return state, low

    def __call__(self, image1: mx.array, image2: mx.array, coarse: int, fine: int) -> tuple[mx.array, mx.array]:
        """`[B, 3, H1, W1]`, `[B, 3, H2, W2]` in 0..1 -> warp `[B, 2, H1, W1]` (pixels of image 2) and certainty."""
        b = image1.shape[0]

        def features(size: int, *, upsample: bool) -> dict[int, tuple[mx.array, mx.array]]:
            """Per-image VGG features (one image at a time: the stride-1 maps of a pair are the call's peak)."""
            x1, x2 = self._prep(image1, size), self._prep(image2, size)
            v1, v2 = self._vgg(x1), self._vgg(x2)
            feats = {k: (v1[k], v2[k]) for k in v1}
            if not upsample:
                both = self._dino(mx.concatenate([x1, x2]))
                feats[16] = (both[:b], both[b:])
            return feats

        size = coarse
        state, low = self._decode(features(coarse, upsample=False), b, size / TRAIN_RES, SCALES, None)
        if fine > 0:
            size = fine
            state, _ = self._decode(features(fine, upsample=True), b, size / TRAIN_RES, SCALES[1:], state)
        (h1, w1), (h2, w2) = image1.shape[-2:], image2.shape[-2:]
        low = resize(low, state.shape[1:3])
        flow, cert = state[..., :2], state[..., 2:]
        cert = mx.sigmoid(cert - 0.5 * low * (low < 0))
        cert = mx.where(mx.any(mx.abs(flow) > 1, axis=-1, keepdims=True), 0.0, cert)
        out = resize(mx.concatenate([mx.clip(flow, -1, 1), cert], axis=-1), (h1, w1))
        half = mx.array([w2 / 2, h2 / 2], dtype=mx.float32)
        warp = (out[..., :2] + 1) * half - 0.5
        return warp.transpose(0, 3, 1, 2), out[..., 2]


def _relu(x: mx.array) -> mx.array:
    return mx.maximum(x, 0)
