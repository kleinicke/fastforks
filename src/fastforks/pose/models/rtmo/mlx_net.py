"""RTMO's network on Apple MLX, written in `mlx.core` operations (`MlxRTMO(net, dtype, size)`).

Letterboxed images -> the head's per-cell outputs: the maths of `net.RTMO.forward` (the folded checkpoint), channels
last, from the layers of `fastforks.shared.cspnext.mlx_net` (SiLU in the run dtype, the SPP's max pools, the graph
translator's conv dispatch): the 6 x 6 stem, CSPDarknet, the hybrid encoder (one post-norm transformer layer on the
stride-32 map, the CSPRep top-down and bottom-up passes) and the head in the run dtype; the person logit's 1 x 1 conv
in float32 (as the exported network for MLX), the outputs float32. The DCC stays PyTorch (the kept people only).
Written out instead of replayed from an exported graph: the export and its translation were most of the first call.
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.cspnext import mlx_net as csp
from fastforks.shared.mlx_skeleton import class_name

from .params import (
    FFN,
    GAU_EXPAND,
    HEADS,
    HIDDEN,
    KPT_FEAT,
    LOGIT_CLAMP,
    NORM_EPS,
    SOFTMAX_EPS,
    STRIDES,
    TEMPERATURE,
)

if TYPE_CHECKING:
    from fastforks.shared.cspnext.mlx_net import Layer

__all__ = ["LAYOUT", "SOURCES", "MlxDCC", "MlxRTMO", "positions"]

LAYOUT = "rtmo-v1"  # the conversion cache's layout tag (bump with the arrays: the network, then the DCC's)
SOURCES = (Path(__file__), Path(__file__).with_name("net.py"), Path(csp.__file__))

GRAPH = "portable"  # the conv dispatch of `cspnext.mlx_net` (RTMO's port has no kernels mode)
LN_EPS = 1e-5  # fixed: `nn.LayerNorm` default (the encoder's norms)


def positions(h: int, w: int) -> np.ndarray:
    """`Neck.positions`: sine positions `[1, h * w, 256]` (float32): (cos, sin) of the row, then of the column."""
    n = HIDDEN // 4
    d = np.float32(TEMPERATURE) ** (np.arange(n, dtype=np.float32) / np.float32(n))
    ys, xs = (np.arange(k, dtype=np.float32)[:, None] / d for k in (h, w))
    ey = np.broadcast_to(np.concatenate([np.cos(ys), np.sin(ys)], -1)[:, None], (h, w, 2 * n))
    ex = np.broadcast_to(np.concatenate([np.cos(xs), np.sin(xs)], -1)[None], (h, w, 2 * n))
    return np.concatenate([ey, ex], -1).reshape(1, h * w, -1).astype(np.float32)


def _linear(layer: Any, d: mx.Dtype) -> Layer:
    w, b = csp.arr(layer.weight.t(), d), csp.arr(layer.bias, d)
    return lambda x: x @ w + b


def _encoder(enc: Any, d: mx.Dtype, pos: mx.array) -> Layer:
    """`Encoder` on tokens `[B, N, 256]`; `pos` `[1, N, 256]`."""
    c = HIDDEN
    wqk, bqk = csp.arr(enc.in_proj_weight[: 2 * c].t(), d), csp.arr(enc.in_proj_bias[: 2 * c], d)
    wv, bv = csp.arr(enc.in_proj_weight[2 * c :].t(), d), csp.arr(enc.in_proj_bias[2 * c :], d)
    out, fc1, fc2 = _linear(enc.out_proj, d), _linear(enc.fc1, d), _linear(enc.fc2, d)
    norms = [(csp.arr(n.weight, d), csp.arr(n.bias, d)) for n in (enc.norm1, enc.norm2)]
    assert enc.fc1.out_features == FFN  # noqa: S101 - the reference's width

    def heads(t: mx.array) -> mx.array:
        b, n, _ = t.shape
        return t.reshape(b, n, HEADS, c // HEADS).transpose(0, 2, 1, 3)

    def apply(x: mx.array) -> mx.array:
        b, n, _ = x.shape
        q, k = mx.split((x + pos) @ wqk + bqk, 2, axis=-1)
        v = x @ wv + bv
        y = mx.fast.scaled_dot_product_attention(heads(q), heads(k), heads(v), scale=(c // HEADS) ** -0.5)
        x = auto_layer_norm(x + out(y.transpose(0, 2, 1, 3).reshape(b, n, c)), *norms[0], LN_EPS)
        h = fc1(x)
        h = h * (1 + mx.erf(h * 2**-0.5)) / 2  # exact GELU (`F.gelu`)
        return auto_layer_norm(x + fc2(h), *norms[1], LN_EPS)

    return apply


def _rep(layer: Any, d: mx.Dtype) -> Layer:
    """`CSPRep`: conv3(reps(conv1(x)) + conv2(x))."""
    conv1, conv2 = csp.conv_act(layer.conv1, d, GRAPH), csp.conv_act(layer.conv2, d, GRAPH)
    reps = csp.chain(*(csp.conv_act(m, d, GRAPH) for m in layer.bottlenecks))
    conv3 = csp.conv_act(layer.conv3, d, GRAPH) if layer.conv3 is not None else None

    def apply(x: mx.array) -> mx.array:
        y = reps(conv1(x)) + conv2(x)
        return y if conv3 is None else conv3(y)

    return apply


def _stage(stage: Any, d: mx.Dtype) -> Layer:
    """The stride-2 conv, the SPP (last stage), the `CSPLayer`."""
    build = {"CSPLayer": csp.csp_layer, "SPP": csp.spp}
    return csp.chain(*(build.get(class_name(m), csp.conv_act)(m, d, GRAPH) for m in list(stage)))


class MlxRTMO:
    """Letterboxed NHWC images in 0..255 (float32) -> float32 per-cell outputs (`net.Head.forward`).

    Class logits `[B, N]`, boxes `[B, N, 4]`, visibility logits `[B, N, K]`, pose vectors `[B, N, C]`; the cells row
    by row, stride 16 first.
    """

    def __init__(self, net: Any, dtype: str, size: int) -> None:
        """The MLX layers of `net` (an `RTMO` from the folded checkpoint) in `dtype` for `size x size` inputs."""
        d = mx.float16 if dtype == "float16" else mx.float32
        bb, neck, head = net.backbone, net.neck, net.head
        stem = csp.conv_act(bb.stem, d, GRAPH)
        stages = [_stage(getattr(bb, f"stage{i}"), d) for i in range(1, 5)]
        proj = [csp.conv(m, d, GRAPH) for m in neck.input_proj]
        side = size // STRIDES[-1]
        encoder = _encoder(neck.encoder, d, mx.array(positions(side, side)).astype(d))
        lateral = [csp.conv_act(m, d, GRAPH) for m in neck.lateral_convs]
        fpn = [_rep(m, d) for m in neck.fpn_blocks]
        down = [csp.conv_act(m, d, GRAPH) for m in neck.downsample_convs]
        pan = [_rep(m, d) for m in neck.pan_blocks]
        projector = [csp.conv(m, d, GRAPH) for m in neck.projector]
        levels = [
            (
                csp.chain(*(csp.conv_act(m, d, GRAPH) for m in head.conv_cls[i])),
                csp.arr(head.out_cls[i].weight[:, :, 0, 0].t(), mx.float32),  # the person logit in float32
                csp.arr(head.out_cls[i].bias, mx.float32),
                csp.chain(*(csp.conv_act(m, d, GRAPH) for m in head.conv_pose[i])),
                [csp.conv(m, d, GRAPH) for m in (head.out_bbox[i], head.out_kpt_vis[i], head.out_pose[i])],
            )
            for i in range(len(STRIDES))
        ]

        def top5(c4: mx.array) -> tuple[mx.array, mx.array]:
            p5 = proj[2](stages[3](c4))
            b, h, w, c = p5.shape
            return proj[1](c4), lateral[0](encoder(p5.reshape(b, h * w, c)).reshape(b, h, w, c))

        def head_level(f: mx.array, level: tuple[Any, ...]) -> list[mx.array]:
            cls_tower, wc, bc, pose_tower, preds = level
            cls, reg = mx.split(f, 2, axis=-1)
            pose = pose_tower(reg)
            maps = [cls_tower(cls).astype(mx.float32) @ wc + bc, *(p(pose) for p in preds)]
            return [m.reshape(m.shape[0], -1, m.shape[-1]).astype(mx.float32) for m in maps]

        # each stage, neck block and head level its own compiled step (`csp.stepped`: bounded transients)
        first = csp.stepped(lambda x: stages[1](stages[0](stem(x.astype(d)))))
        s4, t5 = csp.stepped(stages[2]), csp.stepped(top5)
        t4 = csp.stepped(lambda p4, t5: lateral[1](fpn[0](mx.concatenate((csp.up2(t5), p4), axis=-1))))
        t3 = csp.stepped(lambda x, t4: fpn[1](mx.concatenate((csp.up2(t4), proj[0](x)), axis=-1)))
        b4 = csp.stepped(lambda t3, t4: pan[0](mx.concatenate((down[0](t3), t4), axis=-1)))
        b5 = csp.stepped(lambda o4, t5: pan[1](mx.concatenate((down[1](o4), t5), axis=-1)))
        heads = [csp.stepped(lambda o, i=i: head_level(projector[i](o), levels[i])) for i in range(len(levels))]

        def forward(x: mx.array) -> tuple[mx.array, ...]:
            x = first(x)
            c4 = s4(x)
            p4, f5 = t5(c4)
            f4 = t4(p4, f5)
            f3 = t3(x, f4)
            o4 = b4(f3, f4)
            o5 = b5(o4, f5)
            outs = [h(o) for h, o in zip(heads, (o4, o5), strict=True)]
            cls, box, vis, vec = (mx.concatenate(o, axis=1) for o in zip(*outs, strict=True))
            return cls[..., 0], box, vis, vec

        self.forward = forward

    def __call__(self, x: mx.array) -> tuple[mx.array, ...]:
        """The head's per-cell outputs of letterboxed images `[B, S, S, 3]` in 0..255."""
        return csp.steps(self.forward, x)


class MlxDCC:
    """`net.DCC` in float32: pose vectors of the kept people -> keypoints (network input pixels)."""

    def __init__(self, dcc: Any) -> None:
        """The arrays of `dcc` (a `net.DCC` or its skeleton)."""
        f = mx.float32
        lin = lambda m: (csp.arr(m.weight.t(), f), None if m.bias is None else csp.arr(m.bias, f))  # noqa: E731
        self.pose_w, self.pose_b = lin(dcc.pose_to_kpts)
        self.g = csp.arr(dcc.g, f)
        self.uv = lin(dcc.uv)[0]
        self.gamma, self.beta = csp.arr(dcc.gamma, f), csp.arr(dcc.beta, f)
        self.o = lin(dcc.o)[0]
        self.res_scale, self.pos_enc = csp.arr(dcc.res_scale, f), csp.arr(dcc.pos_enc, f)
        self.fc = [lin(m) for m in (dcc.x_fc, dcc.y_fc)]
        self.bins = [csp.arr(b, f) for b in (dcc.x_bins, dcc.y_bins)]
        self.dim_t = csp.arr(dcc.dim_t, f)
        self.keypoints = int(self.pos_enc.shape[0])

    def features(self, vec: mx.array) -> mx.array:
        """Keypoint features `[P, K, 128]` (the gated attention unit over the keypoints)."""
        x = (vec @ self.pose_w + self.pose_b).reshape(vec.shape[0], self.keypoints, KPT_FEAT)
        norm = mx.maximum(mx.sqrt((x * x).sum(-1, keepdims=True)) * KPT_FEAT**-0.5, NORM_EPS)
        y = x / norm * self.g
        t = y @ self.uv
        u, v, base = mx.split(t * mx.sigmoid(t), [GAU_EXPAND, 2 * GAU_EXPAND], axis=-1)
        q = base * self.gamma[0] + self.beta[0] + self.pos_enc
        k = base * self.gamma[1] + self.beta[1] + self.pos_enc
        kernel = mx.square(mx.maximum(q @ k.transpose(0, 2, 1) / KPT_FEAT**0.5, 0))
        return x * self.res_scale + (u * (kernel @ v)) @ self.o

    def _axis(self, feats: mx.array, axis: int, centre: mx.array, scale: mx.array, offset: mx.array) -> mx.array:
        """Expected coordinate `[P, K]` over the person's bins; `centre`, `scale`, `offset` are `[P, 1]`."""
        bins = self.bins[axis][None] * scale + centre  # [P, n]
        f = (bins - offset)[..., None] / self.dim_t
        w, b = self.fc[axis]
        enc = mx.concatenate([mx.cos(f), mx.sin(f)], -1) @ w + b  # [P, n, 128]
        logits = mx.clip(feats @ enc.transpose(0, 2, 1), -LOGIT_CLAMP, LOGIT_CLAMP)
        prob = mx.exp(logits - logits.max(-1, keepdims=True))
        prob = prob / (prob.sum(-1, keepdims=True) + SOFTMAX_EPS)
        return (prob * bins[:, None]).sum(-1)

    def __call__(self, vec: mx.array, centre: mx.array, scale: mx.array, grid: mx.array) -> mx.array:
        """Keypoints `[P, K, 2]` of pose vectors `[P, C]`, box centres, padded box sizes and grid cells `[P, 2]`."""
        feats = self.features(vec)
        x = self._axis(feats, 0, centre[:, :1], scale[:, :1], grid[:, :1])
        y = self._axis(feats, 1, centre[:, 1:], scale[:, 1:], grid[:, 1:])
        return mx.stack([x, y], -1)
