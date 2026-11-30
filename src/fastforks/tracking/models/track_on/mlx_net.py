"""Track-On2 / Track-On-R in MLX operations, channels last, no exported graph.

The online tracker of `net/track_on.py`: a ViT-Adapter (spatial-prior CNN, deformable injectors / extractors) around the
frozen DINOv3 ViT-S+/16 encodes each frame into four feature levels (1/4 .. 1/32, 256 channels, plus a learned position
embedding) and the fused FPN map; every frame then decodes the active queries against the frame (three rounds of
feature, query and memory attention, a correlation re-ranking of the 16 best peaks with deformable attention, and the
deformable offset head).

The queries are tracked online as upstream's loop: sorted by start frame, a 20 x 20 support grid on frame 0, each query
started from the fused-feature sample at its position, the last `memory` frames' outputs as its memory. The memory slots
are sliced to the oldest query's age (rounded up to 8 slots; a slot older than a query's start is masked exactly as in
upstream, so the sliced attention is the full one), and the last memory layer only computes the query's own slot. The
residual streams, norms, correlation and coordinates are float32 whatever the run dtype; the GEMMs, convolutions and the
deformable sampling run in the run dtype, as upstream's float16 autocast. The frames of a chunk are encoded together;
every frame's step is queued with `mx.async_eval` so the host builds the next one while the GPU runs this one.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import attention, mx
from fastforks.kernels.graph_mlx import ops
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_vit

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import torch

LAYOUT = "track_on-v1"
SOURCES = (Path(__file__),)

D = 256  # the decoder width
HEADS, DH = 4, 64  # the decoder's heads
TOPK = 16  # re-ranking candidates
LAYERS = 3  # decoder / re-ranking / prediction-head layers
STRIDE = 4  # feature stride of the finest level
POINTS = 4  # deformable attention points per head and level
C = 384  # the ViT-S+ width
VIT_HEADS = 6
PATCH = 16
REGISTERS = 4
ADAPTER_HEADS = 6
ADAPTER_EPS = 1e-6
VIT_EPS = 1e-5
INTERACTIONS = ((0, 2), (3, 5), (6, 8), (9, 11))  # ViT blocks of each adapter interaction
EXTRACTORS = 2  # extra extractors of the last interaction
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FRAME_CHUNK = 4  # frames encoded together
SLOT_BUCKET = 8  # memory slots are sliced to a multiple of this
UNUSED = ("mask_token", "dinov3.norm.", "certainty_layer", "score_layer", "unc_layer", "num_batches_tracked")


def fp32(k: str) -> bool:
    """Arrays kept float32: tokens, norm parameters, gammas, the correlation mix, the time table."""
    return (
        k.startswith(("tok.", "corr.", "temb")) or k.endswith(".gamma") or any(s in k for s in (".ln", ".gn", ".norm"))
    )


# --------------------------------------------------------------------------- conversion

V = "backbone.vit_encoder."
BN_EPS = 1e-5


def _taps(n_in: int, n_out: int) -> np.ndarray:
    """Dense `[n_out, n_in]` bilinear taps (`align_corners=False`, no antialias, as torch's `interpolate`)."""
    src = np.maximum((np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5, 0.0)
    i0 = np.minimum(src.astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w1 = src - i0
    m = np.zeros((n_out, n_in), np.float64)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), 1 - w1)
    np.add.at(m, (rows, i1), w1)
    return m


class _Converter:
    """The checkpoint's tensors in float64 numpy, each read once; `put` stores float32 arrays."""

    def __init__(self, state: Mapping[str, torch.Tensor]) -> None:
        self.state = state
        self.used: set[str] = set()
        self.out: dict[str, mx.array] = {}

    def take(self, k: str) -> np.ndarray:
        self.used.add(k)
        return self.state[k].double().numpy()

    def put(self, k: str, a: np.ndarray) -> None:
        self.out[k] = mx.array(np.ascontiguousarray(a, dtype=np.float32))

    def linear(self, name: str, src: str, *, scale: np.ndarray | float = 1.0) -> None:
        """A Linear `[out, in]` as `[in, out]` (+ the bias); `scale` multiplies the outputs."""
        self.put(f"{name}.w", self.take(f"{src}.weight").T * scale)
        self.put(f"{name}.b", self.take(f"{src}.bias") * scale)

    def norm(self, name: str, src: str) -> None:
        self.put(f"{name}.g", self.take(f"{src}.weight"))
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def bn_scale(self, src: str) -> tuple[np.ndarray, np.ndarray]:
        """The eval BatchNorm `src` as `x * scale + shift`."""
        scale = self.take(f"{src}.weight") / np.sqrt(self.take(f"{src}.running_var") + BN_EPS)
        return scale, self.take(f"{src}.bias") - self.take(f"{src}.running_mean") * scale

    def conv_bn(self, name: str, src: str, bn: str) -> None:
        """A bias-free convolution `[O, I, kh, kw]` and the BatchNorm after it, folded: OHWI + bias."""
        scale, shift = self.bn_scale(bn)
        self.put(f"{name}.w", (self.take(f"{src}.weight") * scale[:, None, None, None]).transpose(0, 2, 3, 1))
        self.put(f"{name}.b", shift)

    def conv(self, name: str, src: str) -> None:
        """A convolution `[O, I, kh, kw]` as OHWI + the bias."""
        self.put(f"{name}.w", self.take(f"{src}.weight").transpose(0, 2, 3, 1))
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def conv1(self, name: str, src: str) -> None:
        """A 1 x 1 convolution as a `[in, out]` matrix + the bias."""
        self.put(f"{name}.w", self.take(f"{src}.weight")[:, :, 0, 0].T)
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def msda(self, name: str, src: str, *, scale: np.ndarray | float = 1.0) -> None:
        """A deformable attention's projections: offsets and weights in one GEMM, value, output (times `scale`)."""
        off, wt = f"{src}.sampling_offsets", f"{src}.attention_weights"
        self.put(f"{name}.ow.w", np.concatenate([self.take(f"{off}.weight").T, self.take(f"{wt}.weight").T], 1))
        self.put(f"{name}.ow.b", np.concatenate([self.take(f"{off}.bias"), self.take(f"{wt}.bias")]))
        self.linear(f"{name}.vp", f"{src}.value_proj")
        self.linear(f"{name}.op", f"{src}.output_proj", scale=scale)

    def mha_block(self, name: str, src: str, *, parts: tuple[str, ...]) -> None:
        """`MHA_Block`: the in-projection as the asked parts (`q`, `k`, `v`, and the packed `kv`, `qk`, `qkv`)."""
        w, b = self.take(f"{src}.mha.in_proj_weight"), self.take(f"{src}.mha.in_proj_bias")
        for part in parts:
            idx = [("qkv".index(c)) for c in part]
            self.put(f"{name}.{part}.w", np.concatenate([w[i * D : (i + 1) * D] for i in idx]).T)
            self.put(f"{name}.{part}.b", np.concatenate([b[i * D : (i + 1) * D] for i in idx]))
        self.linear(f"{name}.o", f"{src}.mha.out_proj")
        self.mlp(name, src)

    def mlp(self, name: str, src: str) -> None:
        self.linear(f"{name}.up", f"{src}.linear1")
        self.linear(f"{name}.dn", f"{src}.linear2")
        self.norm(f"{name}.ln1", f"{src}.norm1")
        self.norm(f"{name}.ln2", f"{src}.norm2")

    def dms_block(self, name: str, src: str) -> None:
        self.msda(name, f"{src}.mha")
        self.mlp(name, src)

    def vit(self) -> None:
        d = f"{V}dinov3."
        e = f"{d}embeddings."
        self.put("patch.w", self.take(f"{e}patch_embeddings.weight").transpose(2, 3, 1, 0).reshape(-1, C))
        self.put("patch.b", self.take(f"{e}patch_embeddings.bias"))
        self.put("tok.cls", self.take(f"{e}cls_token").reshape(C))
        self.put("tok.reg", self.take(f"{e}register_tokens").reshape(REGISTERS, C))
        for i in range(12):
            s, b = f"{d}layer.{i}.", f"blocks.{i}."
            for n in ("norm1", "norm2"):
                self.put(f"{b}{n}.weight", self.take(f"{s}{n}.weight"))
                self.put(f"{b}{n}.bias", self.take(f"{s}{n}.bias"))
            a = f"{s}attention."
            self.put(
                f"{b}qkv.weight",
                np.concatenate([self.take(f"{a}{n}_proj.weight").T for n in ("q", "k", "v")], 1),
            )
            self.put(
                f"{b}qkv.bias",
                np.concatenate([self.take(f"{a}q_proj.bias"), np.zeros(C), self.take(f"{a}v_proj.bias")]),
            )
            ls1, ls2 = self.take(f"{s}layer_scale1.lambda1"), self.take(f"{s}layer_scale2.lambda1")
            self.put(f"{b}proj.weight", self.take(f"{a}o_proj.weight").T * ls1)
            self.put(f"{b}proj.bias", self.take(f"{a}o_proj.bias") * ls1)
            m = f"{s}mlp."
            self.put(
                f"{b}w12.weight",
                np.concatenate([self.take(f"{m}gate_proj.weight").T, self.take(f"{m}up_proj.weight").T], 1),
            )
            self.put(f"{b}w12.bias", np.concatenate([self.take(f"{m}gate_proj.bias"), self.take(f"{m}up_proj.bias")]))
            self.put(f"{b}w3.weight", self.take(f"{m}down_proj.weight").T * ls2)
            self.put(f"{b}w3.bias", self.take(f"{m}down_proj.bias") * ls2)

    def spm(self) -> None:
        s = f"{V}spm."
        pairs = (("s0", "stem.0", "stem.1"), ("s1", "stem.3", "stem.4"), ("s2", "stem.6", "stem.7"))
        pairs += tuple((f"c{i}", f"conv{i}.0", f"conv{i}.1") for i in (2, 3, 4))
        for name, conv, bn in pairs:
            self.conv_bn(f"spm.{name}", f"{s}{conv}", f"{s}{bn}")
        level = self.take(f"{V}level_embed")
        for i in range(1, 5):
            self.conv1(f"spm.fc{i}", f"{s}fc{i}")
            if i > 1:  # the level embedding is added to the c2 .. c4 tokens
                self.out[f"spm.fc{i}.b"] = self.out[f"spm.fc{i}.b"] + mx.array(level[i - 2].astype(np.float32))

    def adapter(self) -> None:
        for k in range(len(INTERACTIONS)):
            s = f"{V}interactions.{k}."
            self.norm(f"i{k}.inj.ln_q", f"{s}injector.query_norm")
            self.norm(f"i{k}.inj.ln_f", f"{s}injector.feat_norm")
            gamma = self.take(f"{s}injector.gamma")
            self.msda(f"i{k}.inj", f"{s}injector.attn", scale=gamma)  # gamma folded into the output projection
            self.put(f"i{k}.inj.gamma", gamma)
            extractors = [(f"i{k}.ex", f"{s}extractor")]
            if k == len(INTERACTIONS) - 1:
                extractors += [(f"i{k}.ex{j + 1}", f"{s}extra_extractors.{j}") for j in range(EXTRACTORS)]
            for name, src in extractors:
                self.norm(f"{name}.ln_q", f"{src}.query_norm")
                self.norm(f"{name}.ln_f", f"{src}.feat_norm")
                self.msda(name, f"{src}.attn")
                self.norm(f"{name}.ln_ffn", f"{src}.ffn_norm")
                self.linear(f"{name}.fc1", f"{src}.ffn.fc1")
                self.linear(f"{name}.fc2", f"{src}.ffn.fc2")
                self.put(f"{name}.dw.w", self.take(f"{src}.ffn.dwconv.dwconv.weight")[:, 0].transpose(1, 2, 0))
                self.put(f"{name}.dw.b", self.take(f"{src}.ffn.dwconv.dwconv.bias"))
        # the transposed convolution as one GEMM `[C, 4 C]` (taps `(a, c, out)`), and the four maps' BatchNorms folded
        # into their projections (the position embedding is added after them)
        up = self.take(f"{V}up.weight")
        self.put("up.w", up.transpose(0, 2, 3, 1).reshape(C, -1))
        self.put("up.b", np.tile(self.take(f"{V}up.bias"), 4))
        pos = self.take("backbone.pos_embedding")[0].transpose(1, 2, 0)  # [H/4, W/4, D]
        for i in range(4):
            scale, shift = self.bn_scale(f"{V}norm{i + 1}")
            w = self.take(f"backbone.projections.{i}.0.weight").T  # [C, D]
            b = self.take(f"backbone.projections.{i}.0.bias")
            self.put(f"proj{i}.w", w * scale[:, None])
            self.put(f"proj{i}.b", shift @ w + b)
            h, wd = pos.shape[0] >> i, pos.shape[1] >> i
            level = np.einsum("ph,hwd,qw->pqd", _taps(pos.shape[0], h), pos, _taps(pos.shape[1], wd)) if i else pos
            self.put(f"pos{i}", level.reshape(-1, D))

    def fpn(self) -> None:
        for name, src in (("l32", "lateral32"), ("l16", "lateral16"), ("l8", "lateral8")):
            self.conv1(f"fpn.{name}", f"fpn.{src}.0")
            self.norm(f"fpn.{name}.gn", f"fpn.{src}.1")
        self.conv("fpn.o0", "fpn.output.0")
        self.norm("fpn.o.gn", "fpn.output.1")
        self.conv("fpn.o3", "fpn.output.3")

    def decoder(self) -> None:
        for i in range(LAYERS):
            self.mha_block(f"fa{i}", f"feature_attention.{i}", parts=("q", "kv"))
            self.mha_block(f"qa{i}", f"query_attention.{i}", parts=("qkv",))
            self.mha_block(f"ma{i}", f"memory_attention.{i}", parts=("q", "k", "qk", "v"))
            self.dms_block(f"rr.d{i}", f"reranking_head.local_decoder.{i}")
            self.dms_block(f"ph.d{i}", f"prediction_head.offset_transformer.{i}")
        rh = "reranking_head."
        self.mha_block("rr.fus", f"{rh}fusion", parts=("q", "kv"))
        for name, src in (
            ("rr.fl", "fusion_layer"),
            ("rr.fp", "final_projection_layer"),
        ):  # `[cat(a, b)] W` as two GEMMs
            w = self.take(f"{rh}{src}.weight").T
            self.put(f"{name}.w1", w[:D])
            self.put(f"{name}.w2", w[D:])
            self.put(f"{name}.b", self.take(f"{rh}{src}.bias"))
        ph = "prediction_head."
        self.norm("ph.off.ln", f"{ph}offset_layer.0")
        self.linear("ph.off", f"{ph}offset_layer.1")
        self.linear("ph.v0", f"{ph}vis_layer.0")
        self.linear("ph.v2", f"{ph}vis_layer.2")
        self.linear("p1", "projection1")
        self.linear("p2", "projection2")
        self.put("corr.w", self.take("ms_corr_proj.weight").reshape(4))
        self.put("corr.b", self.take("ms_corr_proj.bias").reshape(1))
        self.put("temb", self.take("t_embedding")[0])


def prepare(state: Mapping[str, torch.Tensor]) -> dict[str, mx.array]:
    """The checkpoint (torch tensors, upstream's names, the raw time table) -> float32 arrays.

    OHWI convolutions, `[in, out]` linears, BatchNorms folded, fused GEMMs.
    """
    c = _Converter(state)
    c.vit()
    c.spm()
    c.adapter()
    c.fpn()
    c.decoder()
    left = {k for k in state if not any(u in k for u in UNUSED)} - c.used
    if left:
        msg = f"track_on: checkpoint tensors not converted: {sorted(left)[:5]}"
        raise ValueError(msg)
    return c.out


# --------------------------------------------------------------------------- operations


@mx.compile
def _normalise(x: mx.array, mean: mx.array, std: mx.array) -> mx.array:
    return (x - mean) / std


@mx.compile
def _bias_relu(y: mx.array, b: mx.array) -> mx.array:
    return mx.maximum(y + b, 0)


@mx.compile
def _maxpool(x: mx.array) -> mx.array:
    """`nn.MaxPool2d(3, 2, 1)` of a non-negative NHWC map (zero padding is neutral)."""
    _, h, w, _ = x.shape
    xp = mx.pad(x, [(0, 0), (1, 1), (1, 1), (0, 0)])
    out = None
    for i in range(3):
        for j in range(3):
            t = xp[:, i : i + h : 2, j : j + w : 2]
            out = t if out is None else mx.maximum(out, t)
    return out


def _conv(x: mx.array, w: mx.array, stride: int = 1, padding: int = 1) -> mx.array:
    return mx.conv2d(x, w, stride=stride, padding=padding)


@mx.compile
def _gn(x: mx.array, g: mx.array, b: mx.array, skip: mx.array, *, relu: bool = True) -> mx.array:
    """`nn.GroupNorm(32, C)` (eps 1e-5) of an NHWC map in float32, a ReLU, then `+ skip`."""
    n, h, w, c = x.shape
    y = x.astype(mx.float32).reshape(n, h * w, 32, c // 32)
    mean = mx.mean(y, axis=(1, 3), keepdims=True)
    var = mx.mean(mx.square(y - mean), axis=(1, 3), keepdims=True)
    y = ((y - mean) * mx.rsqrt(var + 1e-5)).reshape(n, h, w, c) * g + b
    return (mx.maximum(y, 0) if relu else y) + skip


@mx.compile
def _unit(x: mx.array) -> mx.array:
    """`F.normalize(x, dim=-1)` in float32."""
    return x / mx.maximum(mx.sqrt(mx.sum(mx.square(x), axis=-1, keepdims=True)), 1e-12)


def _up2(x: mx.array) -> mx.array:
    """Nearest-neighbour doubling of an NHWC map."""
    return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)


@functools.cache
def _msda_prep(heads: int, levels: int, points: int) -> Callable[..., tuple[mx.array, mx.array]]:
    """The sampling locations `ref + offsets / (W, H)` and the softmaxed weights of a deformable attention (float32)."""
    n_off = heads * levels * points * 2

    @mx.compile
    def prep(q: mx.array, w: mx.array, b: mx.array, ref: mx.array, norm: mx.array) -> tuple[mx.array, mx.array]:
        ow = mx.addmm(b, q.astype(w.dtype), w)
        bs, nq = ow.shape[:2]
        off = ow[..., :n_off].astype(mx.float32).reshape(bs, nq, heads, levels, points, 2)
        wt = ow[..., n_off:].astype(mx.float32).reshape(bs, nq, heads, levels * points)
        return ref + off / norm, mx.softmax(wt, axis=-1).reshape(bs, nq, heads, levels, points)

    return prep


@mx.compile
def _post_norm(x: mx.array, y: mx.array, g: mx.array, b: mx.array, dup: mx.array) -> mx.array:
    """`LayerNorm(x * dup + y)` in float32 (`dup` 1 or 2: the deformable blocks add the query twice)."""
    return auto_layer_norm(x * dup + y.astype(mx.float32), g, b, 1e-5)


@mx.compile
def _block_tail(  # noqa: PLR0913, PLR0917 - the block's weights
    x: mx.array,
    o: mx.array,
    wo: mx.array,
    bo: mx.array,
    g1: mx.array,
    b1: mx.array,
    wu: mx.array,
    bu: mx.array,
    wd: mx.array,
    bd: mx.array,
    g2: mx.array,
    b2: mx.array,
    dup: mx.array,
) -> mx.array:
    """The post-norm block after the attention / deformable sampling `o`: projection, residual, norm, ReLU MLP."""
    dt = wo.dtype
    h = auto_layer_norm(x * dup + mx.addmm(bo, o.astype(dt), wo).astype(mx.float32), g1, b1, 1e-5)
    f = mx.addmm(bd, mx.maximum(mx.addmm(bu, h.astype(dt), wu), 0), wd)
    return auto_layer_norm(h + f.astype(mx.float32), g2, b2, 1e-5)


@mx.compile
def _split_heads(x: mx.array) -> mx.array:
    b, n, _ = x.shape
    return x.reshape(b, n, HEADS, DH).transpose(0, 2, 1, 3)


def _merge_heads(o: mx.array) -> mx.array:
    b, _, n, _ = o.shape
    return o.transpose(0, 2, 1, 3).reshape(b, n, D)


def _rope(gh: int, gw: int) -> tuple[mx.array, mx.array]:
    """DINOv3's `(cos, sin)` `[gh * gw, 64]` of a patch grid (theta 100, centres in [-1, 1]), float32."""
    ch, cw = ((np.arange(n, dtype=np.float32) + 0.5) / n for n in (gh, gw))
    coords = 2.0 * np.stack(np.meshgrid(ch, cw, indexing="ij"), -1).reshape(-1, 2) - 1.0
    inv = 1 / np.float32(100.0) ** np.arange(0, 1, 4 / DH, dtype=np.float32)
    ang = np.tile((np.float32(2 * math.pi) * coords[:, :, None] * inv[None, None, :]).reshape(len(coords), -1), 2)
    return mx.array(np.cos(ang).astype(np.float32)), mx.array(np.sin(ang).astype(np.float32))


def _reference(shapes: list[tuple[int, int]]) -> mx.array:
    """Cell centres `[1, sum(h w), 1, 1, 1, 2]` `(x, y)` in `[0, 1]` of the levels."""
    refs = []
    for h, w in shapes:
        ys, xs = np.meshgrid(
            (np.arange(h, dtype=np.float32) + 0.5) / h, (np.arange(w, dtype=np.float32) + 0.5) / w, indexing="ij"
        )
        refs.append(np.stack([xs.reshape(-1), ys.reshape(-1)], -1))
    return mx.array(np.concatenate(refs)[None, :, None, None, None])


def _norm_of(shapes: list[tuple[int, int]]) -> mx.array:
    """`[L, 1, 2]` `(W, H)` of the levels (the offsets' normalisation)."""
    return mx.array(np.array([(w, h) for h, w in shapes], np.float32)[:, None])


class _Frame:
    """One frame's features: tokens of the 4 levels, the fused map, the L2-normalised levels."""

    def __init__(self, value: mx.array, fused: mx.array, units: list[mx.array]) -> None:
        self.value, self.fused, self.units = value, fused, units


# --------------------------------------------------------------------------- the network


class MlxTrackOn:
    """Track-On2 / Track-On-R from the converted arrays (`prepare`) in the run dtype `dtype`."""

    def __init__(  # noqa: PLR0913 - the card's parameters
        self,
        arrays: Mapping[str, mx.array],
        dtype: str,
        *,
        size: tuple[int, int],
        vit_scale: float,
        memory: int,
        support_grid: int,
    ) -> None:
        """Wrap the converted `arrays` (run dtype `dtype`); `size`: the network's frame size, `memory`: slots."""
        self.a = dict(arrays)
        self.dt = getattr(mx, dtype)
        self.size = size
        self.memory = memory
        self.support_grid = support_grid
        h, w = size
        self.hf, self.wf = h // STRIDE, w // STRIDE
        self.shapes = [(self.hf >> i, self.wf >> i) for i in range(4)]
        self.hv, self.wv = int(h * vit_scale) // PATCH * PATCH, int(w * vit_scale) // PATCH * PATCH
        self.gh, self.gw = self.hv // PATCH, self.wv // PATCH
        self.ha, self.wa = h // 16, w // 16
        self.adapter = [(h // 8, w // 8), (self.ha, self.wa), (h // 32, w // 32)]
        self.ffn_levels = [(2 * self.ha, 2 * self.wa), (self.ha, self.wa), (self.ha // 2, self.wa // 2)]
        cos, sin = _rope(self.gh, self.gw)
        self.rope = mlx_vit.rope_tables(cos, sin, 1 + REGISTERS)
        self.ref_vit, self.ref_adapter = _reference([(self.gh, self.gw)]), _reference(self.adapter)
        self.norm_vit, self.norm_adapter = _norm_of([(self.gh, self.gw)]), _norm_of(self.adapter)
        self.norm_main = _norm_of(self.shapes)
        self.mean = mx.array(MEAN, mx.float32)
        self.std = mx.array(STD, mx.float32)
        self.temb = self._extend(self.a["temb"], memory)
        self.taps = [
            (mx.array(_taps(s[0], self.hf).astype(np.float32)), mx.array(_taps(s[1], self.wf).T.astype(np.float32)))
            for s in self.shapes[1:]
        ]
        self.corr = mx.compile(self._correlate)
        self.limit = mx.array([[w, h]], mx.float32)
        self.vit_ratio = (h / self.hv, w / self.wv)

    @staticmethod
    def _extend(temb: mx.array, memory: int) -> mx.array:
        """Upstream `memory_extension`: the past slots interpolated linearly (align_corners) to `memory`."""
        t = np.array(temb, dtype=np.float32)
        past, last = t[:-1], t[-1:]
        if len(past) == memory:
            return mx.array(t)
        if memory == 1:
            return mx.array(np.concatenate([past[:1], last]))
        src = np.arange(memory) * ((len(past) - 1) / (memory - 1))
        i0 = np.minimum(src.astype(np.int64), len(past) - 1)
        i1 = np.minimum(i0 + 1, len(past) - 1)
        f = (src - i0)[:, None].astype(np.float32)
        return mx.array(np.concatenate([past[i0] * (1 - f) + past[i1] * f, last]).astype(np.float32))

    # ---- the backbone

    def _msda(  # noqa: PLR0913, PLR0917 - the call's pieces
        self,
        name: str,
        q: mx.array,
        value: mx.array,
        ref: mx.array,
        norm: mx.array,
        shapes: list[tuple[int, int]],
        heads: int,
    ) -> mx.array:
        """The deformable attention's sampled values `[B, Q, C]` (before the output projection)."""
        a = self.a
        b, s, c = value.shape
        v = mx.addmm(a[f"{name}.vp.b"], value.astype(self.dt), a[f"{name}.vp.w"]).reshape(b, s, heads, c // heads)
        loc, w = _msda_prep(heads, len(shapes), POINTS)(q, a[f"{name}.ow.w"], a[f"{name}.ow.b"], ref, norm)
        return ops.msda(v, loc, w, shapes)

    def _ln(self, x: mx.array, name: str, eps: float) -> mx.array:
        return auto_layer_norm(x, self.a[f"{name}.g"], self.a[f"{name}.b"], eps)

    def _inject(self, k: int, xp: mx.array, c: mx.array) -> mx.array:
        a, p = self.a, f"i{k}.inj"
        qn = self._ln(xp, f"{p}.ln_q", ADAPTER_EPS)
        o = self._msda(
            p, qn, self._ln(c, f"{p}.ln_f", ADAPTER_EPS), self.ref_vit, self.norm_adapter, self.adapter, ADAPTER_HEADS
        )
        return _inject_out(xp, mx.addmm(a[f"{p}.op.b"], o.astype(self.dt), a[f"{p}.op.w"]), a[f"{p}.gamma"], qn)

    def _extract(self, name: str, c: mx.array, xp: mx.array) -> mx.array:
        a = self.a
        qn = self._ln(c, f"{name}.ln_q", ADAPTER_EPS)
        feat = self._ln(xp, f"{name}.ln_f", ADAPTER_EPS)
        o = self._msda(name, qn, feat, self.ref_adapter, self.norm_vit, [(self.gh, self.gw)], ADAPTER_HEADS)
        c = _extract_out(c, o, a[f"{name}.op.w"], a[f"{name}.op.b"], qn)
        # ConvFFN: fc1, the 3 x 3 depthwise convolution on each of the three levels, GELU, fc2
        h = mx.addmm(a[f"{name}.fc1.b"], self._ln(c, f"{name}.ln_ffn", ADAPTER_EPS).astype(self.dt), a[f"{name}.fc1.w"])
        bs, outs, start = h.shape[0], [], 0
        for lh, lw in self.ffn_levels:
            m = h[:, start : start + lh * lw].reshape(bs, lh, lw, -1)
            start += lh * lw
            y = ops.depthwise(m, a[f"{name}.dw.w"], a[f"{name}.dw.b"], (1, 1), (1, 1), (1, 1))
            outs.append(y.reshape(bs, lh * lw, -1))
        f = mx.addmm(a[f"{name}.fc2.b"], mlx_vit.gelu(mx.concatenate(outs, 1)), a[f"{name}.fc2.w"])
        return c + f.astype(mx.float32)

    def _adapter(self, x: mx.array, x_vit: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """The ViT-Adapter on the normalised frames `x` `[B, H, W, 3]` (and the ViT's resized copy): 4 maps in `dt`.

        The maps are before the BatchNorms, which are folded into the projections.
        """
        a, dt = self.a, self.dt
        bs = x.shape[0]
        # the spatial-prior CNN
        y = x.astype(dt)
        for n, stride in (("s0", 2), ("s1", 1), ("s2", 1)):
            y = _bias_relu(_conv(y, a[f"spm.{n}.w"], stride), a[f"spm.{n}.b"])
        c1 = _maxpool(y)
        c2 = _bias_relu(_conv(c1, a["spm.c2.w"], 2), a["spm.c2.b"])
        c3 = _bias_relu(_conv(c2, a["spm.c3.w"], 2), a["spm.c3.b"])
        c4 = _bias_relu(_conv(c3, a["spm.c4.w"], 2), a["spm.c4.b"])
        m1 = mx.addmm(a["spm.fc1.b"], c1.reshape(bs, -1, c1.shape[-1]), a["spm.fc1.w"])  # [B, H/4 W/4, C]
        c = mx.concatenate(
            [
                mx.addmm(a[f"spm.fc{i}.b"], t.reshape(bs, -1, t.shape[-1]), a[f"spm.fc{i}.w"])
                for i, t in ((2, c2), (3, c3), (4, c4))
            ],
            1,
        ).astype(mx.float32)
        # the ViT tokens: patch embedding, cls, registers
        p = (
            x_vit.reshape(bs, self.gh, PATCH, self.gw, PATCH, 3)
            .transpose(0, 1, 3, 2, 4, 5)
            .reshape(bs, self.gh * self.gw, -1)
        )
        p = mx.addmm(a["patch.b"], p.astype(dt), a["patch.w"]).astype(mx.float32)
        prefix = mx.concatenate(
            [
                mx.broadcast_to(a["tok.cls"].reshape(1, 1, C), (bs, 1, C)),
                mx.broadcast_to(a["tok.reg"], (bs, REGISTERS, C)),
            ],
            1,
        )
        pre = 1 + REGISTERS
        xp = p
        for k, (first, last) in enumerate(INTERACTIONS):
            xp = self._inject(k, xp, c)
            t = mx.concatenate([prefix, xp], 1)
            for i in range(first, last + 1):
                t = mlx_vit.block(a, i, t, VIT_HEADS, VIT_EPS, self.rope)
            prefix, xp = t[:, :pre], t[:, pre:]
            c = self._extract(f"i{k}.ex", c, xp)
            if k == len(INTERACTIONS) - 1:
                for j in range(EXTRACTORS):
                    c = self._extract(f"i{k}.ex{j + 1}", c, xp)
            mx.async_eval(c)
        n2, n3 = 4 * self.ha * self.wa, self.ha * self.wa
        m2 = c[:, :n2].reshape(bs, 2 * self.ha, 2 * self.wa, C)
        m3 = c[:, n2 : n2 + n3].reshape(bs, self.ha, self.wa, C)
        m4 = c[:, n2 + n3 :].reshape(bs, self.ha // 2, self.wa // 2, C)
        # m1 = up(m2) + the CNN's c1 map; the transposed convolution (2 x 2, stride 2) as a GEMM and a pixel shuffle
        u = mx.addmm(a["up.b"], m2.astype(dt), a["up.w"]).reshape(bs, 2 * self.ha, 2 * self.wa, 2, 2, C)
        u = u.transpose(0, 1, 3, 2, 4, 5).reshape(bs, self.hf, self.wf, C)
        m1 = u + m1.reshape(bs, self.hf, self.wf, C)
        return m1, m2, m3, m4

    def features(self, x: mx.array) -> tuple[mx.array, mx.array, list[mx.array]]:
        """Frames `[B, H, W, 3]` in `[0, 1]` (NHWC, float32) -> `(value [B, S, D], fused [B, hf wf, D], units)`."""
        a, dt = self.a, self.dt
        h, w = self.size
        if tuple(x.shape[1:3]) != (h, w):
            x = ops.bilinear_nhwc(x, (h, w), (x.shape[1] / h, x.shape[2] / w), align=False)
        x = _normalise(x, self.mean, self.std)
        x_vit = ops.bilinear_nhwc(x, (self.hv, self.wv), self.vit_ratio, align=False)
        maps = self._adapter(x, x_vit)
        bs = x.shape[0]
        levels, fmaps = [], []
        for i, m in enumerate(maps):
            hh, ww = self.shapes[i]
            y = mx.addmm(a[f"proj{i}.b"], m.astype(dt), a[f"proj{i}.w"]).astype(mx.float32).reshape(bs, hh * ww, D)
            y = y + a[f"pos{i}"]
            levels.append(y)
            fmaps.append(y.reshape(bs, hh, ww, D))
        fused = self._fpn(fmaps).reshape(bs, -1, D)
        value = mx.concatenate([lv.astype(dt) for lv in levels], 1)
        return value, fused, [_unit(lv) for lv in levels]

    def _fpn(self, f: list[mx.array]) -> mx.array:
        """`SimpleFPN`: the top-down sum of the 4 levels into the 1/4 map."""
        a, dt = self.a, self.dt

        def lateral(name: str, m: mx.array, skip: mx.array | float) -> mx.array:
            b, hh, ww, c = m.shape
            y = mx.addmm(a[f"fpn.{name}.b"], m.astype(dt).reshape(-1, c), a[f"fpn.{name}.w"]).reshape(b, hh, ww, -1)
            return _gn(y, a[f"fpn.{name}.gn.g"], a[f"fpn.{name}.gn.b"], skip)

        lat = lateral("l32", f[3], 0.0)
        lat = lateral("l16", f[2], _up2(lat))
        lat = lateral("l8", f[1], _up2(lat))
        y = _conv((f[0] + _up2(lat)).astype(dt), a["fpn.o0.w"]) + a["fpn.o0.b"]
        y = _gn(y, a["fpn.o.gn.g"], a["fpn.o.gn.b"], 0.0).astype(dt)
        return _conv(y, a["fpn.o3.w"]) + a["fpn.o3.b"]

    # ---- the per-frame step

    def _attend(self, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None = None) -> mx.array:
        """Heads of the projected `q`, `k`, `v` `[B, L, D]` -> the merged attention output `[B, Lq, D]`."""
        o = attention(_split_heads(q), _split_heads(k), _split_heads(v), scale=DH**-0.5, mask=mask)
        return _merge_heads(o)

    def _tail(self, name: str, x: mx.array, o: mx.array, dup: float = 1.0) -> mx.array:
        a = self.a
        return _block_tail(
            x, o, a[f"{name}.o.w"] if f"{name}.o.w" in a else a[f"{name}.op.w"],
            a[f"{name}.o.b"] if f"{name}.o.b" in a else a[f"{name}.op.b"],
            a[f"{name}.ln1.g"], a[f"{name}.ln1.b"], a[f"{name}.up.w"], a[f"{name}.up.b"],
            a[f"{name}.dn.w"], a[f"{name}.dn.b"], a[f"{name}.ln2.g"], a[f"{name}.ln2.b"], mx.array(dup),
        )  # fmt: skip

    def _lin(self, name: str, x: mx.array) -> mx.array:
        return mx.addmm(self.a[f"{name}.b"], x.astype(self.dt), self.a[f"{name}.w"])

    def _dms(self, name: str, q: mx.array, value: mx.array, ref: mx.array) -> mx.array:
        """`DMSMHA_Block` on `q` `[1, Q, D]`: deformable attention over the 4 levels + ReLU MLP, post-norm."""
        o = self._msda(name, q, value[None], ref, self.norm_main, self.shapes, HEADS)
        return self._tail(name, q, o, dup=2.0)

    def _mha(self, name: str, q: mx.array, kv_src: mx.array) -> mx.array:
        """`MHA_Block(q, kv, kv)`: `q` `[B, Lq, D]` float32 stream, `kv_src` `[B, Lk, D]`."""
        qp = self._lin(f"{name}.q", q)
        k, v = mx.split(self._lin(f"{name}.kv", kv_src), 2, axis=-1)
        return self._tail(name, q, self._attend(qp, k, v))

    def _correlate(self, q: mx.array, units: list[mx.array], cw: mx.array, cb: mx.array) -> mx.array:
        """`multiscale_correlation` of `q` `[N, D]`: cosine per level, upsampled to 1/4, mixed -> `[N, P]`."""
        n = q.shape[0]
        qn = _unit(q)
        mixed = cb
        for i, (u, (hh, ww)) in enumerate(zip(units, self.shapes, strict=True)):
            c = (qn @ u.T).reshape(n, hh, ww)
            if i:
                uh, uw = self.taps[i - 1]
                c = (uh @ c) @ uw
            mixed = mixed + cw[i] * c
        return mixed.reshape(n, -1)

    def _coords(self, idx: mx.array) -> mx.array:
        """Cell centres `(x, y)` in network pixels of flat 1/4 indices."""
        x = (idx % self.wf).astype(mx.float32) + 0.5
        y = (idx // self.wf).astype(mx.float32) + 0.5
        return mx.stack([x, y], -1) * STRIDE

    def _rerank(self, q: mx.array, f: _Frame) -> mx.array:
        a = self.a
        n = q.shape[0]
        c1 = self.corr(q, f.units, a["corr.w"], a["corr.b"])
        top = mx.argpartition(-c1, TOPK - 1, axis=-1)[:, :TOPK]
        ref = mx.clip(self._coords(top.reshape(-1)) / self.limit, 0, 1).reshape(1, n * TOPK, 1, 1, 1, 2)
        qk = mx.repeat(q, TOPK, axis=0)[None]
        for i in range(LAYERS):
            qk = self._dms(f"rr.d{i}", qk, f.value, ref)
        cand = (mx.addmm(a["rr.fl.b"], qk[0].astype(self.dt), a["rr.fl.w1"]).reshape(n, TOPK, D)
                + (q.astype(self.dt) @ a["rr.fl.w2"])[:, None])  # fmt: skip
        out = self._mha("rr.fus", q[:, None], cand)  # [N, 1, D]
        return mx.addmm(a["rr.fp.b"], out[:, 0].astype(self.dt), a["rr.fp.w1"]) + q.astype(self.dt) @ a["rr.fp.w2"]

    def _memory_layer(self, i: int, x: mx.array, qkv: mx.array, mask: mx.array, *, last: bool) -> mx.array:
        """Memory attention layer `i` on `x = qkv + temb` `[N, s + 1, D]`; `last`: only the query's own slot."""
        a = self.a
        n, s1, _ = x.shape
        name = f"ma{i}"
        v = self._lin(f"{name}.v", qkv)
        if last:
            qp = self._lin(f"{name}.q", x[:, -1:])
            k = self._lin(f"{name}.k", x)
            return self._tail(name, x[:, -1:], self._attend(qp, k, v, mask))
        qp, k = mx.split(self._lin(f"{name}.qk", x), 2, axis=-1)
        del a, n, s1
        return self._tail(name, x, self._attend(qp, k, v, mask))

    def step(self, qi: mx.array, mem: mx.array | None, age: mx.array, f: _Frame) -> tuple[mx.array, mx.array, mx.array]:
        """`track_frame`: positions `[N, 2]` (network pixels), visibility logits `[N]`, memory entry `[N, D]`.

        Of the active queries `qi` `[N, D]` with the memory `mem` `[N, s, D]`; `age` `[N]`: frames since their start.
        """
        a = self.a
        s = 0 if mem is None else mem.shape[1]
        mask = (mx.arange(s + 1)[None, :] >= (s - age)[:, None])[:, None, None, :]
        temb = self.temb[self.memory - s :]
        q = qi
        qkv = None
        for i in range(LAYERS):
            q = self._mha(f"fa{i}", q[None], f.fused[None])[0]
            qp, k, v = mx.split(self._lin(f"qa{i}.qkv", q[None]), 3, axis=-1)
            q = self._tail(f"qa{i}", q[None], self._attend(qp, k, v))[0]
            own = q[:, None]
            if qkv is None:
                qkv = own if mem is None else mx.concatenate([mem, own], 1)
            else:
                qkv = mx.concatenate([qkv[:, :-1], own], 1) if s else own
            x = qkv + temb
            if i < LAYERS - 1:
                qkv = self._memory_layer(i, x, qkv, mask, last=False)
                q = qkv[:, -1]
            else:
                q = self._memory_layer(i, x, qkv, mask, last=True)[:, 0]
        q = self._lin("p1", q)
        q = self._lin("p2", self._rerank(q.astype(mx.float32), f)).astype(mx.float32)
        c2 = self.corr(q, f.units, a["corr.w"], a["corr.b"])
        p_patch = self._coords(mx.argmax(c2, axis=-1))
        ref = mx.clip(p_patch / self.limit, 0, 1).reshape(1, -1, 1, 1, 1, 2)
        qo = q[None]
        for i in range(LAYERS):
            qo = self._dms(f"ph.d{i}", qo, f.value, ref)
        off = mx.tanh(self._lin("ph.off", self._ln(qo[0], "ph.off.ln", 1e-5))).astype(mx.float32) * STRIDE
        vis = self._lin("ph.v2", mx.maximum(self._lin("ph.v0", q), 0))[:, 0].astype(mx.float32)
        return p_patch + off, vis, q

    # ---- the online pass

    def __call__(  # noqa: PLR0915 - the online loop
        self, frames: Callable[[int], mx.array], n: int, size: tuple[int, int], queries: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Tracks `[T, Q, 2]` `(x, y)` in input pixels and visibility `[T, Q]` of `queries` `[Q, 3]` `(t, x, y)`.

        `frames(t)`: `[1, 3, H, W]` in `[0, 1]`.
        """
        h, w = size
        q = np.array(queries, dtype=np.float32)
        nq = len(q)
        qt = q[:, 0].astype(np.int64)
        xy = q[:, 1:] + 0.5
        if self.support_grid > 0:
            g = _grid(self.support_grid, h, w)
            qt = np.concatenate([qt, np.zeros(len(g), np.int64)])
            xy = np.concatenate([xy, g])
        order = np.argsort(qt, kind="stable")
        starts = qt[order]
        total = len(starts)
        xy_sorted = (xy[order] / np.array([w, h], np.float32)).astype(np.float32)
        scale = mx.array([w / self.size[1], h / self.size[0]], mx.float32)
        first = int(starts[0]) if total else n
        tracks: dict[int, mx.array] = {}
        logits: dict[int, mx.array] = {}
        outs: dict[int, mx.array] = {}
        qi: mx.array | None = None
        active = 0
        prev: list[mx.array] = []
        for s0 in range(first, n, FRAME_CHUNK):
            ts = list(range(s0, min(n, s0 + FRAME_CHUNK)))
            x = mx.concatenate([frames(t) for t in ts]).transpose(0, 2, 3, 1)
            value, fused, units = self.features(x)
            for j, t in enumerate(ts):
                new = active
                while new < total and starts[new] <= t:
                    new += 1
                if new > active:
                    grid = mx.array(xy_sorted[active:new] * 2 - 1)[None, :, None]
                    f4 = fused[j].reshape(1, self.hf, self.wf, D)
                    smp = ops.grid_sample(f4, grid, align_corners=False, border=True)[0, :, 0].astype(mx.float32)
                    qi = smp if qi is None else mx.concatenate([qi, smp])
                    active = new
                frame = _Frame(value[j], fused[j], [u[j] for u in units])
                slots = min(self.memory, -(-max(t - int(starts[0]), 0) // SLOT_BUCKET) * SLOT_BUCKET)
                mem = None
                if slots:
                    rows = []
                    for ft in range(t - slots, t):
                        o = outs.get(ft)
                        rows.append(
                            mx.zeros((active, D), mx.float32)
                            if o is None
                            else mx.pad(o, [(0, active - o.shape[0]), (0, 0)])
                        )
                    mem = mx.stack(rows, axis=1)
                age = mx.array(np.clip(t - starts[:active], 0, None).astype(np.int32))
                pos, vis, qn = self.step(qi, mem, age, frame)
                tracks[t], logits[t], outs[t] = pos * scale, vis, qn
                outs.pop(t - self.memory - 1, None)
                mx.async_eval(pos, vis, qn)
                if prev:
                    mx.eval(prev.pop())
                prev.append(vis)
        done = list(range(first, n)) if total else []
        inv = np.empty(total, np.int64)
        inv[order] = np.arange(total)
        sel = mx.array(inv[:nq])
        if done:
            tr = mx.stack([mx.pad(tracks[t], [(0, total - tracks[t].shape[0]), (0, 0)]) for t in done])
            lg = mx.stack(
                [mx.pad(logits[t], [(0, total - logits[t].shape[0])], constant_values=-math.inf) for t in done]
            )
            pad = first
        else:
            tr, lg, pad = mx.zeros((0, total, 2)), mx.zeros((0, total)), n
        tr = mx.concatenate([mx.zeros((pad, total, 2)), tr])
        lg = mx.concatenate([mx.full((pad, total), -math.inf), lg])
        tr, lg = mx.take(tr, sel, axis=1) - 0.5, mx.take(lg, sel, axis=1)
        before = (mx.arange(n)[:, None] < queries[None, :, 0])[..., None]
        tr = mx.where(before, queries[None, :, 1:].astype(mx.float32), tr)
        return tr, mx.sigmoid(lg - math.log(0.8 / 0.2))


def _grid(n: int, h: int, w: int) -> np.ndarray:
    """Upstream `get_points_on_a_grid(n, (h, w))`: `[n^2, 2]` `(x, y)`, edge-aligned pixels (margin `w / 64`)."""
    if n == 1:
        return np.array([[w / 2, h / 2]], np.float32)
    m = w / 64
    ys = np.linspace(m, h - m, n, dtype=np.float32)
    xs = np.linspace(m, w - m, n, dtype=np.float32)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    return np.stack([gx, gy], -1).reshape(-1, 2)


@mx.compile
def _inject_out(xp: mx.array, y: mx.array, gamma: mx.array, qn: mx.array) -> mx.array:
    """`xp + gamma * (attn + qn)` (gamma folded into the output projection that made `y`)."""
    return xp + y.astype(mx.float32) + gamma * qn


@mx.compile
def _extract_out(c: mx.array, o: mx.array, wo: mx.array, bo: mx.array, qn: mx.array) -> mx.array:
    """`c + attn + qn`."""
    return c + mx.addmm(bo, o.astype(wo.dtype), wo).astype(mx.float32) + qn
