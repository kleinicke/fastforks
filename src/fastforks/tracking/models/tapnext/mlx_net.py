"""TAPNext in MLX operations, no exported graph.

The TRecViT-B tracker (`net/tapnext.py`): 8 x 8 patches of a 256 x 256 frame plus one token per query point, twelve
blocks of a gated linear recurrence over time (per token: a temporal convolution of width 4 and an RG-LRU scan, then a
gated MLP) followed by a ViT layer over the tokens of the frame, then the coordinate and visibility heads (512-bin
classification with a windowed soft-argmax).

The pass is online as upstream's: one frame at a time, carrying each block's RG-LRU hidden state and the last three
inputs of its temporal convolution (`[N, C]` and `[3, N, C]` float32 per block, 190 MB for 256 queries), the frame's
outputs queued with `mx.async_eval` so the host builds the next frame while the GPU runs this one. The residual stream,
the norms, the temporal convolution, the recurrence, the query embedding and the heads are float32 whatever the run
dtype; the GEMMs (projections, the block-diagonal gates, attention, the MLPs) run in the run dtype, as upstream's
float16 autocast. A query token is the point's embedding on the query's frame, the unknown token before it and the mask
token after it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import attention, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_resize

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import torch

LAYOUT = "tapnext-v1"
SOURCES = (Path(__file__),)

SIZE = 256  # the network's resolution
WIDTH, HEADS, DEPTH, PATCH, CONV_WIDTH = 768, 12, 12, 8, 4
GRID = SIZE // PATCH  # 32 x 32 patch tokens
BLOCKS = 12  # block-diagonal gate blocks (the recurrence's heads)
RADIUS, TEMPERATURE = 20, 0.5  # the soft-argmax window (bins) and the softmax temperature


def fp32(k: str) -> bool:
    """Arrays kept float32 whatever the run dtype.

    The tokens, tables and embeddings, the norm parameters, the temporal convolution, the recurrence's decay and the
    gate biases (added to the float32 stream), and the heads.
    """
    return k.startswith(("pos", "tok.", "q.", "head.", "enc.")) or any(
        s in k for s in (".rn", ".ln", ".conv.", ".decay", ".gate.b")
    )


# --------------------------------------------------------------------------- conversion


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(x, 0)


class _Converter:
    """The checkpoint's tensors as float32 numpy, each read once; `put` stores float32 arrays."""

    def __init__(self, state: Mapping[str, torch.Tensor]) -> None:
        self.state = state
        self.used: set[str] = set()
        self.out: dict[str, mx.array] = {}

    def take(self, k: str) -> np.ndarray:
        self.used.add(k)
        return self.state[k].float().numpy()

    def put(self, k: str, a: np.ndarray) -> None:
        self.out[k] = mx.array(np.ascontiguousarray(a, dtype=np.float32))

    def linear(self, name: str, src: str) -> None:
        """A Linear `[out, in]` as `[in, out]` (+ the bias)."""
        self.put(f"{name}.w", self.take(f"{src}.weight").T)
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def norm(self, name: str, src: str) -> None:
        self.put(f"{name}.g", self.take(f"{src}.weight"))
        self.put(f"{name}.b", self.take(f"{src}.bias"))

    def embeddings(self) -> None:
        # the patch embedding as a matmul over `(ph, pw, c)` patches
        self.put("patch.w", self.take("lin_proj.weight").transpose(2, 3, 1, 0).reshape(PATCH * PATCH * 3, WIDTH))
        self.put("patch.b", self.take("lin_proj.bias"))
        self.put("pos", self.take("image_pos_emb").reshape(GRID * GRID, WIDTH))
        for name, src in (("mask", "mask_token"), ("unknown", "unknown_token"), ("point", "point_query_token")):
            self.put(f"tok.{name}", self.take(src).reshape(WIDTH))
        # the query position table is separable (x on the first half of the channels, y on the second)
        table = self.take("query_pos_embed").reshape(SIZE, SIZE, WIDTH)
        x, y = table[0, :, : WIDTH // 2], table[:, 0, WIDTH // 2 :]
        if not (
            np.array_equal(table[..., : WIDTH // 2], np.broadcast_to(x, (SIZE, SIZE, WIDTH // 2)))
            and np.array_equal(table[..., WIDTH // 2 :], np.broadcast_to(y[:, None], (SIZE, SIZE, WIDTH // 2)))
        ):
            msg = "tapnext: the query position table is not separable"
            raise ValueError(msg)
        self.put("q.x", x)
        self.put("q.y", y)

    def block(self, i: int) -> None:
        b, s = f"b{i}", f"blocks.{i}.ssm_block"
        r = f"{s}.recurrent_block"
        self.put(f"{b}.rn1", self.take(f"{s}.temporal_pre_norm.scale") + 1)
        self.put(f"{b}.rn2", self.take(f"{s}.channel_pre_norm.scale") + 1)
        # linear_y (the gate branch) and linear_x in one GEMM
        self.put(
            f"{b}.yx.w", np.concatenate([self.take(f"{r}.linear_y.weight").T, self.take(f"{r}.linear_x.weight").T], 1)
        )
        self.put(f"{b}.yx.b", np.concatenate([self.take(f"{r}.linear_y.bias"), self.take(f"{r}.linear_x.bias")]))
        self.linear(f"{b}.out", f"{r}.linear_out")
        self.put(f"{b}.conv.w", self.take(f"{r}.conv_1d.w"))
        self.put(f"{b}.conv.b", self.take(f"{r}.conv_1d.b"))
        self.put(f"{b}.decay", -8 * _softplus(self.take(f"{r}.rg_lru.a_param")))
        # both block-diagonal gates in one batched GEMM `[12, 64, 128]`
        ig, ag = (self.take(f"{r}.rg_lru.{n}.w") for n in ("input_gate", "a_gate"))
        self.put(f"{b}.gate.w", np.concatenate([ig, ag], 2))
        ib, ab = (self.take(f"{r}.rg_lru.{n}.b") for n in ("input_gate", "a_gate"))
        self.put(f"{b}.gate.b", np.concatenate([ib, ab], 1)[:, None])
        m = f"{s}.mlp_block"
        up, upb = self.take(f"{m}.ffw_up.w"), self.take(f"{m}.ffw_up.b")  # [2, C, 4C], [2, 1, 1, 4C]
        self.put(f"{b}.up.w", np.concatenate([up[0], up[1]], 1))
        self.put(f"{b}.up.b", np.concatenate([upb[0, 0, 0], upb[1, 0, 0]]))
        self.linear(f"{b}.down", f"{m}.ffw_down")
        v = f"blocks.{i}.vit_block"
        self.norm(f"{b}.ln1", f"{v}.ln_1")
        self.norm(f"{b}.ln2", f"{v}.ln_2")
        self.put(f"{b}.qkv.w", self.take(f"{v}.self_attention.in_proj_weight").T)
        self.put(f"{b}.qkv.b", self.take(f"{v}.self_attention.in_proj_bias"))
        self.linear(f"{b}.proj", f"{v}.self_attention.out_proj")
        self.linear(f"{b}.fc1", f"{v}.mlp.0")
        self.linear(f"{b}.fc2", f"{v}.mlp.3")

    def heads(self) -> None:
        self.norm("enc.ln", "encoder_norm")
        for head in ("visible_head", "coordinate_head"):
            name = f"head.{head[:3]}"
            for j in (0, 3, 6):
                self.linear(f"{name}.{j}", f"{head}.{j}")
            for j in (1, 4):
                self.norm(f"{name}.{j}", f"{head}.{j}")


def prepare(state: Mapping[str, torch.Tensor]) -> dict[str, mx.array]:
    """The checkpoint (torch tensors, upstream's names) -> float32 arrays: linear weights `[in, out]`, fused GEMMs."""
    c = _Converter(state)
    c.embeddings()
    for i in range(DEPTH):
        c.block(i)
    c.heads()
    left = {k for k in state if not k.endswith("num_batches_tracked")} - c.used
    if left:
        msg = f"tapnext: checkpoint tensors not converted: {sorted(left)[:5]}"
        raise ValueError(msg)
    return c.out


# --------------------------------------------------------------------------- operations


@mx.compile
def _gelu(y: mx.array) -> mx.array:
    """Exact GELU, computed in float32."""
    x = y.astype(mx.float32)
    return (0.5 * x * (1 + mx.erf(x * 0.7071067811865476))).astype(y.dtype)


def _gelu_tanh_f32(x: mx.array) -> mx.array:
    return 0.5 * x * (1 + mx.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


@mx.compile
def _split_yx(yx: mx.array) -> tuple[mx.array, mx.array]:
    """`yx` `[N, 2C]` -> the gate branch (GELU-tanh, run dtype) and the recurrence input (float32)."""
    y, x = yx[:, :WIDTH], yx[:, WIDTH:]
    return _gelu_tanh_f32(y.astype(mx.float32)).astype(yx.dtype), x.astype(mx.float32)


@mx.compile
def _conv_step(xb: mx.array, state: mx.array, w: mx.array, b: mx.array) -> tuple[mx.array, mx.array]:
    """The temporal convolution of one frame: `[N, C]` input, the last three inputs `[3, N, C]` as the state."""
    xp = mx.concatenate([state, xb[None]])  # [4, N, C]
    out = b + xp[0] * w[0] + xp[1] * w[1] + xp[2] * w[2] + xp[3] * w[3]
    return out, xp[1:]


@mx.compile
def _lru_step(  # noqa: PLR0913, PLR0917 - the recurrence's tensors
    gates: mx.array,
    bias: mx.array,
    conv: mx.array,
    decay: mx.array,
    hidden: mx.array,
    y: mx.array,
    first: mx.array,
) -> tuple[mx.array, mx.array]:
    """One RG-LRU step. `gates` `[12, N, 128]` (input gate, decay gate), `conv` `[N, C]`; returns `(h, h * y)`.

    `first`: the video's first frame, where the input multiplier is 1 and the hidden state starts at zero.
    """
    g = gates.astype(mx.float32) + bias
    n = conv.shape[0]
    ig = g[..., : WIDTH // BLOCKS].transpose(1, 0, 2).reshape(n, WIDTH)
    ag = g[..., WIDTH // BLOCKS :].transpose(1, 0, 2).reshape(n, WIDTH)
    log_a = decay * mx.sigmoid(ag)
    mult = mx.where(first, 1.0, mx.sqrt(1 - mx.exp(2 * log_a)))
    h = mx.exp(log_a) * hidden + conv * mx.sigmoid(ig) * mult
    return h, (h * y.astype(mx.float32)).astype(y.dtype)


@mx.compile
def _geglu(up: mx.array) -> mx.array:
    """`up` `[N, 8C]` -> GELU-tanh(first half) * second half, in the run dtype."""
    half = up.shape[-1] // 2
    return (_gelu_tanh_f32(up[:, :half].astype(mx.float32)).astype(up.dtype)) * up[:, half:]


@mx.compile
def _add(x: mx.array, y: mx.array) -> mx.array:
    """The float32 residual stream plus a run-dtype branch."""
    return x + y.astype(mx.float32)


@mx.compile
def _query_tokens(queries: mx.array, point: mx.array, frame: mx.array, mask: mx.array, unknown: mx.array) -> mx.array:
    """`[Q, C]` query tokens of frame `frame`: the point on the query's frame, unknown before it, mask after it."""
    qt = queries[:, None]
    return mx.where(frame == qt, point, mx.where(frame < qt, unknown, mask))


@mx.compile
def _soft_argmax(logits: mx.array) -> mx.array:
    """`(y, x)` `[Q, 2]` (+ 0.5, model pixels) of the coordinate logits `[Q, 512]`: the windowed soft-argmax."""
    pos = logits.reshape(logits.shape[0], 2, -1)
    idx = mx.arange(pos.shape[-1], dtype=mx.float32)
    top = mx.argmax(pos, -1, keepdims=True).astype(mx.float32)
    near = mx.abs(idx - top) <= RADIUS
    p = mx.softmax(pos * TEMPERATURE, -1) * near
    return (p * idx).sum(-1) / p.sum(-1) + 0.5


def _resize_weights(h: int, w: int) -> tuple[mx.array, mx.array]:
    return (
        mx.array(mlx_resize.antialias_weights(h, SIZE, "bilinear")),
        mx.array(mlx_resize.antialias_weights(w, SIZE, "bilinear")),
    )


# --------------------------------------------------------------------------- the network


class MlxTapnext:
    """TAPNext (BootsTAPNext-B or TAPNext++) from the converted arrays (`prepare`) in the run dtype `dtype`."""

    def __init__(self, arrays: Mapping[str, mx.array], dtype: str) -> None:
        """Wrap the converted `arrays` (run dtype `dtype`)."""
        self.a = dict(arrays)
        self.dt = getattr(mx, dtype)
        self._resize: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}

    # ---- the query points

    def query_embedding(self, pos: mx.array) -> mx.array:
        """Point-query tokens `[Q, C]` of the positions `[Q, 2]` `(y, x)` in model pixels.

        The separable position table sampled bilinearly (`grid_sample`, `align_corners=False`, zero padding), plus the
        point-query token.
        """
        a = self.a
        c = pos - 0.5
        f = mx.floor(c)
        frac = c - f
        i0 = f.astype(mx.int32)
        emb_x = mx.zeros((pos.shape[0], WIDTH // 2), mx.float32)
        emb_y = mx.zeros_like(emb_x)
        for dy in (0, 1):
            for dx in (0, 1):
                iy, ix = i0[:, 0] + dy, i0[:, 1] + dx
                ok = ((iy >= 0) & (iy < SIZE) & (ix >= 0) & (ix < SIZE)).astype(mx.float32)
                w = (frac[:, 0] if dy else 1 - frac[:, 0]) * (frac[:, 1] if dx else 1 - frac[:, 1]) * ok
                emb_x = emb_x + w[:, None] * mx.take(a["q.x"], mx.clip(ix, 0, SIZE - 1), axis=0)
                emb_y = emb_y + w[:, None] * mx.take(a["q.y"], mx.clip(iy, 0, SIZE - 1), axis=0)
        return a["tok.point"] + mx.concatenate([emb_x, emb_y], -1)

    # ---- one frame

    def _block(
        self, x: mx.array, k: int, state: tuple[mx.array, mx.array], *, first: mx.array
    ) -> tuple[mx.array, tuple]:
        a, p, dt = self.a, f"b{k}", self.dt
        n = x.shape[0]
        # the recurrence over time, per token
        h = mx.fast.rms_norm(x, a[f"{p}.rn1"], 1e-6).astype(dt)
        y, xb = _split_yx(mx.addmm(a[f"{p}.yx.b"], h, a[f"{p}.yx.w"]))
        conv, hist = _conv_step(xb, state[1], a[f"{p}.conv.w"], a[f"{p}.conv.b"])
        gates = conv.astype(dt).reshape(n, BLOCKS, -1).transpose(1, 0, 2) @ a[f"{p}.gate.w"]
        hidden, gated = _lru_step(gates, a[f"{p}.gate.b"], conv, a[f"{p}.decay"], state[0], y, first)
        x = _add(x, mx.addmm(a[f"{p}.out.b"], gated, a[f"{p}.out.w"]))
        h = mx.fast.rms_norm(x, a[f"{p}.rn2"], 1e-6).astype(dt)
        x = _add(x, mx.addmm(a[f"{p}.down.b"], _geglu(mx.addmm(a[f"{p}.up.b"], h, a[f"{p}.up.w"])), a[f"{p}.down.w"]))
        # the ViT layer over the frame's tokens
        h = auto_layer_norm(x, a[f"{p}.ln1.g"], a[f"{p}.ln1.b"], 1e-6).astype(dt)
        qkv = mx.addmm(a[f"{p}.qkv.b"], h, a[f"{p}.qkv.w"])
        q, kk, v = (z.reshape(n, HEADS, -1).transpose(1, 0, 2)[None] for z in mx.split(qkv, 3, -1))
        o = attention(q, kk, v, scale=(WIDTH // HEADS) ** -0.5)[0].transpose(1, 0, 2).reshape(n, WIDTH)
        x = _add(x, mx.addmm(a[f"{p}.proj.b"], o, a[f"{p}.proj.w"]))
        h = auto_layer_norm(x, a[f"{p}.ln2.g"], a[f"{p}.ln2.b"], 1e-6).astype(dt)
        x = _add(x, mx.addmm(a[f"{p}.fc2.b"], _gelu(mx.addmm(a[f"{p}.fc1.b"], h, a[f"{p}.fc1.w"])), a[f"{p}.fc2.w"]))
        return x, (hidden, hist)

    def _head(self, name: str, x: mx.array) -> mx.array:
        a = self.a
        for j in (0, 3):
            x = mx.addmm(a[f"head.{name}.{j}.b"], x, a[f"head.{name}.{j}.w"])
            x = _gelu(auto_layer_norm(x, a[f"head.{name}.{j + 1}.g"], a[f"head.{name}.{j + 1}.b"], 1e-5))
        return mx.addmm(a[f"head.{name}.6.b"], x, a[f"head.{name}.6.w"])

    def step(
        self,
        video: mx.array,
        frame: mx.array,
        queries: mx.array,
        point: mx.array,
        state: list[tuple[mx.array, mx.array]],
    ) -> tuple[mx.array, mx.array, list[tuple[mx.array, mx.array]]]:
        """One frame `video` `[3, 256, 256]` in `[-1, 1]`: `(y, x)` `[Q, 2]`, visible logits `[Q]`, the new state."""
        a, dt = self.a, self.dt
        first = frame == 0  # the recurrent state restarts on the first frame
        patches = video.reshape(3, GRID, PATCH, GRID, PATCH).transpose(1, 3, 2, 4, 0).reshape(GRID * GRID, -1)
        x = mx.addmm(a["patch.b"], patches.astype(dt), a["patch.w"]).astype(mx.float32) + a["pos"]
        x = mx.concatenate([x, _query_tokens(queries, point, frame, a["tok.mask"], a["tok.unknown"])])
        new = []
        for k in range(DEPTH):
            x, s = self._block(x, k, state[k], first=first)
            new.append(s)
        p = auto_layer_norm(x[GRID * GRID :], a["enc.ln.g"], a["enc.ln.b"], 1e-5)
        return _soft_argmax(self._head("coo", p)), self._head("vis", p)[:, 0], new

    # ---- the online pass

    def __call__(
        self, frame: Callable[[int], mx.array], n: int, size: tuple[int, int], queries: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Tracks `[T, Q, 2]` `(x, y)` in input pixels and visibility `[T, Q]` of `queries` `[Q, 3]` `(t, x, y)`."""
        h, w = size
        scale = mx.array([SIZE / w, SIZE / h], mx.float32)  # (x, y)
        qt = queries[:, 0]
        point = self.query_embedding(((queries[:, 1:] + 0.5) * scale)[:, ::-1])
        tokens = GRID * GRID + queries.shape[0]
        zero = (mx.zeros((tokens, WIDTH), mx.float32), mx.zeros((CONV_WIDTH - 1, tokens, WIDTH), mx.float32))
        state = [zero] * DEPTH
        if (h, w) not in self._resize and (h, w) != (SIZE, SIZE):
            self._resize[h, w] = _resize_weights(h, w)
        tracks, vis = [], []
        for t in range(n):
            x = frame(t)
            if (h, w) != (SIZE, SIZE):
                wh, ww = self._resize[h, w]
                x = wh @ (x @ ww.T)
            yx, logit, state = self.step(x[0] * 2 - 1, mx.array(float(t)), qt, point, state)
            tracks.append(yx[:, ::-1] / scale - 0.5)
            vis.append(mx.sigmoid(logit))
            mx.async_eval(tracks[-1], vis[-1], *(z for s in state for z in s))
            if t:
                mx.eval(vis[t - 1])  # at most two frames queued
        return mx.stack(tracks), mx.stack(vis)
