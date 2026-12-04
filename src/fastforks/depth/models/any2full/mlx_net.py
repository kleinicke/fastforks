"""Any2Full on Apple MLX, channels-last.

The Depth Anything V2 ViT and DPT head (`fastforks.shared.depth_anything_v2`, `fastforks.shared.mlx_vit`) plus the
prompt stream of `net.Any2FullNet`: the sparse-depth embedding, the three prompt branches (attention with the q / k of
the ViT block's normalised input and the prompt's values, then an MLP) and the feature fusion MLPs.

The maths of `Any2FullNet.forward` for a resized, normalised `[B, 3, h, w]` image (both sides multiples of 14) and the
normalised disparity `[B, h, w]` (float32): the network's disparity `[B, h, w]`. The least-squares fit to the prompt
(`finish`) and the input preparation (`prepare_inputs`) are written here too, in NumPy and MLX operations.

Weights are converted as the Depth Anything V2 port does (LayerScale folded, projections as matmuls, convolutions as
`[O, kH, kW, I]`); the branches' LayerScale (`ls2`) is folded into their MLP, the depth embedding's three strided
convolutions are one `[K, C]` matmul (as the torch network does). In a float16 run the depth embedding (pooling, hole
filling, its matmuls and the modulating MLPs) and the 1-channel output convolution stay float32, as the torch runner.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, metal_kernel, mx, tuning
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.depth_anything_v2 import mlx_net as dav2
from fastforks.shared.depth_anything_v2.mlx_net import HEADS, LAYERS, PATCH, head, head_params
from fastforks.shared.mlx_vit import EPS, _embed, blocks, dinov2_params, dinov2_table, gelu

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


LAYOUT = "a2f-v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
GRIDS = (14, 7, 3)  # fixed: upstream pools each patch to these grids (patch, patch // 2, patch // 4)
MASK_EPS = 1e-6  # fixed: upstream's "has depth" test, value > per-sample minimum + eps
POOL_EPS = 1e-5  # fixed: upstream's pooled-mean denominator eps and pooled-mask validity threshold
TABLES = 8  # position tables kept (one per grid size, least recently used dropped)
HOST = (*dav2.HOST, "embed.pos.cls", "embed.pos.grid")
FIT_MIN = 1e-5  # fixed: upstream fits on prompt disparities above this
DISP_MIN = 1e-3  # fixed: upstream clamps the fitted disparity to 1 / max_depth (1e3)
DEPTH = (1e-6, 1e3)  # fixed: upstream min_depth / max_depth
EPS_INV = 1e-8  # fixed: upstream's 1 / (disparity + eps)


def fp32(k: str) -> bool:
    """Parameters the conversion cache keeps float32 whatever the run dtype (the depth embedding, the head output)."""
    return dav2.fp32(k) or k.startswith("embed.")


def _remap(key: str, layers: Sequence[int]) -> str:
    """Upstream checkpoint key -> `prepare`'s (`net.Any2FullNet.checkpoint_keys`)."""
    k = key.removeprefix("module.")
    k = k.replace("pretrained.prompt_depth_embedding.patch_embed.", "embed.")
    k = k.replace("pretrained.prompt_depth_embedding.", "embed.")
    k = k.replace("pretrained.prompt_detph_norm.", "prompt_norm.")
    k = k.replace("pretrained_prompt_depth_fusion.", "fusion.")
    k = k.replace("pretrained_prompt_depth_scale.", "scale.")
    if k.startswith("pretrained.blocks.") and ".prompt_depth_" in k:
        i, rest = k.removeprefix("pretrained.blocks.").split(".", 1)
        k = f"branches.{layers.index(int(i))}.{rest.removeprefix('attn.').removeprefix('prompt_depth_')}"
    return k


def prepare(state: dict[str, Any], arch: str) -> dict[str, mx.array]:
    """Checkpoint tensors (upstream `Any2Full` names) -> the float32 arrays `forward` uses."""
    layers = tuple(i - 1 for i in LAYERS[arch])[1:]  # upstream's 0-based blocks with a prompt branch
    state = {_remap(k, layers): v for k, v in state.items()}
    vit = {k.removeprefix("pretrained."): state.pop(k) for k in list(state) if k.startswith("pretrained.")}
    out = dinov2_params(vit, PATCH)
    out.update(head_params(state))

    def take(k: str) -> np.ndarray:
        return f64(state.pop(k))

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def linear(to: str, frm: str, scale: np.ndarray | float = 1.0) -> None:
        put(to + ".weight", take(frm + ".weight").T * scale)
        put(to + ".bias", take(frm + ".bias") * scale)

    for j in range(len(layers)):
        b = f"branches.{j}."
        for n in ("norm", "norm2"):
            put(f"br{j}.{n}.weight", take(f"{b}{n}.weight"))
            put(f"br{j}.{n}.bias", take(f"{b}{n}.bias"))
        for n in ("bias", "proj", "qk", "mlp.fc1"):
            linear(f"br{j}.{n.removeprefix('mlp.')}", b + n)
        linear(f"br{j}.fc2", b + "mlp.fc2", take(b + "ls2.gamma"))  # LayerScale folded
        for n, frm in (("fusion", "fusion"), ("scale", "scale")):
            linear(f"{n}{j}.0", f"{frm}.{j}.0")
            linear(f"{n}{j}.2", f"{frm}.{j}.2")
    put("prompt_norm.weight", take("prompt_norm.weight"))
    put("prompt_norm.bias", take("prompt_norm.bias"))
    for n in ("rgbd_proj_s", "rgbd_proj_b"):
        linear(f"embed.{n}.0", f"embed.{n}.0")
        linear(f"embed.{n}.2", f"embed.{n}.2")
    enc = [
        (take(f"embed.depth_heatmap_encoder.{i}.weight"), take(f"embed.depth_heatmap_encoder.{i}.bias"))
        for i in range(3)
    ]
    put("embed.enc.weight", np.concatenate([w.reshape(w.shape[0], -1) for w, _ in enc], 1).T)  # [K, C]
    put("embed.enc.bias", np.sum([b for _, b in enc], axis=0))
    pos = take("embed.pos_embed")[0]
    put("embed.pos.cls", pos[:1])
    put("embed.pos.grid", pos[1:])
    return out


@functools.lru_cache(maxsize=8)
def _pool(g: int) -> np.ndarray:
    """`adaptive_avg_pool` of a 14-vector to `g` bins as a `[g, 14]` matrix (bins may overlap, as torch's)."""
    m = np.zeros((g, PATCH), np.float32)
    for i in range(g):
        lo, hi = i * PATCH // g, -(-(i + 1) * PATCH // g)
        m[i, lo:hi] = 1 / (hi - lo)
    return m


# One thread per patch: upstream's `efficient_nearest_fill` on its g x g cell grid, G - 1 steps, in thread-private
# arrays (the graph of 13 steps x ~20 tiny operations kept 200 MB of intermediates alive and was a quarter slower).
_FILL = metal_kernel(
    name="any2full_fill",
    input_names=["xs", "ms"],
    output_names=["out"],
    source="""
        const float POOL_EPS = 1e-5f;  // POOL_EPS
        uint n = thread_position_in_grid.x;
        if (n >= uint(xs_shape[0])) return;  // the patch count: a shape, not a template value
        float h[G * G], v[G * G], nh[G * G], nv[G * G];
        for (int i = 0; i < G * G; ++i) {
            float m = ms[n * G * G + i];
            h[i] = xs[n * G * G + i] / (m + POOL_EPS);
            v[i] = m >= POOL_EPS ? 1.0f : 0.0f;
        }
        for (int s = 0; s < G - 1; ++s) {
            for (int r = 0; r < G; ++r) {
                for (int c = 0; c < G; ++c) {
                    int i = r * G + c;
                    nh[i] = h[i];
                    nv[i] = v[i];
                    if (v[i] != 0.0f) continue;
                    float cnt = 0.0f, sum = 0.0f;
                    for (int dr = max(r - 1, 0); dr <= min(r + 1, G - 1); ++dr) {
                        for (int dc = max(c - 1, 0); dc <= min(c + 1, G - 1); ++dc) {
                            cnt += v[dr * G + dc];
                            sum += h[dr * G + dc] * v[dr * G + dc];
                        }
                    }
                    if (cnt > 0.0f) {
                        nh[i] = sum / cnt;
                        nv[i] = 1.0f;
                    }
                }
            }
            for (int i = 0; i < G * G; ++i) {
                h[i] = nh[i];
                v[i] = nv[i];
            }
        }
        for (int i = 0; i < G * G; ++i) out[n * G * G + i] = h[i];
    """,
)


def _fill(xs: mx.array, ms: mx.array, g: int) -> mx.array:
    """Pooled values `xs` and weights `ms` (`[N, g, g]`): the mean, empty cells filled from their neighbours."""
    n = xs.shape[0]
    tg = tuning().threadgroup
    return _FILL(
        inputs=[xs, ms],
        template=[("G", g)],
        grid=(-(-n // tg) * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(n, g, g)],
        output_dtypes=[mx.float32],
    )[0]


def _mlp(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`Linear, GELU, Linear`."""
    return mx.addmm(p[k + ".2.bias"], gelu(mx.addmm(p[k + ".0.bias"], x, p[k + ".0.weight"])), p[k + ".2.weight"])


def embed(p: dict[str, mx.array], d: mx.array, rgb: mx.array, table: mx.array) -> tuple[mx.array, mx.array]:
    """Upstream `SparseDepthEmbed`: normalised disparity `[B, H, W]`, ViT tokens `[B, 1 + N, C]` -> prompt, key mask."""
    b, hh, ww = d.shape
    gh, gw = hh // PATCH, ww // PATCH
    m = (d > mx.min(d, axis=(1, 2), keepdims=True) + MASK_EPS).astype(d.dtype)
    shape = (b, gh, PATCH, gw, PATCH)
    dp = (d * m).reshape(shape).transpose(0, 1, 3, 2, 4)  # [B, gh, gw, 14, 14]
    mp = m.reshape(shape).transpose(0, 1, 3, 2, 4)
    cols = []
    for g in GRIDS:
        if g == PATCH:
            xs, ms = dp, mp
        else:
            pm = mx.array(_pool(g))
            xs, ms = pm @ dp @ pm.T, pm @ mp @ pm.T
        ms = ms.reshape(-1, g, g)
        heat = _fill(xs.reshape(-1, g, g), ms, g)
        cols += [heat.reshape(b, gh * gw, g * g), ms.reshape(b, gh * gw, g * g)]
    t = mx.addmm(
        p["embed.enc.bias"], mx.concatenate(cols, -1), p["embed.enc.weight"]
    )  # the strided convs as one matmul
    t = mx.concatenate([mx.mean(t, axis=1, keepdims=True), t], 1) + table
    z = mx.concatenate([rgb, t], -1)
    t = rgb * (_mlp(p, "embed.rgbd_proj_s", z) + 1) + _mlp(p, "embed.rgbd_proj_b", z)
    has = (mx.max(mp, axis=(3, 4)) > 0).reshape(b, gh * gw)
    return t, mx.concatenate([mx.ones((b, 1), mx.bool_), has], 1)


def _branch(  # noqa: PLR0913, PLR0917 - the branch's pieces
    p: dict[str, mx.array], j: int, heads: int, x1: mx.array, pt: mx.array, mask: mx.array | None
) -> mx.array:
    """`PromptBranch.forward`: the prompt `pt` `[B, N, C]` after one block (`x1`: the ViT block's normalised input)."""
    k = f"br{j}."
    b, n, c = pt.shape
    dt = p[k + "qk.weight"].dtype
    qk = mx.addmm(p[k + "qk.bias"], x1.astype(dt), p[k + "qk.weight"]).reshape(b, n, 2, heads, c // heads)
    qk = qk.transpose(2, 0, 3, 1, 4)
    h = auto_layer_norm(pt, p[k + "norm.weight"], p[k + "norm.bias"], 1e-5).astype(dt)
    v = mx.addmm(p[k + "bias.bias"], h, p[k + "bias.weight"]).reshape(b, n, heads, c // heads).transpose(0, 2, 1, 3)
    o = attention(qk[0], qk[1], v, scale=(c // heads) ** -0.5, mask=mask)
    pt = pt + mx.addmm(p[k + "proj.bias"], o.transpose(0, 2, 1, 3).reshape(b, n, c), p[k + "proj.weight"])
    h = auto_layer_norm(pt, p[k + "norm2.weight"], p[k + "norm2.bias"], EPS).astype(dt)
    h = gelu(mx.addmm(p[k + "fc1.bias"], h, p[k + "fc1.weight"]))
    return pt + mx.addmm(p[k + "fc2.bias"], h, p[k + "fc2.weight"])


@functools.lru_cache(maxsize=64)
def _taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinear (`align_corners=True`) taps of one axis: `(i0, i1, weight of i1)`, as torch computes them (fp32)."""
    src = np.arange(n_out, dtype=np.float32) * (np.float32(n_in - 1) / np.float32(max(n_out - 1, 1)))
    i0 = np.minimum(np.floor(src).astype(np.int32), n_in - 1)
    return i0, np.minimum(i0 + 1, n_in - 1), (src - i0).astype(np.float32)


@functools.lru_cache(maxsize=64)
def _matrix(n_in: int, n_out: int) -> np.ndarray:
    """Dense linear-interpolation matrix `[n_out, n_in]` (float32) of one axis."""
    i0, i1, t = _taps(n_in, n_out)
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), 1 - t)
    np.add.at(m, (rows, i1), t)
    return m


def resize(x: mx.array, h: int, w: int) -> mx.array:
    """`F.interpolate(mode="bilinear", align_corners=True)` of `[B, H, W, C]`.

    The width by gathers (on the small rows), the height as a matmul (the gather version keeps five copies of the
    largest map alive: 1.3 GB at ViT-L).
    """
    b, h0, w0, c = x.shape
    if w != w0:
        i0, i1, t = _taps(w0, w)
        a = mx.take(x, mx.array(i0), axis=2)
        x = a + (mx.take(x, mx.array(i1), axis=2) - a) * mx.array(t.reshape(1, 1, w, 1)).astype(x.dtype)
    if h != h0:
        x = (mx.array(_matrix(h0, h)).astype(x.dtype) @ x.reshape(b, h0, w * c)).reshape(b, h, w, c)
    return x


def trunk(p: dict[str, mx.array], arch: str, x: mx.array, table: mx.array) -> dict[int, mx.array]:
    """The ViT: the outputs (before the final norm) of the blocks the features and the prompt branches read."""
    layers = LAYERS[arch]
    want = sorted({*layers, *(i - 1 for i in layers[1:])})
    _, hs = blocks(p, max(layers), HEADS[arch], EPS, _embed(p, x, table), want, bounded=True)
    return dict(zip(want, hs, strict=True))


def neck(  # noqa: PLR0913, PLR0917 - the network's pieces
    p: dict[str, mx.array],
    arch: str,
    by: dict[int, mx.array],
    d: mx.array,
    etable: mx.array,
    up: dav2.Resize = resize,
    sync: Callable[[mx.array], object] = lambda x: x,
) -> mx.array:
    """The block outputs `trunk` returns and the normalised disparity `[B, h, w]` -> float32 disparity `[B, h, w]`."""
    heads, layers = HEADS[arch], LAYERS[arch]
    feats = [auto_layer_norm(by[i], p["norm.weight"], p["norm.bias"], EPS)[:, 1:] for i in layers]
    h0, w0 = d.shape[1] // PATCH, d.shape[2] // PATCH
    pre = {j: by[i - 1] for j, i in enumerate(layers[1:])}
    pt, has = embed(p, d, pre[0].astype(mx.float32), etable)
    pt = pt.astype(feats[0].dtype)
    mask: mx.array | None = has[:, None, None]
    for j in range(len(pre)):
        i = layers[j + 1] - 1  # the block that follows `pre[j]`: its norm1 feeds the branch's q / k
        x1 = auto_layer_norm(pre[j], p[f"blocks.{i}.norm1.weight"], p[f"blocks.{i}.norm1.bias"], EPS)
        pt = _branch(p, j, heads, x1, pt, mask)
        sync(pt)
        q = auto_layer_norm(pt, p["prompt_norm.weight"], p["prompt_norm.bias"], EPS)[:, 1:]
        f = feats[j + 1]
        feats[j + 1] = (_mlp(p, f"scale{j}", q) + 1) * f + _mlp(p, f"fusion{j}", mx.concatenate([f, q], -1))
        sync(feats[j + 1])
        mask = None  # upstream: later stages get an all-ones mask
    return head(p, feats, h0, w0, sigmoid=False, up=up, sync=sync)


class Engine:
    """The MLX network of one loaded model: converted weights, position tables and the compiled forward."""

    def __init__(self, p32: dict[str, mx.array], arch: str, dtype: str, up: dav2.Resize = resize) -> None:
        """Cast the float32 parameters of `prepare` (`p32`, emptied) to the run dtype."""
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in HOST}
        self.pos, self.cls, self.bias = host["pos.grid"], host["pos.cls"], host["patch.bias"]  # fp32, as upstream
        self.epos, self.ecls = host["embed.pos.grid"], host["embed.pos.cls"]
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)

        def rest(by: dict[int, mx.array], d: mx.array, etable: mx.array) -> mx.array:
            return neck(self.p, arch, by, d, etable, up)

        def staged(by: dict[int, mx.array], d: mx.array, etable: mx.array) -> mx.array:
            return neck(self.p, arch, by, d, etable, up, sync=mx.eval)  # a stage at a time: its transients are freed

        c = tuning().compile_steps
        self.eager = bool(c)
        self.rest = staged if c else rest
        self.arch = arch
        self.tables: OrderedDict[tuple[int, int], tuple[mx.array, mx.array]] = OrderedDict()

    def table(self, h0: int, w0: int) -> tuple[mx.array, mx.array]:
        """The ViT's `[1 + h0 * w0, C]` position table (run dtype) and the depth embedding's (float32)."""
        key = (h0, w0)
        if key not in self.tables:
            vit = mx.array(dinov2_table(self.cls, self.pos, self.bias, h0, w0)).astype(self.dtype)
            emb = mx.array(dinov2_table(self.ecls, self.epos, np.float32(0), h0, w0))
            mx.eval(vit, emb)
            self.tables[key] = (vit, emb)
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def __call__(self, image: mx.array, disp: mx.array) -> mx.array:
        """Normalised `[B, 3, h, w]`, normalised disparity `[B, h, w]` -> float32 `[B, h, w]` (lazy)."""
        table, etable = self.table(image.shape[2] // PATCH, image.shape[3] // PATCH)
        by = trunk(self.p, self.arch, image, table)
        if self.eager:
            mx.eval(by)  # the ViT's block transients are freed before the head's start
        return self.rest(by, disp, etable)


@functools.lru_cache(maxsize=64)
def _cubic(n_in: int, n_out: int) -> np.ndarray:
    """Dense bicubic (`align_corners=True`, A = -0.75) matrix `[n_out, n_in]` of one axis, border-clamped taps."""
    a = np.float32(-0.75)
    src = np.arange(n_out, dtype=np.float32) * (np.float32(n_in - 1) / np.float32(max(n_out - 1, 1)))
    i = np.floor(src)
    t = (src - i).astype(np.float32)
    u = np.float32(1) - t

    def c1(x: np.ndarray) -> np.ndarray:
        return ((a + 2) * x - (a + 3)) * x * x + 1

    def c2(x: np.ndarray) -> np.ndarray:
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

    w = np.stack([c2(t + 1), c1(t), c1(u), c2(u + 1)])
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    for k in range(4):
        np.add.at(m, (rows, np.clip(i.astype(np.int64) + k - 1, 0, n_in - 1)), w[k])
    return m


def image_input(image: mx.array, size: tuple[int, int], mean: np.ndarray, std: np.ndarray) -> mx.array:
    """`[B, 3, H, W]` float32 in `[0, 1]` -> `F.interpolate(bicubic, align_corners=True)` to `size`, normalised."""
    h, w = image.shape[-2:]
    if (h, w) != size:
        image = mx.array(_cubic(h, size[0])) @ image @ mx.array(_cubic(w, size[1]).T)
    return (image - mx.array(mean)) / mx.array(std)


def prepare_inputs(prompt: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Depth `[B, 1, h, w]` -> its disparity `[B, h, w]` (0: missing) and the normalised one, at the network `size`."""
    d = prompt[:, 0].astype(np.float32, copy=False)
    if d.shape[-2:] != size:  # nearest, torch's source index floor(dst * in / out)
        rows = np.minimum(
            (np.arange(size[0], dtype=np.float32) * np.float32(d.shape[1] / size[0])).astype(np.int64), d.shape[1] - 1
        )
        cols = np.minimum(
            (np.arange(size[1], dtype=np.float32) * np.float32(d.shape[2] / size[1])).astype(np.int64), d.shape[2] - 1
        )
        d = d[:, rows][:, :, cols]
    ok = np.isfinite(d) & (d > 0)
    disp = np.where(ok, 1 / (np.where(ok, d, 0) + np.float32(EPS_INV)), 0).astype(np.float32)
    m = disp != 0
    ax = (1, 2)
    n = m.sum(ax, keepdims=True)
    mean = np.where(n > 0, disp.sum(ax, keepdims=True) / np.maximum(n, 1), 0).astype(np.float32)
    var = np.where(m, (disp - mean) ** 2, 0).sum(ax, keepdims=True) / np.maximum(n - 1, 1)
    std = np.where((n > 1) & (var > 0), np.sqrt(var), 1).astype(np.float32)
    return disp, ((disp - mean) / std).astype(np.float32)


def finish(pred: mx.array, disp: mx.array) -> mx.array:
    """Network disparity `[B, h, w]` + prompt disparity -> metric depth `[B, h, w]` (float32) at the network size."""
    ax = (1, 2)
    sel = disp > FIT_MIN
    n = mx.maximum(sel.sum(ax, keepdims=True), 1)
    pm = mx.where(sel, pred, 0).sum(ax, keepdims=True) / n
    tm = mx.where(sel, disp, 0).sum(ax, keepdims=True) / n
    pc = mx.where(sel, pred - pm, 0)
    num = (pc * (disp - tm)).sum(ax, keepdims=True)
    den = (pc * pc).sum(ax, keepdims=True)
    a = mx.where(den > 0, num / mx.maximum(den, 1e-30), 0)
    fit = a * pred + (tm - a * pm)  # no prompt pixel: n -> 1, tm = 0, fit 0 (upstream's pinverse of an empty system)
    return mx.clip(1 / (mx.maximum(fit, DISP_MIN) + EPS_INV), *DEPTH)
