"""TripoSR on Apple MLX (`device="mlx"`): image -> triplane, and the triplane's density grid / vertex colours.

The maths of `model.TripoSRNet` and `model.density_grid` / `model.query`, hand-written. Prepared once, at conversion
(stored float32, cast to the run dtype by the cache except where noted):
- the DINO ViT-B/16: q / k / v packed into one matmul, the patch convolution as one matmul on `(y, x, c)`-flattened
  patches, the position table interpolated to the fixed 32 x 32 grid (transformers 4.35's `scale_factor` rule) with
  the class token and the patch bias folded in;
- the backbone's input: the learned triplane tokens go through the GroupNorm and `proj_in` before any image is seen,
  so that product (and the tokens for the final residual) are constants, kept float32; the attentions' q / k / v packed
  (the cross-attention's k and v, from the image tokens, in one matmul), the transposed convolution as one matmul and
  a pixel shuffle;
- the NeRF decoder's first layer split per plane (`[3, 40, 64]`, float32) and its colour / density rows.

Per call the grid query is exact but factorised, as the torch runner's: the three planes' bilinear samples on the
grid are separable (`W @ plane @ W^T` with a `[res, 64]` interpolation matrix, zero padding outside the plane), the
first decoder layer is evaluated once per plane on `res^2` points, and the remaining layers run on x-slabs of the
grid; the last only for the density row.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import converted, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_vit import blocks, dinov2_table, gelu, patches

if TYPE_CHECKING:
    import torch

    from fastforks.multiview._runner import Context

LAYOUT = "v1"  # version of `prepare`'s parameter layout (part of the conversion cache's file name)
RADIUS = 0.87  # upstream renderer radius: the object fits in [-RADIUS, RADIUS]^3
SIZE, PATCH, DIM, HEADS = 512, 16, 768, 12  # the image encoder
VIT_EPS, EPS = 1e-12, 1e-5
CTX_DIM, BB_DIM, BB_HEADS, BB_DEPTH, GROUPS = 768, 1024, 16, 16, 32  # the backbone
PLANE, TOKENS, FEATURES = 64, 32, 40  # triplane resolution, token grid, feature channels
HIDDEN, POINTS = 64, 1 << 18  # decoder width; grid points per slab
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def fp32(name: str) -> bool:
    """The arrays kept float32 whatever the run dtype: the constants of the token stream and the decoder's ends."""
    return name.startswith(("tok.", "dec.first", "dec.last", "dec.colour", "enc.table", "enc.mean", "enc.std"))


def prepare(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:  # noqa: PLR0915 - one pass over the checkpoint
    """The checkpoint's tensors (upstream names) -> the float32 arrays the forward uses. Empties `state`."""
    out: dict[str, mx.array] = {}

    def take(k: str) -> np.ndarray:
        return state.pop(k).double().numpy()

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    v = "image_tokenizer.model."
    w = take(f"{v}embeddings.patch_embeddings.projection.weight")  # [C, 3, 16, 16]
    put("enc.patch.weight", w.transpose(2, 3, 1, 0).reshape(PATCH * PATCH * 3, -1))
    cls, pos = take(f"{v}embeddings.cls_token")[0], take(f"{v}embeddings.position_embeddings")[0]
    bias = take(f"{v}embeddings.patch_embeddings.projection.bias")
    side = TOKENS
    put("enc.table", dinov2_table(pos[:1] + cls, pos[1:], bias, side, side))
    put("enc.mean", np.array(MEAN).reshape(1, 1, 1, 3))
    put("enc.std", np.array(STD).reshape(1, 1, 1, 3))
    for i in range(12):
        b, s = f"blocks.{i}.", f"{v}encoder.layer.{i}."
        a = f"{s}attention.attention."
        put(f"{b}qkv.weight", np.concatenate([take(f"{a}{n}.weight") for n in ("query", "key", "value")]).T)
        put(f"{b}qkv.bias", np.concatenate([take(f"{a}{n}.bias") for n in ("query", "key", "value")]))
        put(f"{b}proj.weight", take(f"{s}attention.output.dense.weight").T)
        put(f"{b}proj.bias", take(f"{s}attention.output.dense.bias"))
        put(f"{b}fc1.weight", take(f"{s}intermediate.dense.weight").T)
        put(f"{b}fc1.bias", take(f"{s}intermediate.dense.bias"))
        put(f"{b}fc2.weight", take(f"{s}output.dense.weight").T)
        put(f"{b}fc2.bias", take(f"{s}output.dense.bias"))
        for n, m in (("norm1", "layernorm_before"), ("norm2", "layernorm_after")):
            put(f"{b}{n}.weight", take(f"{s}{m}.weight"))
            put(f"{b}{n}.bias", take(f"{s}{m}.bias"))
    put("norm.weight", take(f"{v}layernorm.weight"))
    put("norm.bias", take(f"{v}layernorm.bias"))

    # The backbone's input is the learned tokens: GroupNorm and `proj_in` of them are constants.
    emb = take("tokenizer.embeddings")  # [3, C, 32, 32]
    c = emb.shape[1]
    tokens = emb.transpose(1, 0, 2, 3).reshape(c, -1)  # [C, 3 * 32 * 32]
    grouped = tokens.reshape(GROUPS, -1)
    normed = ((grouped - grouped.mean(1, keepdims=True)) / np.sqrt(grouped.var(1, keepdims=True) + 1e-6)).reshape(c, -1)
    normed = normed * take("backbone.norm.weight")[:, None] + take("backbone.norm.bias")[:, None]
    put("tok.x0", normed.T @ take("backbone.proj_in.weight").T + take("backbone.proj_in.bias"))
    put("tok.res", tokens.T)
    for i in range(BB_DEPTH):
        b, s = f"t.{i}.", f"backbone.transformer_blocks.{i}."
        for n in ("norm1", "norm2", "norm3"):
            put(f"{b}{n}.weight", take(f"{s}{n}.weight"))
            put(f"{b}{n}.bias", take(f"{s}{n}.bias"))
        put(f"{b}sa.qkv", np.concatenate([take(f"{s}attn1.to_{n}.weight") for n in "qkv"]).T)
        put(f"{b}sa.out.weight", take(f"{s}attn1.to_out.0.weight").T)
        put(f"{b}sa.out.bias", take(f"{s}attn1.to_out.0.bias"))
        put(f"{b}ca.q", take(f"{s}attn2.to_q.weight").T)
        put(f"{b}ca.kv", np.concatenate([take(f"{s}attn2.to_{n}.weight") for n in "kv"]).T)
        put(f"{b}ca.out.weight", take(f"{s}attn2.to_out.0.weight").T)
        put(f"{b}ca.out.bias", take(f"{s}attn2.to_out.0.bias"))
        put(f"{b}ff.proj.weight", take(f"{s}ff.net.0.proj.weight").T)
        put(f"{b}ff.proj.bias", take(f"{s}ff.net.0.proj.bias"))
        put(f"{b}ff.out.weight", take(f"{s}ff.net.2.weight").T)
        put(f"{b}ff.out.bias", take(f"{s}ff.net.2.bias"))
    put("t.out.weight", take("backbone.proj_out.weight").T)
    put("t.out.bias", take("backbone.proj_out.bias"))
    up = take("post_processor.upsample.weight")  # ConvTranspose2d [C, 40, 2, 2]
    put("up.weight", up.reshape(up.shape[0], -1))  # columns (feature, dy, dx)
    put("up.bias", take("post_processor.upsample.bias"))

    # The NeRF decoder: layers 0, 2, ..., 18 (SiLUs between).
    first = take("decoder.layers.0.weight")  # [64, 3 * 40]
    put("dec.first.weight", first.reshape(HIDDEN, 3, FEATURES).transpose(1, 2, 0))  # [plane, feature, 64]
    put("dec.first.bias", take("decoder.layers.0.bias"))
    for i in range(8):
        put(f"dec.h{i}.weight", take(f"decoder.layers.{2 * i + 2}.weight").T)
        put(f"dec.h{i}.bias", take(f"decoder.layers.{2 * i + 2}.bias"))
    last, last_b = take("decoder.layers.18.weight"), take("decoder.layers.18.bias")  # [4, 64]
    put("dec.last.weight", last[0])
    put("dec.last.bias", last_b[:1])
    put("dec.colour.weight", last[1:4].T)
    put("dec.colour.bias", last_b[1:4])
    return out


def _interp(res: int) -> np.ndarray:
    """`[res, 64]`: bilinear (`align_corners=False`, zero padding) weights of the grid's samples on one plane axis."""
    t = np.linspace(0, 1, res, dtype=np.float32) * np.float32(2 * RADIUS) + np.float32(-RADIUS)
    u = (t + np.float32(RADIUS)) / np.float32(2 * RADIUS) * np.float32(2) + np.float32(-1)
    return _bilinear(u)


def _bilinear(u: np.ndarray) -> np.ndarray:
    """`[len(u), 64]` weights of the normalised coordinates `u` on a 64-sample axis."""
    pix = ((u.astype(np.float64) + 1) * PLANE - 1) / 2
    i0 = np.floor(pix).astype(np.int64)
    frac = pix - i0
    out = np.zeros((len(u), PLANE), np.float64)
    rows = np.arange(len(u))
    for off, wt in ((0, 1 - frac), (1, frac)):
        i = i0 + off
        ok = (i >= 0) & (i < PLANE)
        out[rows[ok], i[ok]] += wt[ok]
    return out.astype(np.float32)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _backbone_block(p: dict[str, mx.array], i: int, x: mx.array, ctx: mx.array) -> mx.array:
    """One `BasicTransformerBlock` on tokens `[1, N, 1024]` (float32 stream) and the image tokens `[1, 1025, 768]`."""
    b = f"t.{i}."
    dt = p[b + "sa.qkv"].dtype
    n = x.shape[1]
    h = auto_layer_norm(x, p[b + "norm1.weight"], p[b + "norm1.bias"], EPS).astype(dt)
    q, k, v = (a.reshape(1, n, BB_HEADS, -1).transpose(0, 2, 1, 3) for a in mx.split(h @ p[b + "sa.qkv"], 3, axis=-1))
    h = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
    h = h.transpose(0, 2, 1, 3).reshape(1, n, -1)
    x = x + mx.addmm(p[b + "sa.out.bias"], h, p[b + "sa.out.weight"])
    h = auto_layer_norm(x, p[b + "norm2.weight"], p[b + "norm2.bias"], EPS).astype(dt)
    q = (h @ p[b + "ca.q"]).reshape(1, n, BB_HEADS, -1).transpose(0, 2, 1, 3)
    k, v = (
        a.reshape(1, -1, BB_HEADS, q.shape[-1]).transpose(0, 2, 1, 3) for a in mx.split(ctx @ p[b + "ca.kv"], 2, -1)
    )
    h = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
    h = h.transpose(0, 2, 1, 3).reshape(1, n, -1)
    x = x + mx.addmm(p[b + "ca.out.bias"], h, p[b + "ca.out.weight"])
    h = auto_layer_norm(x, p[b + "norm3.weight"], p[b + "norm3.bias"], EPS).astype(dt)
    h, gate = mx.split(mx.addmm(p[b + "ff.proj.bias"], h, p[b + "ff.proj.weight"]), 2, axis=-1)
    return x + mx.addmm(p[b + "ff.out.bias"], h * gelu(gate), p[b + "ff.out.weight"])


def triplane(p: dict[str, mx.array], image: mx.array) -> mx.array:
    """`[1, 3, 512, 512]` float32 RGB in `[0, 1]` -> triplanes `[3, 40, 64, 64]` float32."""
    dt = p["enc.patch.weight"].dtype
    x = ((image.transpose(0, 2, 3, 1) - p["enc.mean"]) / p["enc.std"]).transpose(0, 3, 1, 2)
    x = patches(x.astype(dt), PATCH) @ p["enc.patch.weight"]
    tok = mx.concatenate([mx.zeros((1, 1, x.shape[-1]), x.dtype), x], axis=1).astype(mx.float32) + p["enc.table"]
    tok, _ = blocks(p, 12, HEADS, VIT_EPS, tok, (), None, bounded=True)
    ctx = auto_layer_norm(tok, p["norm.weight"], p["norm.bias"], VIT_EPS).astype(dt)
    mx.eval(ctx)
    x = p["tok.x0"][None]
    for i in range(BB_DEPTH):
        x = _backbone_block(p, i, x, ctx)
        mx.async_eval(x)
    tokens = (mx.addmm(p["t.out.bias"], x.astype(dt), p["t.out.weight"]) + p["tok.res"]).reshape(3, TOKENS * TOKENS, -1)
    up = mx.addmm(mx.repeat(p["up.bias"], 4), tokens.astype(dt), p["up.weight"])  # [3, 1024, 160]
    up = up.reshape(3, TOKENS, TOKENS, FEATURES, 2, 2).transpose(0, 3, 1, 4, 2, 5)
    return up.reshape(3, FEATURES, PLANE, PLANE).astype(mx.float32)


def _slab(  # noqa: PLR0913, PLR0917 - the slab's operands
    xy: mx.array, xz: mx.array, yz: mx.array, ws: tuple[mx.array, ...], last: mx.array, last_b: mx.array
) -> mx.array:
    """Activated density of one x-slab of the grid `[s, r, r]` from the first layer's per-plane maps."""
    h = _silu((xy[:, :, None] + xz[:, None] + yz[None]).astype(ws[0].dtype))
    for i in range(0, len(ws), 2):
        h = _silu(mx.addmm(ws[i + 1], h, ws[i]))
    raw = mx.sum(h.astype(mx.float32) * last, axis=-1) + last_b
    return mx.exp(mx.minimum(raw, 80.0) - 1.0)


_slab_compiled = mx.compile(_slab)


def density_grid(p: dict[str, mx.array], planes: mx.array, res: int) -> mx.array:
    """Activated density `exp(raw - 1)` on the `res`^3 grid (axes x, y, z), float32 (lazy)."""
    w = mx.array(_interp(res))  # [res, 64]
    first = p["dec.first.weight"].astype(mx.float32)  # [3, 40, 64]
    # contract the features first, then the separable bilinear resampling W @ plane^T @ W^T, per output channel
    pw = mx.einsum("pco,pchw->pohw", first, planes)  # [3, 64, 64(h), 64(w)]
    # sample[i, j] = sum_{h, w} W[i, w] W[j, h] pw[h, w]
    maps = mx.einsum("pohi,jh->pijo", mx.einsum("pohw,iw->pohi", pw, w), w)  # [3, r, r, 64]
    xy, xz, yz = maps[0] + p["dec.first.bias"], maps[1], maps[2]
    ws = tuple(a for i in range(8) for a in (p[f"dec.h{i}.weight"], p[f"dec.h{i}.bias"]))
    step = max(1, POINTS // (res * res))
    out = []
    for i in range(0, res, step):
        s = slice(i, min(res, i + step))
        d = _slab_compiled(xy[s], xz[s], yz, ws, p["dec.last.weight"], p["dec.last.bias"])
        mx.async_eval(d)
        out.append(d)
    return mx.concatenate(out)


def colours(p: dict[str, mx.array], planes: mx.array, points: mx.array) -> mx.array:
    """Upstream `query_triplane`'s colour at `[N, 3]` points in `[-RADIUS, RADIUS]`: `sigmoid(raw)` `[N, 3]` float32."""
    x = (points + RADIUS) / (2 * RADIUS) * 2 - 1
    feats = []
    flat = [planes_flat(planes, k) for k in range(3)]
    for a, b in ((0, 1), (0, 2), (1, 2)):  # the planes' (width, height) axes
        pix = ((x[:, [a, b]] + 1) * PLANE - 1) / 2
        i0 = mx.floor(pix)
        frac = pix - i0
        i0 = i0.astype(mx.int32)
        f = 0
        for dy in (0, 1):
            for dx in (0, 1):
                ix, iy = i0[:, 0] + dx, i0[:, 1] + dy
                ok = (ix >= 0) & (ix < PLANE) & (iy >= 0) & (iy < PLANE)
                wt = (frac[:, 0] if dx else 1 - frac[:, 0]) * (frac[:, 1] if dy else 1 - frac[:, 1])
                idx = mx.clip(iy, 0, PLANE - 1) * PLANE + mx.clip(ix, 0, PLANE - 1)
                f = f + (wt * ok)[:, None] * flat[len(feats)][idx]
        feats.append(f)
    h = p["dec.first.bias"].astype(mx.float32)
    first = p["dec.first.weight"].astype(mx.float32)
    h = h + sum(f @ first[i] for i, f in enumerate(feats))
    h = _silu(h)
    for i in range(8):
        h = _silu(mx.addmm(p[f"dec.h{i}.bias"].astype(mx.float32), h, p[f"dec.h{i}.weight"].astype(mx.float32)))
    return mx.sigmoid(mx.addmm(p["dec.colour.bias"], h, p["dec.colour.weight"]))


def planes_flat(planes: mx.array, i: int) -> mx.array:
    """Plane `i` as `[64 * 64, 40]` (rows h * 64 + w)."""
    return planes[i].transpose(1, 2, 0).reshape(PLANE * PLANE, FEATURES)


class Engine:
    """The MLX network of one loaded model: converted weights and the three calls."""

    def __init__(self, ctx: Context) -> None:
        """Convert (or read the cached) weights for `ctx`."""
        self.p = converted(ctx, LAYOUT, lambda: prepare(ctx.state_dict()), dtype=ctx.dtype, fp32=fp32)

    def triplane(self, image: torch.Tensor) -> mx.array:
        """`[1, 3, 512, 512]` float32 CPU RGB -> triplanes `[3, 40, 64, 64]` float32."""
        from fastforks._core.mlx import to_mx  # noqa: PLC0415 - MLX only

        planes = triplane(self.p, to_mx(image.float().contiguous()))
        mx.eval(planes)
        return planes

    def mesh(self, planes: mx.array, res: int, threshold: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Upstream `extract_mesh`: vertices, faces, uint8 colours of the `threshold` iso-surface."""
        import torch  # noqa: PLC0415 - the marching cubes and the result are torch

        from fastforks.stereo.geometry.mesh import marching_cubes  # noqa: PLC0415

        density = density_grid(self.p, planes, res)
        mx.eval(density)
        field = torch.from_numpy(np.array(density))
        del density
        step = 2 * RADIUS / (res - 1)
        mesh = marching_cubes(field, threshold, spacing=(step,) * 3, origin=(-RADIUS,) * 3)
        del field
        if not len(mesh.vertices):
            return mesh.vertices, mesh.faces, mesh.vertices.to(torch.uint8)
        rgb = colours(self.p, planes, mx.array(mesh.vertices.numpy()))
        mx.eval(rgb)
        rgb = torch.from_numpy(np.array(rgb))
        return mesh.vertices, mesh.faces, (rgb * 255).round().to(torch.uint8)
