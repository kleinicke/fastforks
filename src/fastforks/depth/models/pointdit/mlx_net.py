"""PointDiT on Apple MLX (`device="mlx"`): the folded DiT of `net.py` in MLX operations, on the DINOv3 features.

The folds are those of `net.PointDiT` (adaLN modulations are constants per Euler step and block; q / k rows permuted to
the rotate-half layout; the point-map embedding is linear up to the transformer), done once at conversion in float32
NumPy (no torch ops) and stored per step: `a1 / a2` (norm scales), `qkb` / `b12` (biases with the shifts), `g1 / g2`
(gates). The DINOv3 encoder is `features/models/dinov3`'s MLX engine (the caller loads it and passes the hidden states).

Per image size (cached): the RoPE tables and the position term `[h * w, C]` (the 32 x 32 grid, bicubic like
`F.interpolate(align_corners=False)`, in NumPy), and the dense bilinear matrices of the input resize.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import attention, mx, tuning
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_vit import rotate

from .net import EPS, FREQ, GRID, HEAD, LN_EPS, PATCH, THETA, Config, _half_perm

if TYPE_CHECKING:
    from collections.abc import Callable

LAYOUT = "pdit-v1"  # version of `prepare`'s parameter layout (the step count is part of the cache key too)
HOST = ("pos", "const")  # float32 host arrays: the position grid and the constant bias
TABLES = 8  # per-size tables kept (least recently used dropped)
_KEEP32 = (".a1", ".a2", ".qkn")  # norm scales stay float32 (the torch runners keep them so)


def fp32(key: str) -> bool:
    """Parameters kept in float32 whatever the run dtype."""
    return key in HOST or key.endswith(_KEEP32)


def schedule(steps: int) -> list[tuple[float, float]]:
    """Per Euler step `(t_next - t, 1 - t)` as `net.timesteps` (float32 `linspace`)."""
    t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    return [(float(t[i + 1] - t[i]), float(max(np.float32(1) - t[i], 0))) for i in range(steps)]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-x))


def prepare(sd: dict[str, np.ndarray], cfg: Config, steps: int) -> dict[str, np.ndarray]:
    """Upstream `model_ema1` arrays (float32 NumPy) -> the folded float32 parameters (`net.PointDiT.__init__`)."""
    c, cy = cfg.hidden, 4 * cfg.enc_hidden
    f32 = np.float32
    t = np.linspace(0.0, 1.0, steps + 1, dtype=f32)[:-1]
    half = FREQ // 2
    freqs = np.exp(-math.log(THETA) * np.arange(half, dtype=f32) / half).astype(f32)
    args = t[:, None] * freqs[None]
    emb = np.concatenate([np.cos(args), np.sin(args)], -1).astype(f32)
    temb = emb @ sd["t_embedder.mlp.0.weight"].T + sd["t_embedder.mlp.0.bias"]
    temb = _silu(temb) @ sd["t_embedder.mlp.2.weight"].T + sd["t_embedder.mlp.2.bias"]
    cond = _silu(temb).astype(f32)  # [steps, C]
    out: dict[str, np.ndarray] = {}
    perm = _half_perm(cfg.heads).numpy()
    rows = np.concatenate([perm, perm + c, np.arange(2 * c, 3 * c)])
    head = np.concatenate([np.arange(0, HEAD, 2), np.arange(1, HEAD, 2)])
    for i in range(cfg.depth):
        p = f"blocks.{i}."
        mod = cond @ sd[p + "adaLN_modulation.1.weight"].T + sd[p + "adaLN_modulation.1.bias"]
        sh1, sc1, g1, sh2, sc2, g2 = np.split(mod.astype(f32), 6, -1)
        qkv_w = sd[p + "attn.qkv.weight"][rows]
        qkv_b = sd[p + "attn.qkv.bias"][rows]
        w12, b12 = sd[p + "mlp.w12.weight"], sd[p + "mlp.w12.bias"]
        b = f"b{i}."
        out[b + "qkv.w"] = np.ascontiguousarray(qkv_w.T)
        out[b + "qkv.b"] = (qkv_b + sh1 @ qkv_w.T).astype(f32)
        out[b + "a1"] = (sd[p + "norm1.weight"] * (1 + sc1)).astype(f32)
        out[b + "qkn"] = np.stack([sd[p + "attn.q_norm.weight"], sd[p + "attn.k_norm.weight"]])[:, head].reshape(
            2, 1, 1, 1, HEAD
        )
        out[b + "proj.w"] = np.ascontiguousarray(sd[p + "attn.proj.weight"].T)
        out[b + "proj.b"] = sd[p + "attn.proj.bias"]
        out[b + "g1"] = g1.astype(f32)
        out[b + "a2"] = (sd[p + "norm2.weight"] * (1 + sc2)).astype(f32)
        out[b + "w12"] = np.ascontiguousarray(w12.T)
        out[b + "b12"] = (b12 + sh2 @ w12.T).astype(f32)
        out[b + "w3"] = np.ascontiguousarray(sd[p + "mlp.w3.weight"].T)
        out[b + "b3"] = sd[p + "mlp.w3.bias"]
        out[b + "g2"] = g2.astype(f32)
    fl = "final_layer."
    shift, scale = np.split(
        (cond @ sd[fl + "adaLN_modulation.1.weight"].T + sd[fl + "adaLN_modulation.1.bias"]).astype(f32), 2, -1
    )
    lw, lb = sd[fl + "linear.weight"], sd[fl + "linear.bias"]
    fw = lw[None] * (sd[fl + "norm_final.weight"] * (1 + scale))[:, None]  # [steps, 768, C]
    out["final.w"] = np.ascontiguousarray(fw.transpose(0, 2, 1))
    out["final.b"] = (lb + shift @ lw.T).astype(f32)
    wc = sd["concat_proj.weight"]
    wy, wx = wc[:, :cy], wc[:, cy:]
    w1 = sd["x_embedder.proj1.weight"].transpose(0, 2, 3, 1).reshape(sd["x_embedder.proj1.weight"].shape[0], -1)
    w2 = sd["x_embedder.proj2.weight"][:, :, 0, 0]
    out["wy"] = np.ascontiguousarray(wy.T)
    out["wp"] = np.ascontiguousarray((wx @ w2 @ w1).T)
    g = sd["pos_embed_y"][0] @ wy.T + sd["pos_embed"][0] @ wx.T  # [32 * 32, C]
    out["pos"] = g.reshape(GRID, GRID, c).astype(f32)
    out["const"] = (wx @ sd["x_embedder.proj2.bias"] + sd["concat_proj.bias"]).astype(f32)
    return out


def _cubic_half(n_in: int, n_out: int) -> np.ndarray:
    """Dense `F.interpolate(bicubic, align_corners=False)` matrix `[n_out, n_in]` of one axis (A = -0.75)."""
    a = np.float32(-0.75)
    src = (np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * np.float32(n_in / n_out) - np.float32(0.5)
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


def _linear_half(n_in: int, n_out: int) -> np.ndarray:
    """Dense `F.interpolate(bilinear, align_corners=False)` matrix `[n_out, n_in]` (no antialias, source >= 0)."""
    src = np.maximum(
        (np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * np.float32(n_in / n_out) - np.float32(0.5), 0
    )
    i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    lam = (src - i0).astype(np.float32)
    m = np.zeros((n_out, n_in), np.float32)
    rows = np.arange(n_out)
    np.add.at(m, (rows, i0), 1 - lam)
    np.add.at(m, (rows, i1), lam)
    return m


def resize_input(image: mx.array, size: tuple[int, int]) -> mx.array:
    """`[B, 3, H, W]` -> bilinear (half-pixel, no antialias) `[B, 3, *size]`: two dense matmuls."""
    h, w = image.shape[-2:]
    if (h, w) == size:
        return image
    return mx.array(_linear_half(h, size[0])) @ image @ mx.array(_linear_half(w, size[1]).T)


def _rms(x: mx.array, a: mx.array | None) -> mx.array:
    """RMSNorm times `a` with float32 statistics, in the dtype of `x`."""
    xf = x.astype(mx.float32)
    y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + EPS)
    return (y if a is None else y * a).astype(x.dtype)


def _block(w: dict[str, mx.array], x: mx.array, cos: mx.array, sin: mx.array, heads: int) -> mx.array:
    """One block of one step (`net.block`); `w`: this step's slices."""
    b, n, c = x.shape
    qkv = mx.addmm(w["qkv.b"], _rms(x, w["a1"]), w["qkv.w"]).reshape(b, n, 3, heads, HEAD).transpose(2, 0, 3, 1, 4)
    qk = qkv[:2].astype(mx.float32)
    qk = qk * mx.rsqrt(mx.mean(qk * qk, axis=-1, keepdims=True) + EPS) * w["qkn"]
    qk = rotate(qk, cos, sin).astype(x.dtype)
    o = attention(qk[0], qk[1], qkv[2], scale=HEAD**-0.5).transpose(0, 2, 1, 3).reshape(b, n, c)
    x = x + mx.addmm(w["proj.b"], o, w["proj.w"]) * w["g1"]
    g, u = mx.split(mx.addmm(w["b12"], _rms(x, w["a2"]), w["w12"]), 2, axis=-1)
    return x + mx.addmm(w["b3"], (g * mx.sigmoid(g)) * u, w["w3"]) * w["g2"]


class Engine:
    """The DiT of one loaded model: the folded weights, the sampler and the per-size tables."""

    def __init__(self, p32: dict[str, mx.array], cfg: Config, steps: int, dtype: str) -> None:
        """Cast the parameters of `prepare` (`p32`, emptied) to the run dtype."""
        self.cfg, self.steps, self.sched = cfg, steps, schedule(steps)
        self.dtype = getattr(mx, dtype)
        host = {k: np.array(p32.pop(k)) for k in HOST}
        self.grid, self.const = host["pos"], host["const"]
        self.p = {k: v if fp32(k) else v.astype(self.dtype) for k, v in p32.items()}
        p32.clear()
        mx.eval(self.p)
        per_step = ("qkv.b", "a1", "g1", "a2", "b12", "g2")  # the others are shared by the steps
        self.blocks: list[list[dict[str, mx.array]]] = []  # [step][block]: the arrays of one block of one step
        for s in range(steps):
            row = []
            for i in range(cfg.depth):
                w = {k.split(".", 1)[1]: v for k, v in self.p.items() if k.startswith(f"b{i}.")}
                row.append({k: v[s] if k in per_step else v for k, v in w.items()})
            self.blocks.append(row)
        self.final = [(self.p["final.w"][s], self.p["final.b"][s]) for s in range(steps)]
        mx.eval(self.blocks, self.final)
        c = tuning().compile_steps
        fn: Callable = _block
        self.block = mx.compile(fn) if c else fn
        self.tables: OrderedDict[tuple[int, int], tuple[mx.array, mx.array, mx.array]] = OrderedDict()

    def table(self, h: int, w: int) -> tuple[mx.array, mx.array, mx.array]:
        """`(cos, sin)` `[N, 64]` float32 RoPE of the rotate-half layout and the position term `[N, C]` float32."""
        key = (h, w)
        if key not in self.tables:
            quarter = HEAD // 4
            freqs = 1.0 / (THETA ** (np.arange(0, HEAD // 2, 2)[:quarter].astype(np.float32) / (HEAD // 2)))
            fh = np.arange(h, dtype=np.float32)[:, None] * freqs
            fw = np.arange(w, dtype=np.float32)[:, None] * freqs
            ang = np.concatenate(
                [np.broadcast_to(fh[:, None], (h, w, quarter)), np.broadcast_to(fw[None], (h, w, quarter))], -1
            )
            ang = ang.reshape(h * w, -1)
            ang = np.concatenate([ang, ang], -1).astype(np.float32)
            g = self.grid
            if (h, w) != (GRID, GRID):
                g = np.einsum("hi,ijc->hjc", _cubic_half(GRID, h), g)
                g = np.einsum("wj,hjc->hwc", _cubic_half(GRID, w), g)
            pos = g.reshape(h * w, -1) + self.const
            t = (mx.array(np.cos(ang)), mx.array(np.sin(ang)), mx.array(pos.astype(np.float32)))
            mx.eval(*t)
            self.tables[key] = t
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def condition(self, hidden: list[mx.array], ln: tuple[mx.array, mx.array], h: int, w: int) -> mx.array:
        """The encoder's 4 hidden states (float32 `[B, n, Ce]`) -> the per-image token constant `[B, N, C]` float32."""
        n = h * w
        y = [auto_layer_norm(s[:, s.shape[1] - n :], ln[0], ln[1], LN_EPS) for s in hidden]
        y = mx.concatenate(y, axis=-1).astype(self.dtype)
        return (y @ self.p["wy"]).astype(mx.float32) + self.table(h, w)[2]

    def sample(self, cond: mx.array, h: int, w: int) -> mx.array:
        """Point tokens `[B, N, 768]` float32 from the token constant (`net.sample`)."""
        cos, sin, _ = self.table(h, w)
        z = None
        for s, (step, one_minus_t) in enumerate(self.sched):
            x = cond if z is None else cond + (z.astype(self.dtype) @ self.p["wp"]).astype(mx.float32)
            x = x.astype(self.dtype)
            for blk in self.blocks[s]:
                x = self.block(blk, x, cos, sin, self.cfg.heads)
            out = (_rms(x, None) @ self.final[s][0] + self.final[s][1]).astype(mx.float32)
            z = step * (out / one_minus_t) if z is None else z + step * ((out - z) / one_minus_t)
            mx.eval(z)
        if z is None:
            msg = "no sampling steps"
            raise ValueError(msg)
        return z


def unpatchify(z: mx.array, h: int, w: int) -> mx.array:
    """Point tokens `[B, h * w, (p, q, c)]` -> points `[B, h * 16, w * 16, 3]`."""
    b = z.shape[0]
    return z.reshape(b, h, w, PATCH, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(b, h * PATCH, w * PATCH, 3)
