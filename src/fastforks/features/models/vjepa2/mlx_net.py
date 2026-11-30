"""V-JEPA 2 video encoder on Apple MLX (`device="mlx"`): ViT-L / ViT-g, blocks of `fastforks.shared.mlx_vit`.

The maths of `model._Encoder` / `model._block`, hand-written. Prepared once, at conversion (stored float32, cast to the
run dtype by the cache):
- q / k / v projections packed into one `[C, 3 C]` matmul. The channels of q and k are permuted inside every head,
  evens then odds: V-JEPA 2 rotates adjacent channel pairs, and with the pairs split into two halves the shared
  half-split `mlx_vit.rotate` is the same rotation (the dot products of q and k do not depend on a channel order both
  share). The rotary tables get the same permutation.
- the Conv3d patch embedding (kernel = stride `(2, 16, 16)`) as one matmul on `(c, t, y, x)`-flattened patches.

Per token grid (cached): the 3D rotary tables, float32 as the torch runner's, built with NumPy.

The call takes a clip `[B, T, 3, h, w]` (or an image `[B, 3, h, w]`, repeated to one tubelet) and returns float32
`(last_hidden_state [B, N, C], *hidden states at layers)`; tokens are frame-major, then row-major.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import converted, mx, to_mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_vit import blocks, depth_of

if TYPE_CHECKING:
    import torch

    from fastforks.features._runner import Context

LAYOUT = "v1"  # version of `prepare`'s parameter layout (part of the conversion cache's file name)
PATCH, TUBELET, THETA, EPS = 16, 2, 10000.0, 1e-6
TABLES = 8  # rotary tables kept (one per token grid, least recently used dropped)


def _pairs(dim: int) -> np.ndarray:
    """Channel order evens then odds: interleaved rotation pairs -> two halves."""
    return np.concatenate([np.arange(0, dim, 2), np.arange(1, dim, 2)])


def prepare(state: dict[str, torch.Tensor], heads: int) -> dict[str, mx.array]:
    """The fused `model._fuse` state (torch tensors) -> the float32 arrays the forward uses. Empties `state`."""
    out: dict[str, mx.array] = {}

    def take(k: str) -> np.ndarray:
        return state.pop(k).double().numpy()

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    put("patch.weight", take("patch.weight").T)
    put("patch.bias", take("patch.bias"))
    put("norm.weight", take("norm.weight"))
    put("norm.bias", take("norm.bias"))
    depth = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    for i in range(depth):
        b = f"blocks.{i}."
        w, bias = take(f"{b}qkv.weight"), take(f"{b}qkv.bias")
        c = w.shape[1]
        perm = _pairs(c // heads)
        order = np.arange(3 * c).reshape(3, heads, -1)  # rows of q, k, v by head
        order[:2] = order[:2][:, :, perm]  # q and k: the pair order inside each head
        put(f"{b}qkv.weight", w[order.reshape(-1)].T)
        put(f"{b}qkv.bias", bias[order.reshape(-1)])
        for n in ("proj", "fc1", "fc2"):
            put(f"{b}{n}.weight", take(f"{b}{n}.weight").T)
            put(f"{b}{n}.bias", take(f"{b}{n}.bias"))
        for n in ("norm1", "norm2"):
            put(f"{b}{n}.weight", take(f"{b}{n}.weight"))
            put(f"{b}{n}.bias", take(f"{b}{n}.bias"))
    return out


def rope(gt: int, gh: int, gw: int, dim: int) -> tuple[mx.array, mx.array]:
    """`(cos, sin)` `[N, dim]` float32 of the 3D rotary embedding (HF layout), channels in `_pairs` order."""
    d = 2 * ((dim // 3) // 2)
    omega = 1.0 / THETA ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in (gt, gh, gw)), indexing="ij"), -1).reshape(-1, 3)
    freq = grid[:, :, None] * omega  # [N, 3, d / 2]
    cos = np.tile(np.cos(freq), (1, 1, 2)).reshape(len(grid), -1)  # each axis repeats its frequencies as a block
    sin = np.tile(np.sin(freq), (1, 1, 2)).reshape(len(grid), -1)
    pad = dim - 3 * d  # channels past the three axes are not rotated
    cos = np.concatenate([cos, np.ones((len(grid), pad))], 1)[:, _pairs(dim)]
    sin = np.concatenate([sin, np.zeros((len(grid), pad))], 1)[:, _pairs(dim)]
    return mx.array(cos.astype(np.float32)), mx.array(sin.astype(np.float32))


def forward(  # noqa: PLR0913, PLR0917 - the network's pieces
    p: dict[str, mx.array], heads: int, layers: tuple[int, ...], x: mx.array, cos: mx.array, sin: mx.array
) -> tuple[mx.array, ...]:
    """Normalised clip `[B, T, 3, h, w]` -> float32 `(last_hidden_state, *hidden states at layers)`."""
    b, t, _, h, w = x.shape
    gt, gh, gw = t // TUBELET, h // PATCH, w // PATCH
    x = x.astype(p["patch.weight"].dtype).reshape(b, gt, TUBELET, 3, gh, PATCH, gw, PATCH)
    x = x.transpose(0, 1, 4, 6, 3, 2, 5, 7).reshape(b, gt * gh * gw, -1)
    tok = mx.addmm(p["patch.bias"], x, p["patch.weight"]).astype(mx.float32)  # the residual stream stays float32
    tok, hs = blocks(p, depth_of(p), heads, EPS, tok, layers, (cos, sin), bounded=True)
    last = auto_layer_norm(tok, p["norm.weight"], p["norm.bias"], EPS)
    return (last.astype(mx.float32), *(s.astype(mx.float32) for s in hs))


class Engine:
    """The MLX network of one loaded model: converted weights, rotary tables and the forward (block by block)."""

    def __init__(self, ctx: Context) -> None:
        """Convert (or read the cached) weights for `ctx`."""
        from . import model  # noqa: PLC0415 - the key fusion of the torch runner

        prm = ctx.params
        self.heads, self.dim = prm.heads, prm.hidden // prm.heads

        def build() -> dict[str, mx.array]:
            return prepare(model._fuse(ctx.state_dict(), prm.depth), prm.heads)  # noqa: SLF001

        self.p = converted(ctx, LAYOUT, build, dtype=ctx.dtype)
        self.tables: OrderedDict[tuple[int, int, int], tuple[mx.array, mx.array]] = OrderedDict()

    def rope(self, grid: tuple[int, int, int]) -> tuple[mx.array, mx.array]:
        """`(cos, sin)` for a `(T / 2, h, w)` token grid (float32)."""
        if grid not in self.tables:
            cs = rope(*grid, self.dim)
            mx.eval(*cs)
            self.tables[grid] = cs
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(grid)
        return self.tables[grid]

    def __call__(self, x: torch.Tensor, layers: tuple[int, ...]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Normalised `[B, T, 3, h, w]` (or `[B, 3, h, w]`) CPU tensor -> float32 CPU `(last_hidden_state, hs)`."""
        import torch  # noqa: PLC0415 - the retrieval API of this family is torch-typed

        if x.ndim == 4:  # noqa: PLR2004
            x = x.unsqueeze(1).expand(-1, TUBELET, -1, -1, -1)
        t, h, w = x.shape[1], x.shape[3], x.shape[4]
        cos, sin = self.rope((t // TUBELET, h // PATCH, w // PATCH))
        out = forward(self.p, self.heads, tuple(layers), to_mx(x.contiguous()), cos, sin)
        mx.eval(*out)
        last, *hs = (torch.from_numpy(np.array(a)) for a in out)
        return last, hs
