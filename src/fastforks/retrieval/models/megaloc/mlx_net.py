"""MegaLoc on Apple MLX (`device="mlx"`): the DINOv2 ViT-B/14 and the optimal-transport aggregator in MLX operations.

The maths of `model.py`: the final-normed patch tokens go through the cluster-feature and score MLPs (1x1 convolutions
as GEMMs), three Sinkhorn iterations onto 64 clusters plus a dustbin, the per-cluster feature sums and the cls token's
MLP, two L2 normalisations and the linear layer. The GEMMs run in the weights' dtype; the Sinkhorn assignment, the
cluster sums and the normalisations in float32 (as the torch fp16 runner).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import converted, mx, to_mx
from fastforks.retrieval._mlx import FP32, Trunk, prepare_trunk, to_host

if TYPE_CHECKING:
    import torch

    from fastforks.retrieval._runner import Context

LAYOUT = "megaloc-v1"
ITERS = 3  # Sinkhorn iterations (upstream `get_matching_probs(p, dust_bin, 3)`)
MLPS = {"token": ("token_features", 0, 2), "cluster": ("cluster_features", 0, 3), "score": ("score", 0, 3)}


def prepare(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:
    """Checkpoint tensors (`backbone.*`, `aggregator.*`) -> the float32 arrays of this layout."""
    out = prepare_trunk(state, "backbone.")

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def get(k: str) -> np.ndarray:
        return state[f"aggregator.{k}"].double().numpy()

    for name, (seq, first, last) in MLPS.items():
        for tag, i in (("1", first), ("2", last)):  # linear layers `[in, out]` (1x1 convolutions flattened)
            w = get(f"agg.{seq}.{i}.weight")
            put(f"{name}.w{tag}", w.reshape(w.shape[0], -1).T)
            put(f"{name}.b{tag}", get(f"agg.{seq}.{i}.bias"))
    put("dust_bin", get("agg.dust_bin").reshape(()))
    put("linear.weight", get("linear.weight").T)
    put("linear.bias", get("linear.bias"))
    return out


def sinkhorn(s: mx.array, dust: mx.array) -> mx.array:
    """`get_matching_probs(s, dust, 3).exp()` without the dustbin row: scores `[B, K, N]` -> `[B, K, N]` (float32)."""
    b, k, n = s.shape
    s = mx.concatenate([s, mx.broadcast_to(dust.reshape(1, 1, 1), (b, 1, n))], axis=1)  # [B, K + 1, N]
    norm = -math.log(n + k)
    log_a = mx.full((k + 1,), norm, dtype=mx.float32)
    log_a = mx.concatenate([log_a[:-1], log_a[-1:] + math.log(n - k)])[None]  # [1, K + 1]
    log_b = mx.full((1, n), norm, dtype=mx.float32)
    u, v = mx.zeros_like(log_a), mx.zeros_like(log_b)
    for _ in range(ITERS):
        u = log_a - mx.logsumexp(s + v[:, None, :], axis=2)
        v = log_b - mx.logsumexp(s + u[:, :, None], axis=1)
    return mx.exp(s + u[:, :, None] + v[:, None, :] - norm)[:, :-1]


def _l2(x: mx.array, axis: int) -> mx.array:
    return x * mx.rsqrt(mx.maximum(mx.sum(x * x, axis=axis, keepdims=True), 1e-24))


class Engine:
    """The loaded network: the DINOv2 trunk and the aggregator's converted weights."""

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights."""
        p = converted(ctx, LAYOUT, lambda: prepare(ctx.state_dict()), dtype=ctx.dtype, fp32=(*FP32, "dust_bin"))
        self.trunk = Trunk(p, ctx.dtype)
        self.p = p
        mx.eval(self.p)

    def _mlp(self, name: str, x: mx.array) -> mx.array:
        p = self.p
        h = mx.maximum(mx.addmm(p[f"{name}.b1"], x, p[f"{name}.w1"]), 0)
        return mx.addmm(p[f"{name}.b2"], h, p[f"{name}.w2"])

    def forward(self, x: mx.array) -> mx.array:
        """Normalised `[B, 3, H, W]` -> L2-normalised descriptors `[B, dim]` (float32)."""
        p = self.p
        t = self.trunk.tokens(x, norm=True)
        tok, cls = t[:, 1:], t[:, 0]
        f = self._mlp("cluster", tok).astype(mx.float32)  # [B, N, D]
        s = self._mlp("score", tok).astype(mx.float32).transpose(0, 2, 1)  # [B, K, N]
        g = _l2(self._mlp("token", cls).astype(mx.float32), -1)
        q = sinkhorn(s, p["dust_bin"].astype(mx.float32))
        c = _l2(f.transpose(0, 2, 1) @ q.transpose(0, 2, 1), 1).reshape(x.shape[0], -1)  # [B, D, K] over D, flat
        v = _l2(mx.concatenate([g, c], axis=-1), -1).astype(p["linear.weight"].dtype)
        return _l2(mx.addmm(p["linear.bias"], v, p["linear.weight"]).astype(mx.float32), -1)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Normalised `[B, 3, H, W]` CPU tensor -> float32 descriptors `[B, dim]`."""
        return to_host(self.forward(to_mx(image)))
