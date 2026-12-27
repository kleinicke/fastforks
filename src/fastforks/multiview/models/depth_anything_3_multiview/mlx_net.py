"""Depth Anything 3 on several views in Apple MLX: the depth family's network with attention over all views.

The encoder blocks, the DualDPT head and their tables are `depth/models/depth_anything_3/mlx_net`'s. Here a global block
sees the tokens of every view, the reference view moves to the front one block before the first of them, and the
camera decoder also gives translation and rotation. The blocks run uncompiled with at most two in flight, the head on
`HEAD_VIEWS` views at a time: 8 views never hold all activations at once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx, sized_compile
from fastforks._core.np_checkpoint import np32
from fastforks.depth.models.depth_anything_3 import mlx_net as single
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_vit import block, patches

if TYPE_CHECKING:
    from fastforks.depth.models.depth_anything_3.params import _Config

__all__ = ["LAYOUT", "Views", "fp32", "prepare"]

LAYOUT = "views-v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
HEAD_VIEWS = 4  # fixed: views decoded at once, as the torch runner
SELECT_VIEWS = 3  # fixed: upstream THRESH_FOR_REF_SELECTION
fp32 = single.fp32


def prepare(state: dict[str, Any], cfg: _Config) -> dict[str, mx.array]:
    """Checkpoint tensors by the torch network's names (emptied) -> the float32 arrays of `Views`, as `main.<name>`."""
    out: dict[str, mx.array] = {}
    source = np32(state["main.backbone.pretrained.camera_token"][0, 1])
    for dst, src in (("t", "fc_t"), ("q", "fc_qvec")):
        out[f"main.cam.{dst}.weight"] = mx.array(np.ascontiguousarray(np32(state.pop(f"main.cam_dec.{src}.weight")).T))
        out[f"main.cam.{dst}.bias"] = mx.array(np32(state.pop(f"main.cam_dec.{src}.bias")))
    out |= single.prepare(state, {"main": cfg})
    out["main.camera_source"] = mx.array(np.ascontiguousarray(source))
    return out


def reference_view(tokens: np.ndarray) -> int:
    """Upstream `select_reference_view` ("saddle_balanced") of the class tokens `[V, C]` (float32)."""
    length = np.sqrt((tokens * tokens).sum(-1, keepdims=True))
    unit = tokens / length
    views = len(tokens)
    similar = (unit @ unit.T - np.eye(views, dtype=np.float32)).sum(-1) / (views - 1)
    score = np.zeros(views, np.float32)
    for metric in (similar, length[:, 0], unit.var(-1, ddof=1)):
        low = metric.min()
        score += np.abs((metric - low) / (metric.max() - low + np.float32(1e-8)) - np.float32(0.5))
    return int(np.argmin(score))


class Views(single.Branch):
    """The any-view network on all views of a scene."""

    def __init__(self, p32: dict[str, mx.array], cfg: _Config, dtype: str) -> None:
        """Cast the float32 parameters (`p32`, emptied) to the run dtype."""
        super().__init__(p32, cfg, dtype)

        def head(pos: list[mx.array], *feats: mx.array) -> tuple[mx.array, mx.array]:
            h0, w0 = pos[0].shape[1:3]
            logits = single._head(self.p, list(feats), h0, w0, pos[:4], pos[4])  # noqa: SLF001 - the depth family's
            return mx.exp(logits[..., 0]), mx.exp(logits[..., 1]) + 1

        self.head = sized_compile(head)

    def _tokens(self, x: mx.array, table: mx.array, rope: tuple[mx.array, ...]) -> tuple[list[mx.array], mx.array]:
        """`single._tokens` over `[V, 3, h, w]`: the head's tokens per layer and the last camera tokens `[V, 2 C]`."""
        p, cfg = self.p, self.cfg
        heads = single.HEADS[cfg.vit]
        local = rope[:2]
        views = len(x)
        glob = tuple(mx.tile(r, (views, 1)) for r in rope[2:])
        t = patches(x.astype(table.dtype), single.PATCH) @ p["patch.weight"] + table[1:]
        t = mx.concatenate([mx.broadcast_to(table[:1], (views, 1, t.shape[2])), t], axis=1)
        n, c = t.shape[1:]
        last, prev, back = t, None, None
        outs, cam = [], t
        for i in range(1 + max(cfg.layers)):
            if i == cfg.alt - 1 and views >= SELECT_VIEWS:
                first = reference_view(np.array(t[:, 0].astype(mx.float32)))
                order = [first, *(v for v in range(views) if v != first)]
                if first:
                    t = t[mx.array(order)]
                    back = mx.array(np.argsort(order))
            if i == cfg.alt:
                source = mx.broadcast_to(p["camera_source"].reshape(1, 1, c), (views - 1, 1, c))
                camera = mx.concatenate([p["camera"].reshape(1, 1, c), source])
                t = mx.concatenate([camera, t[:, 1:]], axis=1)
            if i >= cfg.alt and i % 2 == 1:  # a global block
                t = block(p, i, t.reshape(1, views * n, c), heads, single.EPS, glob, fused=True).reshape(views, n, c)
            else:
                t = last = block(p, i, t, heads, single.EPS, None if i < cfg.alt else local, fused=True)
            mx.async_eval(t)
            if prev is not None:
                mx.eval(prev)
            prev = t
            if i in cfg.layers:
                a, b = (last, t) if back is None else (last[back], t[back])
                normed = auto_layer_norm(b[:, 1:], p["norm.weight"], p["norm.bias"], single.NORM_EPS)
                outs.append(mx.concatenate([a[:, 1:], normed], axis=-1))
                cam = mx.concatenate([a[:, 0], b[:, 0]], axis=-1)
                mx.async_eval(outs[-1], cam)
        return outs, cam

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Normalised `[V, 3, h, w]` -> float32 depth and confidence `[V, h, w]` and pose encodings `[V, 9]`."""
        tables = self.tables(x.shape[2] // single.PATCH, x.shape[3] // single.PATCH)
        outs, cam = self._tokens(x, tables[0], tables[1:5])
        c = cam.astype(mx.float32)
        for k in ("cam.fc0", "cam.fc1"):
            c = mx.maximum(mx.addmm(self.p[k + ".bias"], c, self.p[k + ".weight"]), 0)
        t, q, fov = (mx.addmm(self.p[f"cam.{k}.bias"], c, self.p[f"cam.{k}.weight"]) for k in ("t", "q", "fov"))
        pose = mx.concatenate([t, q, mx.maximum(fov, 0)], axis=-1)
        mx.eval(pose, *outs)
        maps = []
        for i in range(0, len(x), HEAD_VIEWS):
            maps.append(self.head(list(tables[5:]), *(f[i : i + HEAD_VIEWS] for f in outs)))
            mx.eval(maps[-1])
        depth, conf = (mx.concatenate(list(m)) for m in zip(*maps, strict=True))
        return depth, conf, pose
