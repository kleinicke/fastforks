"""LoopMap on Apple MLX, written in `mlx.core` operations: `MlxLoopMap(sd, dtype)(images, max_steps, cutoff)`.

LoopMap is VGGT-Omega's trunk, aggregator, camera head and DPT head (`vggt_omega.mlx_net` supplies the blocks, the host
tables and the heads) around a loop over the aggregator:

- the DINOv3 ViT-L/16 trunk runs once on every view; its final norm on the patch tokens and the camera and register
  tokens in front of them are `x_0` (`[S, 17 + N, C]`, float32);
- pass 1 feeds `x_0` to the 24 frame / inter-frame block pairs, every later pass `token_fusion([x_0 || z])`, `z` the
  previous pass's final inter-frame output (all tokens). The fusion is two float32 matmuls: `x_0 W_a + b` is the same
  in every pass and computed once;
- the stopping rule (float32, a host decision per pass): the signal of a pass is the camera tokens' mean plus the patch
  tokens' mean (register tokens left out) of each token's RMSE over its channels of `z_k - z_{k-1}`; the loop ends at
  the first pass whose signal is below the cutoff for `PATIENCE` transitions in a row (from pass 2 on), else after
  `max_steps` passes. A cutoff of 0 never fires;
- only that last pass is decoded: the camera head (float32 weights, as torch runs it outside the autocast) on its
  camera and register tokens, the dense head on its four cached layers; its prediction is depth only (the checkpoint's
  confidence convolution is not used), `exp` of the logits.

The caller resizes the views to the network size (multiples of 16).
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.multiview.models.vggt_omega import mlx_net as vo
from fastforks.multiview.models.vggt_omega.mlx_net import LAYERS, REGISTER_BLOCKS, SHUFFLE, SPECIAL, STORAGE
from fastforks.shared import mlx_flow as mf
from fastforks.shared.cspnext.mlx_net import steps

from .params import PATIENCE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = ["LAYOUT", "SOURCES", "MlxLoopMap"]

LAYOUT = "loopmap-mlx-1"
SOURCES = (*vo.SOURCES, Path(__file__))

DEPTH = vo.DEPTH
FRAMES = 1  # views per dense-head chunk


class _Dense(vo._Dense):  # noqa: SLF001 - the sibling family's network piece
    """VGGT-Omega's dense head with the depth channels only (the checkpoint's confidence convolution is dropped)."""

    def __init__(self, sd: Mapping[str, Any], dt: mx.Dtype) -> None:
        """Convert `dense_head.*`."""
        super().__init__(sd, dt)
        n = SHUFFLE * SHUFFLE  # `proj`'s columns come first in the concatenated final convolution
        self.w3 = mx.contiguous(self.w3[:, :n])
        self.b3 = mx.contiguous(self.b3[:n])

    def _tail(self, x: mx.array, xp: mx.array, yp: mx.array) -> mx.array:
        """The features -> position embedding, prediction conv, shuffle, `exp`: the depth `[S, H, W, 1]` (float32)."""
        x = vo._add_pos(x, xp, yp).astype(mx.float32)  # noqa: SLF001
        n, h, w, k = x.shape
        y = mx.addmm(self.b3, x.reshape(-1, k), self.w3).reshape(n, h, w, SHUFFLE, SHUFFLE)
        y = mx.exp(y).transpose(0, 1, 3, 2, 4)  # [n, h, i, w, j]: row `h SHUFFLE + i`, column `w SHUFFLE + j`
        return y.reshape(n, h * SHUFFLE, w * SHUFFLE, 1)


class _Aggregator(vo._Aggregator):  # noqa: SLF001
    """The block pairs; the heads' layers are left lazy (only the pass the rule picks is decoded)."""

    def __call__(  # ty: ignore[invalid-method-override] - returns the final tokens too
        self, t: mx.array, rope: tuple[mx.array, mx.array], post: Callable[[mx.array], mx.array]
    ) -> tuple[list[mx.array], mx.array, mx.array]:
        """Tokens `[S, P, C]` -> the heads' inputs, the camera tokens and the next latent state.

        The inputs: `post` of the four layers' patch tokens; the camera and register tokens `[S, 17, 2 C]` of the last
        layer (both unevaluated); the final inter-frame tokens (the next latent state).
        """
        s, p, c = t.shape
        out: list[mx.array] = []
        special, prev = None, None
        for i, (wf, wi) in enumerate(zip(self.frame, self.inter, strict=True)):
            fr = self.rope(t, wf, *rope)
            mx.async_eval(fr)
            if prev is not None:
                mx.eval(prev)
            if i in REGISTER_BLOCKS:  # the camera and register tokens of all views attend to each other
                sp = self.plain(fr[:, :SPECIAL].reshape(1, s * SPECIAL, c), wi).reshape(s, SPECIAL, c)
                t = mx.concatenate([sp, fr[:, SPECIAL:]], axis=1)
            else:
                t = self.plain(fr.reshape(1, s * p, c), wi).reshape(s, p, c)
            mx.async_eval(t)
            mx.eval(fr)
            prev = t
            if i in LAYERS:
                cat = mx.concatenate([fr, t], axis=-1)
                out.append(post(cat[:, SPECIAL:]))
                special = cat[:, :SPECIAL]
        assert special is not None  # noqa: S101 - the layers are not empty
        return out, special, t


class MlxLoopMap(vo.MlxVggtOmega):
    """LoopMap from the state dict `sd` in `dtype` (the name); `__call__`: the views of one scene."""

    agg: _Aggregator

    def __init__(self, sd: Mapping[str, Any], dtype: str) -> None:
        """Convert the weights (through the conversion cache, `mlx_port.recorded`)."""
        dt = self.dtype = mf.DTYPES[dtype]
        f32 = mx.float32
        p = "image_encoder.patch_embed"
        c = int(sd[f"{p}.cls_token"].shape[-1])

        def take(k: str) -> np.ndarray:
            return mf.np32(sd[k])

        self.patch_w = mf.put(
            (vo.PATCH * vo.PATCH * 3, c),
            dt,
            lambda: take(f"{p}.patch_embed.proj.weight").transpose(2, 3, 1, 0).reshape(-1, c),
        )
        self.patch_b = mf.put((c,), dt, lambda: take(f"{p}.patch_embed.proj.bias"))
        self.lead = mf.put(
            (1 + STORAGE, c), dt, lambda: np.concatenate([take(f"{p}.cls_token")[0], take(f"{p}.storage_tokens")[0]])
        )
        self.norm_w = mf.put((c,), dt, lambda: take(f"{p}.norm.weight"))
        self.norm_b = mf.put((c,), dt, lambda: take(f"{p}.norm.bias"))
        self.special = mf.put(  # row 0: the first view's camera and register tokens, row 1: every other view's
            (2, SPECIAL, c), dt, lambda: np.concatenate([take("camera_token")[0], take("register_token")[0]], axis=1)
        )
        self.periods = {
            "trunk": mf.put((16,), f32, lambda: take(f"{p}.rope_embed.periods")),
            "aggregator": mf.put((16,), f32, lambda: take("aggregator.rope_embed.periods")),
        }
        self.trunk = vo._Blocks(vo._chain(sd, f"{p}.blocks", DEPTH, dt), DEPTH)  # noqa: SLF001
        self.agg = _Aggregator(sd, dt)
        self.camera = vo._Camera(sd, f32)  # noqa: SLF001 - float32 weights: torch runs the heads outside the autocast
        self.dense = _Dense(sd, dt)
        # `token_fusion([x_0 || z])` as `x_0 W_a + b + z W_b` (float32)
        self.fuse_a = mf.put((c, c), f32, lambda: take("token_fusion.weight")[:, :c].T)
        self.fuse_b = mf.put((c, c), f32, lambda: take("token_fusion.weight")[:, c:].T)
        self.fuse_bias = mf.put((c,), f32, lambda: take("token_fusion.bias"))
        self.mean = mx.array(vo.MEAN, f32).reshape(1, 3, 1, 1)
        self.std = mx.array(vo.STD, f32).reshape(1, 3, 1, 1)
        self._tables: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self.steps = 0  # the passes the last call ran

    @staticmethod
    def _signal(prev: mx.array, cur: mx.array) -> float:
        """The stopping signal of one transition: the camera tokens' mean RMSE plus the patch tokens' (float32)."""
        d = cur - prev
        rmse = mx.sqrt(mx.mean(d * d, axis=-1))  # [S, P]: per token over its channels
        sig = mx.mean(rmse[:, 0]) + mx.mean(rmse[:, SPECIAL:])
        return float(sig.item())

    def _loop(self, images: mx.array, max_steps: int, cutoff: float) -> dict[str, mx.array]:
        s, _, h, w = images.shape
        h0, w0 = h // vo.PATCH, w // vo.PATCH
        t = self.trunk(self._embed(images), self._rope("trunk", h0, w0, 1 + STORAGE))
        x0 = self._tokens(t)
        del t
        base = mx.addmm(self.fuse_bias, x0, self.fuse_a)
        mx.eval(base)
        rope = self._rope("aggregator", h0, w0, SPECIAL)
        z, hits, hs, special, step = None, 0, [], None, 0
        for step in range(1, max_steps + 1):
            tokens = x0 if z is None else mx.addmm(base, z, self.fuse_b)
            hs, special, nxt = self.agg(tokens, rope, self.dense.norm)
            stop = step == max_steps
            if z is not None and cutoff > 0:
                hits = hits + 1 if np.float32(self._signal(z, nxt)) < np.float32(cutoff) else 0
                stop = stop or hits >= PATIENCE
            z = nxt
            if stop:
                break
            mx.eval(z)
            hs, special = [], None  # not this pass: the lazy layers are dropped unevaluated
        self.steps = step
        del z, x0, base
        pose = self.camera(special)
        mx.eval(pose)
        pos = [self._pos(d, h0, w0) for d in self.dense.dims]
        full = self._pos(self.dense.fused, SHUFFLE * h0, SHUFFLE * w0)
        parts = [self.dense([x[c0 : c0 + FRAMES] for x in hs], pos, full) for c0 in range(0, s, FRAMES)]
        del hs
        out = {"pose_enc": pose, "depth": mx.concatenate(parts) if len(parts) > 1 else parts[0]}
        mx.eval(out)
        return out

    def __call__(self, images: mx.array, max_steps: int, cutoff: float) -> dict[str, mx.array]:  # ty: ignore[invalid-method-override]
        """Views `[S, 3, H, W]` float32 in `[0, 1]` (H, W multiples of 16) -> the endpoint of the loop, evaluated.

        `pose_enc` `[S, 9]` and `depth` `[S, H, W, 1]`; `steps` is the number of passes the rule chose.
        """
        mf.options(half_wino_f32=self.dtype == mx.float16)
        return steps(self._loop, images, max_steps, cutoff)
