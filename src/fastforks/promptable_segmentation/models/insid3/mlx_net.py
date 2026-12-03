"""INSID3's network on Apple MLX, hand-written: the DINOv3 backbone's patch features, unit length.

The backbone is `fastforks.features` DINOv3 on its MLX engine (`features.models.dinov3.mlx_net`: blocks of
`shared.mlx_vit`, RoPE tables per grid size, the fp16 stream scale): this module adds what the runner's `embed` did
around it, all in MLX and torch-free until the features cross to the host matching:

- the resize to `image_size` x `image_size` (antialiased bilinear, `shared.mlx_resize`) and the ImageNet
  normalisation (`[io]` of the backbone's card), in float32;
- the last layer's patch tokens (after the final LayerNorm, the cls and register tokens dropped) as `[B, C, h, w]`,
  normalised to unit length over the channels in float32.

The positional subspace (`positional_projector`) is a property of the backbone alone: the projector `I - U U^T` off the
top `svd_components` left singular vectors of the float32 features of a black image. It is computed once, from the
float32 engine, in NumPy, and kept in the conversion cache (float32 in both run dtypes: its trailing singular vectors
are nearly degenerate, fp16 features of the black image rotate them). The clustering and the matching stay on the host
(`model.py`): data-dependent float64 work on a few thousand rows, not a network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx, to_mx, to_torch
from fastforks.features.models.dinov3 import mlx_net as dino
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_resize, mlx_vit

if TYPE_CHECKING:
    import torch

LAYOUT = "insid3-v1"  # version of the cached arrays' layout (the positional projector); size and rank are added
PATCH = dino.PATCH  # fixed: DINOv3's patch size
PREFIX = 1 + dino.REGISTERS  # fixed: cls + 4 register tokens in front of the patch grid
EPS = 1e-12  # fixed: `F.normalize`'s floor


def unit_features(tokens: mx.array, grid: tuple[int, int]) -> mx.array:
    """Last-layer tokens `[B, PREFIX + h * w, C]` -> the patch features `[B, C, h, w]` float32, unit length over C."""
    f = tokens[:, PREFIX:].astype(mx.float32)
    f = f / mx.maximum(mx.sqrt(mx.sum(f * f, axis=-1, keepdims=True)), EPS)
    return f.transpose(0, 2, 1).reshape(f.shape[0], f.shape[2], *grid)


class MlxInsid3:
    """The backbone's patch features of images `[B, 3, H, W]` in `[0, 1]` (the DINOv3 MLX `engine`, run dtype)."""

    def __init__(
        self,
        engine: dino.Engine,
        size: tuple[int, int],
        norm: tuple[tuple[float, ...], tuple[float, ...]],
        interpolation: str,
    ) -> None:
        """`engine`: the loaded `features` DINOv3 MLX engine; `size`: the square network input."""
        self.engine = engine
        self.size = size
        self.mean, self.std = norm
        self.interpolation = interpolation
        cfg = engine.cfg
        self.steps = mlx_vit.Stepped(engine.p, cfg.num_layers, cfg.num_heads, cfg.eps / engine.scale**2, fused=True)

    def _input(self, x: mx.array) -> mx.array:
        """`[B, 3, H, W]` float32 in `[0, 1]` -> resized (as the features API) and normalised."""
        if tuple(x.shape[-2:]) != self.size:
            x = mlx_resize.antialias(x, self.size, self.interpolation)  # ty: ignore[invalid-argument-type]
        mean, std = (mx.array(np.asarray(v, np.float32)).reshape(1, 3, 1, 1) for v in (self.mean, self.std))
        return (x - mean) / std

    def features(self, x: mx.array) -> mx.array:
        """Normalised `[B, 3, h, w]` at the network size -> unit patch features `[B, C, gh, gw]` float32."""
        eng = self.engine
        grid = (x.shape[2] // PATCH, x.shape[3] // PATCH)
        return unit_features(self._tokens(x, eng.rope(*grid)), grid)

    def _tokens(self, x: mx.array, rope: tuple[mx.array, mx.array]) -> mx.array:
        """`dino.forward`'s last-layer tokens, each block evaluated before the next is queued.

        At 4096 tokens a block alone holds ~150 MB of temporaries (qkv, the rotated q and k, the MLP's hidden), and
        the shared forward keeps two blocks in flight (`mlx_vit.blocks(bounded=True)`: 349 MB of transients, float16);
        one at a time costs the GPU the next block's graph build (+3.5% of 1.02 s) and halves the peak (168 MB); the
        compiled block (`mlx_vit.Stepped`'s) fuses the RoPE's temporaries away (a further 152 -> 136 MB per block).
        """
        eng = self.engine
        p, cfg = eng.p, eng.cfg
        eps = cfg.eps / eng.scale**2
        prefix = p["prefix"]
        t = mlx_vit.patches(x.astype(prefix.dtype), PATCH) @ p["patch.weight"] + p["patch.bias"]
        t = mx.concatenate([mx.broadcast_to(prefix, (x.shape[0], *prefix.shape)), t], axis=1)
        for w in self.steps.weights:
            t = self.steps.fn(t, w, *rope)
            mx.eval(t)
        return auto_layer_norm(t, p["norm.weight"], p["norm.bias"], eps).astype(mx.float32)

    def embed(self, image: torch.Tensor) -> torch.Tensor:
        """`[B, 3, H, W]` in `[0, 1]` -> the unit patch features `[B, C, h, w]` (float32 CPU tensor)."""
        return to_torch(self.features(self._input(to_mx(image.float()))))


def positional_projector(model: MlxInsid3, components: int) -> np.ndarray:
    """`I - U U^T` `[C, C]` float32 of the top `components` singular vectors of a black image's centred features.

    `model` must run in float32 (upstream builds the subspace outside its autocast).
    """
    black = model._input(mx.zeros((1, 3, *model.size), mx.float32))  # noqa: SLF001
    f = model.features(black)
    e = np.array(f.reshape(f.shape[1], -1))  # [C, N]
    z = e - e.mean(1, keepdims=True)
    u = np.linalg.svd(z, full_matrices=False)[0][:, :components]
    return np.ascontiguousarray(np.eye(u.shape[0], dtype=np.float32) - u @ u.T, dtype=np.float32)
