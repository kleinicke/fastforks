"""PointDiT on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import registry
from fastforks._core.model import load_variant
from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner
from fastforks.features._api import TASK, FeaturesModel

from .params import CONFIGS, PATCH, Params, encoder_layers, network_size

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv3 MLX engine and the hand-written DiT (`mlx_net`), NumPy in and out."""

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    cache_mb = 128  # the default: 256 / 512 end to end changed warm by under 2 % and raised the peak

    def __init__(self, ctx: Context) -> None:
        """Load the DINOv3 MLX engine and convert (or read the cached) DiT."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, mx, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p = ctx.params
        self.cfg = CONFIGS[p.arch]
        self.layers = encoder_layers(self.cfg)
        card, variant = registry.resolve(TASK, p.encoder)
        # the features variant's own weight file (the same bytes as this variant's first): its conversion is cached
        self.encoder = load_variant(TASK, card, variant, FeaturesModel, mode="portable", device="mlx", dtype=ctx.dtype)
        cfg, steps = self.cfg, p.steps

        def build() -> dict[str, Any]:
            sd = ctx.state_arrays(1, key="model_ema1", strip="net.")
            folded = mlx_net.prepare({k: np.asarray(v, np.float32) for k, v in sd.items()}, cfg, steps)
            return {k: mx.array(v) for k, v in folded.items()}

        p32 = converted(ctx, f"{mlx_net.LAYOUT}-s{steps}", build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        self.engine = mlx_net.Engine(p32, cfg, steps, ctx.dtype)
        self.dino = self.encoder._runner.engine  # noqa: SLF001  # ty: ignore[unresolved-attribute] - the features MLX runner's
        self.ln = (self.dino.p["norm.weight"].astype(mx.float32), self.dino.p["norm.bias"].astype(mx.float32))
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"pointdit: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).reshape(1, 3, 1, 1) for v in norm)
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, _intrinsics: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Affine-invariant point map and its z of a `[B, 3, H, W]` float32 batch in `[0, 1]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.features.models.dinov3 import mlx_net as dino_net  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        size = image.shape[-2:]
        nh, nw = network_size(*size, self.ctx.params.tokens)
        x = mlx_net.resize_input(mx.array(image), (nh, nw))
        x = (x - mx.array(self.norm[0])) / mx.array(self.norm[1])
        eng = self.dino
        h, w = nh // PATCH, nw // PATCH
        cos, sin = eng.rope(h, w)
        _, *hs = dino_net.forward(eng.p, eng.cfg, self.layers, eng.scale, x, cos, sin)
        z = self.engine.sample(self.engine.condition(hs, self.ln, h, w), h, w)
        pts = mlx_net.unpatchify(z, h, w)
        mx.eval(pts)
        out = np.asarray(pts)
        if (nh, nw) != tuple(size):  # nearest, torch's source index floor(dst * in / out)
            rows = np.minimum(
                (np.arange(size[0], dtype=np.float32) * np.float32(nh / size[0])).astype(np.int64), nh - 1
            )
            cols = np.minimum(
                (np.arange(size[1], dtype=np.float32) * np.float32(nw / size[1])).astype(np.int64), nw - 1
            )
            out = out[:, rows][:, :, cols]
        return {"points": out, "depth": np.ascontiguousarray(out[..., 2])}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
