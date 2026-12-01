"""DINOv2-L ImageNet linear probe on Apple MLX, NumPy in and out: no torch on a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.classification._runner import Runner
from fastforks.shared.libnet import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.classification._runner import Context

HEADS = 16  # ViT-L
PATCH = 14
LAYOUT = "dinov2-linear-cls-v1"


def _build(ctx: Context) -> dict[str, object]:
    """The float32 arrays (a cache miss): the backbone at the crop size (position table resampled) and the head."""
    from fastforks._core.mlx import to_mx  # noqa: PLC0415 - torch tensors in
    from fastforks.shared import mlx_vit  # noqa: PLC0415 - imports mlx

    from .model import _network  # noqa: PLC0415 - imports torch

    net = _network(ctx)
    p = mlx_vit.dinov2_params(net.vit.state_dict(), PATCH)
    p["head.weight"], p["head.bias"] = to_mx(net.head.weight.detach().T.contiguous()), to_mx(net.head.bias.detach())
    return p


class MlxPortable(Runner):
    """logits = head([class token; mean of the patch tokens]) in MLX operations."""

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached backbone and head."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_vit  # noqa: PLC0415 - imports mlx

        p = converted(ctx, LAYOUT, lambda: _build(ctx), dtype=ctx.dtype, fp32=mlx_vit.DINO_FP32)
        self.dtype = getattr(mx, ctx.dtype)
        self.weight, self.bias = p.pop("head.weight").astype(self.dtype), p.pop("head.bias").astype(self.dtype)
        self.engine = mlx_vit.DinoEngine(p, ctx.dtype, HEADS, 0.0, antialias=False)
        mx.eval(self.weight, self.bias)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Logits `[B, 1000]` of a normalised `[B, 3, 224, 224]` batch."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_vit  # noqa: PLC0415 - imports mlx

        e = self.engine
        x = mx.array(image)
        table = e.table(x.shape[2] // PATCH, x.shape[3] // PATCH)
        last, *_ = mlx_vit._feature_forward(e.p, e.depth, e.heads, (), x, table)  # noqa: SLF001
        feats = mx.concatenate([last[:, 0], mx.mean(last[:, 1 + e.registers :], axis=1)], axis=-1)
        out = mx.addmm(self.bias, feats.astype(self.dtype), self.weight).astype(mx.float32)
        mx.eval(out)
        return {"logits": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
