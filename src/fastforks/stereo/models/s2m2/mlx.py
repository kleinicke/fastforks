"""S2M2 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.stereo._mlx import MlxStereo, twin_context

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks._core.preprocess import Crop
    from fastforks.stereo._runner import Context


class MlxPortable(MlxStereo):
    """The network in MLX operations (`mlx_net`: no exported graph), one pair per call."""

    Params = Params
    cache_mb = 1024

    def pad(self, x: np.ndarray) -> tuple[np.ndarray, Crop]:  # ty: ignore[invalid-method-override] - an array runner
        """Upstream padding: centred, with a blurred copy of the image in the border."""
        from fastforks._core.preprocess import Crop  # noqa: PLC0415

        from .hostpad import image_pad  # noqa: PLC0415

        h, w = x.shape[-2:]
        padded = image_pad(x, self.ctx.io.pad_multiple)
        return padded, Crop((padded.shape[-2] - h) // 2, (padded.shape[-1] - w) // 2, h, w)

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss); no PyTorch one is kept."""
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._net(twin_context(ctx))  # noqa: SLF001

        def skeleton() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._skeleton(ctx)  # noqa: SLF001

        return mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxS2M2(net, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )

    def __call__(self, left: np.ndarray, right: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Disparity, confidence and occlusion of a padded pair."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

        out = self.net(mx.array(left), mx.array(right))
        res = {k: v.astype(mx.float32) for k, v in out.items()}
        mx.eval(list(res.values()))
        return {k: np.array(v) for k, v in res.items()}


RUNNERS = {"portable_mlx": MlxPortable}
