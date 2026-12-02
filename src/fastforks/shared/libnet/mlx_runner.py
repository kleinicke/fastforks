"""The MLX classifier runner on NumPy arrays: no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the transformed batch is a NumPy `[B, 3, H, W]` array, the logits come
back as NumPy. The timm ViT / EVA networks (`mlx_vit_cls`) read their arrays and configuration from the conversion
cache, so a warm load never imports torch; torch is imported by a first, converting load (it reads the checkpoint).
A family's `mlx.py` is `RUNNERS = {"portable_mlx": Mlx, "kernels_mlx": Mlx}` (or a subclass).
"""

from __future__ import annotations

import inspect
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.runner import Runner

from . import VIT_FAMILIES, Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks._core.runner import Context

__all__ = ["Mlx"]


class Mlx(Runner):
    """Apple MLX runner for the supported timm and torchvision classifiers: NumPy in, NumPy logits out."""

    Params = Params
    batch = None
    arrays = "numpy"

    def __init__(self, ctx: Context) -> None:
        """Convert (or read from the conversion cache) the verified network as a channels-last MLX forward."""
        super().__init__(ctx)
        from fastforks._core.mlx import graph_switch  # noqa: PLC0415 - optional MLX dependency

        written = not graph_switch()  # FASTFORKS_MLX_GRAPH=1: the generic translation (tools/mlx_core_ab.py)
        family = ctx.card.family
        if family in VIT_FAMILIES and written and not ctx.params.arch.startswith("convnext"):
            from . import mlx_vit_cls  # noqa: PLC0415 - optional MLX dependency

            # a conversion cache hit builds no network; a miss the meta one, then the twin (memory-mapped checkpoint)
            vit = mlx_vit_cls.cached(ctx, self._meta(ctx), self._twin(ctx), sources=self.sources())
            if vit is not None:
                self.net = vit
                return
        self._torch_net(ctx, written=written)

    def sources(self) -> tuple[Path, ...]:
        """The files whose code shapes the cached arrays: the family's network (the file of the runner's class)."""
        return (Path(inspect.getfile(type(self))),)

    def _twin(self, ctx: Context) -> Callable[[], Any]:
        """The network with the checkpoint as a lazy twin (a miss only: imports torch)."""

        def twin() -> Any:  # noqa: ANN401 - a torch module
            from fastforks.shared.mlx_wrap import lazy_build  # noqa: PLC0415 - torch

            return lazy_build(lambda: self.network(ctx))

        return twin

    def _meta(self, ctx: Context) -> Callable[[], Any]:
        """The configuration only, no weights (a miss only: imports torch)."""

        def meta() -> Any:  # noqa: ANN401 - a torch module
            import torch  # noqa: PLC0415

            with warnings.catch_warnings(), torch.device("meta"):
                warnings.simplefilter("ignore")  # load_state_dict: "copying from a non-meta parameter" per tensor
                return self.network(ctx)

        return meta

    def _torch_net(self, ctx: Context, *, written: bool) -> None:
        """The families written out in `mlx_cnn` (and the exported-graph translation of the rest): they import torch."""
        from . import mlx_cnn  # noqa: PLC0415 - optional MLX dependency

        twin = self._twin(ctx)
        if ctx.card.family in mlx_cnn.FAMILIES and written:
            # a recorded family builds from the conversion cache (a miss loads the torch network inside `Network`)
            recorded = ctx.card.family in mlx_cnn._RECORDED  # noqa: SLF001
            self.net = mlx_cnn.Network(ctx, None if recorded else twin(), **self._own(ctx, recorded=recorded))
        elif ctx.card.family in VIT_FAMILIES and written:  # the WD tagger's ConvNeXt (else a ViT `cached` refused)
            self.net = mlx_cnn.Network(ctx, None, "convnext", **self._own(ctx, recorded=True, layout="cnn-convnext-v1"))
        else:
            from fastforks.shared.mlx_graph import GraphNet  # noqa: PLC0415 - optional MLX dependency

            self.net = GraphNet(twin(), ctx.dtype, kernels=ctx.mode == "kernels")

    def _own(self, ctx: Context, *, recorded: bool, layout: str | None = None) -> dict[str, Any]:
        """A subclass's own `network` (adapted weights) as the recorded build's `real` and `skeleton`."""
        if not recorded:
            return {}
        if type(self).network is Mlx.network:  # the library's own network
            return {} if layout is None else {"layout": layout}
        return {"real": lambda: self.network(ctx), "skeleton": self._meta(ctx), "layout": layout}

    def network(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The upstream network with its weights (CPU, eval); families override this to wrap or adapt it."""
        from ._torch import build  # noqa: PLC0415 - torch

        return build(ctx)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:
        """Class logits `[B, classes]` (float32 NumPy) for a transformed image batch `[B, 3, H, W]`."""
        run = getattr(self.net, "run", None)
        if run is None:  # `GraphNet`: a torch module on torch tensors
            import torch  # noqa: PLC0415 - the generic translation needs it anyway

            out = self.net(torch.from_numpy(np.ascontiguousarray(image)))
            out = out[0] if isinstance(out, tuple) else out
            return {"logits": out.float().numpy()}
        return {"logits": run(image)}
