"""Networks built by an installed model library (timm, torchvision) from a variant's verified weights.

We extend timm and torchvision rather than re-implement them: a family's card names the library and the architecture
(`[params] library`, `arch`), the weight files come from the authors' hosts (hash-checked by the core), and the
network is the library's own module with those weights. `Portable` and `Kernels` run it through `fastforks._optimize`
(portable: plain-PyTorch passes, exportable; kernels: our kernels) and return `{"logits": net(image)}`, the runner
contract of the classification task. A family subclasses them only to change how the network is built (`network`).

The package imports without torch: the torch half is `_torch` (loaded at the first use of one of its names), and the
MLX runner `mlx_runner.Mlx` (NumPy arrays in and out) is torch-free on a warm conversion cache. `Mlx` here is the
torch-tensor runner (`_torch.Mlx`) that the families whose `model.py` subclasses it use.
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._torch import CNNKernels as CNNKernels
    from ._torch import Kernels as Kernels
    from ._torch import Mlx as Mlx
    from ._torch import PoolKernels as PoolKernels
    from ._torch import Portable as Portable
    from ._torch import _mapped_timm_implementation as _mapped_timm_implementation
    from ._torch import build as build
    from ._torch import own_classes as own_classes
    from ._torch import skeleton as skeleton
    from ._torch import timm as timm
    from ._torch import torchvision as torchvision

__all__ = [
    "VIT_FAMILIES", "Kernels", "Mlx", "Params", "Portable", "build", "own_classes", "skeleton", "timm", "torchvision",
]  # fmt: skip

# Families whose MLX network is written out in `mlx_vit_cls` (timm ViT / EVA; the WD tagger's ConvNeXt: `mlx_cnn`)
VIT_FAMILIES = frozenset({"vit", "deit", "eva02", "siglip", "nsfw_vit", "wd_tagger"})


@dataclass(frozen=True)
class Params:
    """Card `[params]` of a family built by a model library.

    Attributes:
        library: `"timm"` or `"torchvision"`.
        arch: `timm.create_model` name (with the pretrained tag, which selects timm's config of those weights) or
            `torchvision.models.get_model` name.
    """

    library: str
    arch: str


def __getattr__(name: str) -> object:
    """Everything else lives in `_torch` (imports torch), imported at first use."""
    if name.startswith("__"):
        raise AttributeError(name)
    if importlib.util.find_spec(f"{__name__}.{name}") is not None:  # a submodule (`from . import mlx_runner`)
        return importlib.import_module(f"{__name__}.{name}")
    return getattr(importlib.import_module(f"{__name__}._torch"), name)
