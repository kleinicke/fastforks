"""The interface a retrieval family implements: one `Runner` per backend, in `model.py` as `RUNNERS`.

```python
class Portable(Runner):
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...

    def __call__(self, image):  # [B, 3, H, W] RGB in [0, 1]
        x = scale(resize(image, self.ctx.params.size), self.ctx.io)
        return {"descriptor": F.normalize(self.net(x), dim=-1)}  # [B, dim]
```

Retrieval families resize the image to their network size themselves (most were trained on a fixed square size),
so a runner gets the raw image. The descriptor size is the variant's `params.dim`.
The core does image conversion and checks, batching, output checks, locking and the device guard.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, ClassVar

from fastforks._core import runner as core
from fastforks._core.preprocess import scale
from fastforks._core.runner import Context, NoParams

if TYPE_CHECKING:
    import torch

    from fastforks._core.runner import Forward

__all__ = ["Context", "Forward", "NoParams", "Runner", "scale"]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


class Runner(core.Runner):
    """One backend of a retrieval family.

    A family with a text tower (CLIP, SigLIP 2) sets `text = True` and implements `encode_text`; its descriptors are
    then in the text embeddings' space and `scale` / `bias` / `sigmoid` turn their cosine similarities into scores.
    """

    text: ClassVar[bool] = False
    sigmoid: ClassVar[bool] = (
        False  # scores per label: sigmoid(scale * cos + bias) (SigLIP); else a softmax over labels
    )
    scale: float = 1.0
    bias: float = 0.0

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Unit text embeddings `[N, dim]` float32 on `ctx.device` of non-empty `texts` (`text = True`)."""
        raise NotImplementedError

    @abc.abstractmethod
    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run a batch.

        Args:
            image: `[B, 3, H, W]` float32 RGB in `[0, 1]` on `ctx.device`.

        Returns:
            `{"descriptor": [B, dim]}` (any float dtype), L2-normalised.
        """
