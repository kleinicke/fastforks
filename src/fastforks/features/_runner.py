"""The interface a feature-extraction (backbone) family implements: one `Runner` per backend, in `RUNNERS`.

```python
class Portable(Runner):
    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        super().__init__(ctx)
        self.net = ...
        self.hidden_size, self.num_layers = 768, 12
        self.num_prefix_tokens, self.num_register_tokens = 5, 4  # cls + 4 registers in front of the patches

    def __call__(self, image, layers):  # [B, 3, h, w] resized + normalised; HF hidden_states indices
        return {"last_hidden_state": ..., "pooler_output": ..., "hidden_states": ...}
```

The core converts and checks the image, resizes it to the network size (each side a multiple of the card's
`[io] pad.multiple`, the patch stride; `[io] interpolation`, antialiased), normalises it (`[io] input`), batches,
checks the outputs, locks and guards the device. Nothing is padded or cropped.
"""

from __future__ import annotations

import abc
import sys
from typing import TYPE_CHECKING, ClassVar

from fastforks._core import runner as core
from fastforks._core.runner import Context, NoParams
from fastforks.shared.cuda_graphs import GraphCache, graph_replay_allowed

if TYPE_CHECKING:
    import torch

    from fastforks._core.runner import Forward

__all__ = ["Context", "Forward", "NoParams", "Runner", "TunableFeatures"]


def __getattr__(name: str) -> object:
    """`Forward` (it subclasses `torch.nn.Module`: made at its first use)."""
    return core.__getattr__(name)


class Runner(core.Runner):
    """One backend of a feature-extraction family.

    Instance attributes (set in `__init__`):
        hidden_size: Channels `C` of every token.
        num_layers: Number of blocks `L` (HF `hidden_states` has `L + 1` entries: 0 = embeddings, i = after block i).
        num_prefix_tokens: Tokens before the patch tokens in `last_hidden_state` (cls + registers; ConvNeXt: the
            pooled token).
        num_register_tokens: Register tokens among the prefix (after the cls token).
        pooler_size: Channels of `pooler_output`, if not `hidden_size` (C-RADIO: several summary tokens concatenated).

    Class attributes:
        video: A video encoder: `__call__` also takes a clip batch `[B, T, 3, h, w]` (`T` a multiple of `tubelet`;
            the model's `video`), and an image batch `[B, 3, h, w]` as one tubelet of repeated frames. Its tokens are
            the `(T / tubelet, h, w)` grid, frame-major then row-major, without a prefix token.
        tubelet: Frames per token of a video encoder.
    """

    hidden_size: int
    num_layers: int
    num_prefix_tokens: int = 1
    num_register_tokens: int = 0
    pooler_size: int | None = None
    video: ClassVar[bool] = False
    tubelet: ClassVar[int] = 1

    @abc.abstractmethod
    def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Run a batch.

        Args:
            image: `[B, 3, h, w]` float32 on `ctx.device`, resized (sides multiples of the stride) and normalised.
            layers: Sorted, non-negative indices into HF's `hidden_states` (0 = embedding output, i = output of
                block i, un-normalised as HF); empty: no hidden states.

        Returns:
            `"last_hidden_state"` `[B, N, C]` (prefix tokens, then the patch grid row-major, final norm applied),
            `"pooler_output"` `[B, pooler_size or C]` and, if `layers`, `"hidden_states"` `[B, len(layers), N, C]`.
        """


class TunableFeatures(Runner):
    """Offer one resident image encoder shape for portable Linux CUDA calibration.

    The graph output keeps references to any cached position tables. Other image sizes and
    hidden-state calls can evict those tables from the encoder while the graph still reads them.
    """

    tune_portable_graphs = True
    _feature_graph: GraphCache | None = None

    @abc.abstractmethod
    def _run(self, image: torch.Tensor, layers: tuple[int, ...], /) -> dict[str, torch.Tensor]:
        """Run the encoder with the requested intermediate layers."""

    def _capture_features(self, image: torch.Tensor) -> tuple[dict[str, torch.Tensor], object]:
        return self._run(image, ()), None

    def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Capture only the default final features on measured single-image calls."""
        import torch  # noqa: PLC0415 - torch-free task import

        if (
            sys.platform == "linux"
            and image.is_cuda
            and not layers
            and not torch.compiler.is_compiling()
            and not getattr(self.ctx.params, "stream", False)
            and image.shape[0] == 1
            and image.numel() <= 3 * 1024**2
            and graph_replay_allowed()
        ):
            if self._feature_graph is None:
                self._feature_graph = GraphCache(self._capture_features, graphs=1)
            key = (image.device, image.dtype, tuple(image.shape), image.stride())
            out = self._feature_graph.run(key, image, post=lambda pair: {k: v.clone() for k, v in pair[0].items()})
            if out is not None:
                return out
        return self._run(image, layers)

    def release_graphs(self) -> None:
        """Drop the captured activations and any pinned position tables."""
        if self._feature_graph is not None:
            self._feature_graph.release()
            self._feature_graph = None
