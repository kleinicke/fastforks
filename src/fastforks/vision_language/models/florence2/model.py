"""Florence-2 with reusable image embeddings: the image tower, then beam search in the text networks."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.errors import InputError
from fastforks._core.preprocess import resize_levels
from fastforks._core.runner import Forward, host
from fastforks._core.upload import device_tensor
from fastforks._optimize.conv_ops import fuse_linears
from fastforks.kernels import cudnn_hacc
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.hf_net import Config, build
from fastforks.shared.pil_resize import torch_bicubic_cuda
from fastforks.vision_language._runner import Runner

from .decoder import Decoder
from .encoder import Encoder, plain
from .fused import fuse_vision, fused
from .net import Florence2
from .params import Params
from .text import MEAN, SIZE, STD, Prompts, file_index, read_json

if TYPE_CHECKING:
    from fastforks._core.runner import Context


class Portable(Runner):
    """Encode the image separately and combine its projected features with the task prompt."""

    dtypes = ("float32", "float16")
    Params = Params
    linear = staticmethod(plain)

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint."""
        super().__init__(ctx)
        self.identity = object()
        self.prompts = Prompts(ctx)
        self.net = build(ctx, Florence2, file_index(ctx, "config.json"), file_index(ctx, "model.safetensors"))
        self.net.to(ctx.device, ctx.torch_dtype)
        self._fuse()
        text = self.net.model.language_model
        self.max_length = self.net.config.text_config.max_position_embeddings
        replays = ctx.device.type == "cuda" and sys.platform == "linux" and ctx.params.cuda_graphs
        self.graphs = SmallShapeGraphs(self._vision, pixels=SIZE * SIZE, one_shape=True) if replays else None
        self.words = text.shared.weight
        self.encoder = Encoder(text.encoder, self.linear)
        search = Config(**read_json(ctx, "generation_config.json"))
        self.decoder = Decoder(text, search, self.linear, graphs=replays)
        self.mean, self.std = (torch.tensor(v, device=ctx.device).mul_(255).view(3, 1, 1) for v in (MEAN, STD))

    def _fuse(self) -> None:
        """Prepare the network for the kernels."""

    def _vision(self, x: torch.Tensor) -> torch.Tensor:
        return self.vision(x)  # the attribute: compile() replaces it

    def vision(self, pixels: torch.Tensor) -> torch.Tensor:
        """Project the vision features into the language embedding space."""
        return self.net.vision(pixels)

    def release_graphs(self) -> None:
        """Release both the vision and the recurrent decoder buffers."""
        super().release_graphs()
        self.decoder.release()

    def module(self) -> torch.nn.Module:
        """Vision encoder on normalized network-resolution pixels, returning the projected image tokens."""
        return Forward(self.net, Florence2.vision, output_names=("image_features",))

    @host
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Preprocess one RGB image on its input device."""
        x = self._resized(image).to(self.ctx.device, torch.float32)
        x = ((x - self.mean) / self.std).to(self.ctx.torch_dtype, memory_format=torch.channels_last)
        return self.vision(x) if self.graphs is None else self.graphs(x)

    def _resized(self, image: torch.Tensor) -> torch.Tensor:
        """The 0-255 levels of `[1, 3, H, W]` at the network's size."""
        return resize_levels(image, (SIZE, SIZE), cubic=True)

    @host
    def __call__(
        self,
        features: torch.Tensor,
        size: tuple[int, int],
        prompt: str,
        beams: int,
        limit: int,
    ) -> tuple[torch.Tensor, str, dict[str, object]]:
        """Generate and decode a single task response."""
        if limit > self.max_length:
            msg = f"max_new_tokens must be at most {self.max_length}"
            raise InputError(msg)
        task, words = self.prompts.encode(prompt, self.max_length)
        words = F.embedding(device_tensor([words], device=self.ctx.device), self.words)
        ids = self.decoder(self.encoder(torch.cat([features, words], 1)), beams, limit)
        text = self.prompts.decode(ids.tolist())
        return ids, text, self.prompts.parse(text, task, size)


class Kernels(Portable):
    """Our convolutions, GEMMs, attention and LayerNorm, fused."""

    module = Runner.module
    linear = staticmethod(fused)

    def _fuse(self) -> None:
        cudnn_hacc.load(self.ctx.device)
        # exact sums: 94 and 57 of 100 captions and detections equal float32's instead of 91 and 51, in the same time
        cudnn_hacc.route_convs(self.net.modules(), exact=True)
        fuse_linears(self.net, every=True, exact=True)
        fuse_vision(self.net.model.vision_tower)

    def _resized(self, image: torch.Tensor) -> torch.Tensor:
        levels = image if image.dtype == torch.uint8 else image.mul(255).round_().to(torch.uint8)
        return torch_bicubic_cuda(levels.to(self.ctx.device), (SIZE, SIZE))


RUNNERS = {"portable": Portable, "kernels": Kernels}
