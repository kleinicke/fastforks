"""The PyTorch side of `fastforks.shared.sd2`: `SD2Net`, `load_net`, `text_states` and `Noise` (imports torch)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from fastforks._core.checkpoint import load_state_dict, load_strict
from fastforks._core.kernels import checked
from fastforks._core.model import eager_in_compile
from fastforks._core.upload import retain_for_cuda_graph

from . import EMPTY_PROMPT, old_attention_names
from .net.clip_text import CLIPTextTransformer
from .net.unet import UNet2DConditionModel
from .net.vae import AutoencoderKL

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.depth._runner import Context

EMPTY_TEXT = Path(__file__).with_name("empty_text.npz")  # written by tools/make_sd2_empty_text.py


class SD2Net(torch.nn.Module):
    """UNet + VAE + the empty-prompt text embedding `[1, tokens, 1024]` (a buffer)."""

    empty_text: torch.Tensor

    def __init__(self, tokens: int = len(EMPTY_PROMPT), **unet: Any) -> None:  # noqa: ANN401 - UNet2DConditionModel arguments
        """Random weights."""
        super().__init__()
        self.unet = UNet2DConditionModel(**unet)
        self.vae = AutoencoderKL()
        self.register_buffer("empty_text", torch.zeros(1, tokens, 1024), persistent=False)


def encode_text(path: Path, prompt: list[int]) -> torch.Tensor:
    """The states `[1, len(prompt), 1024]` of `prompt` from a CLIP text encoder file, on the CPU in float32."""
    sd = {k: v for k, v in load_state_dict(path, strip="text_model.").items() if k != "embeddings.position_ids"}
    stored = next(v.dtype for v in sd.values() if v.is_floating_point())
    with torch.device("meta"):  # the checkpoint's mapped tensors are assigned as stored: no host copy
        text = CLIPTextTransformer().to(stored)
    load_strict(text, sd, str(path), assign=True)
    return text.eval().encode_float32(torch.tensor([prompt]))


def text_states(ctx: Context, prompt: list[int] = EMPTY_PROMPT) -> torch.Tensor:
    """The `[1, len(prompt), 1024]` states of the family's empty `prompt`, on the CPU in float32.

    Constants of the released weights (`empty_text.npz`). The user's weights take them too, unless the directory given
    as `weights=` holds a text encoder (`text_encoder/model*.safetensors`): then that one runs.
    """
    if ctx.user_weights is not None:
        own = max((ctx.user_weights[0].parents[1] / "text_encoder").glob("model*.safetensors"), default=None)
        if own is not None:
            return encode_text(own, prompt)
    with np.load(EMPTY_TEXT) as f:
        return torch.from_numpy(f[ctx.card.family])


def load_net(ctx: Context, prompt: list[int] = EMPTY_PROMPT, **unet: Any) -> SD2Net:  # noqa: ANN401 - UNet2DConditionModel arguments
    """The checkpoint's UNet (file 0) and VAE (file 1), and the text states of the empty prompt (`text_states`).

    `prompt`: the token ids of the text embedding (`EMPTY_PROMPT`, or `EMPTY_PROMPT_77` of diffusers' `encode_prompt`).
    """
    embed = text_states(ctx, prompt)
    # Allocate the checkpoint destination directly in inference precision. An FP32 CUDA
    # skeleton temporarily doubles the weight footprint of half-precision inference.
    dtype = torch.float16 if ctx.mode == "kernels" else ctx.torch_dtype
    with torch.device("meta"):
        net = SD2Net(len(prompt), **unet).to(dtype=dtype)
    net.to_empty(device=ctx.device)
    net.unet.load_state_dict(ctx.state_dict(0, strip=""))
    net.vae.load_state_dict({old_attention_names(k): v for k, v in ctx.state_dict(1, strip="").items()})
    net.empty_text.copy_(embed)
    return net.eval()


class Noise:
    """Seeded noise: `draws` tensors in turn from one CPU generator (float32), drawn when shape, device or dtype change.

    The tensors of the last key are kept and returned as is (callers must not modify them). They are drawn outside
    `torch.inference_mode`, so a module traced after an eager call can hold them as constants. `then`: a part of the
    network that reads nothing but the noise; its outputs are kept instead of the draws.
    """

    def __init__(self, seed: int, draws: int = 1, then: Callable[..., tuple[torch.Tensor, ...]] | None = None) -> None:
        """No noise drawn yet."""
        self.seed, self.draws, self.then = seed, draws, then
        self.key: tuple[tuple[int, ...], torch.device, torch.dtype] | None = None
        self.z: tuple[torch.Tensor, ...] = ()

    def __call__(self, shape: torch.Size, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """The `draws` noise tensors of `shape` on `device` in `dtype`."""
        key = (tuple(shape), device, dtype)
        if key != self.key:
            self.z = self._draw(shape, device, dtype)
            self.key = key
        # module() can draw another shape while a graph still reads these tensors.
        retain_for_cuda_graph(*self.z)
        return self.z

    @eager_in_compile
    def _draw(self, shape: torch.Size, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        with torch.inference_mode(False):
            g = torch.Generator().manual_seed(self.seed)
            z = tuple(torch.randn(shape, generator=g, dtype=torch.float32).to(device, dtype) for _ in range(self.draws))
        if self.then is None:
            return z
        z = checked(self.then, *z)  # in the caller's mode, which selects the kernels
        with torch.inference_mode(False):
            return tuple(t.clone() for t in z)
