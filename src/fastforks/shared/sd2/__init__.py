"""Stable Diffusion 2 UNet, VAE and CLIP text encoder, re-implemented without diffusers (Marigold, Lotus).

`SD2Net` holds the UNet, the VAE and the empty-prompt text embedding; `load_net` builds it from a checkpoint's UNet
(file 0), VAE (file 1) and text encoder (file 2, run once on the CPU in float32). `Noise` draws the seeded initial
latent (and any per-step noise) from a CPU generator outside the traced graph.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.model import eager_in_compile

from .net.clip_text import CLIPTextTransformer
from .net.unet import UNet2DConditionModel
from .net.vae import AutoencoderKL

if TYPE_CHECKING:
    from fastforks.depth._runner import Context

LATENT_SCALE = 0.18215  # fixed: the Stable Diffusion VAE latent scale, hard-coded upstream
EMPTY_PROMPT = [49406, 49407]  # CLIPTokenizer("", padding="do_not_pad").input_ids: <|startoftext|>, <|endoftext|>
# CLIPTokenizer("", padding="max_length").input_ids of the SD2 tokenizer (pad token "!" = 0): diffusers `encode_prompt`
EMPTY_PROMPT_77 = [*EMPTY_PROMPT, *[0] * 75]
# fixed: the VAE mid-block attention of checkpoints saved by diffusers >= 0.14 (Lotus) -> the 0.8 names of `vae.py`
_VAE_ATTENTION = {".to_q.": ".query.", ".to_k.": ".key.", ".to_v.": ".value.", ".to_out.0.": ".proj_attn."}


def old_attention_names(key: str) -> str:
    """A VAE key of diffusers >= 0.14 -> the 0.8 attention names of `vae.py` (other keys unchanged)."""
    for new, old in _VAE_ATTENTION.items():
        if ".attentions." in key and new in key:
            return key.replace(new, old)
    return key


class SD2Net(torch.nn.Module):
    """UNet + VAE + the empty-prompt text embedding `[1, tokens, 1024]` (a buffer)."""

    empty_text: torch.Tensor

    def __init__(self, tokens: int = len(EMPTY_PROMPT), **unet: Any) -> None:  # noqa: ANN401 - UNet2DConditionModel arguments
        """Random weights."""
        super().__init__()
        self.unet = UNet2DConditionModel(**unet)
        self.vae = AutoencoderKL()
        self.register_buffer("empty_text", torch.zeros(1, tokens, 1024), persistent=False)


def load_net(ctx: Context, prompt: list[int] = EMPTY_PROMPT, **unet: Any) -> SD2Net:  # noqa: ANN401 - UNet2DConditionModel arguments
    """The checkpoint's UNet (file 0) and VAE (file 1); the text encoder (file 2) runs once, on the CPU, in float32.

    `prompt`: the token ids of the text embedding (`EMPTY_PROMPT`, or `EMPTY_PROMPT_77` of diffusers' `encode_prompt`).
    """
    sd = {k: v for k, v in ctx.state_dict(2, strip="text_model.").items() if k != "embeddings.position_ids"}
    stored = next(v.dtype for v in sd.values() if v.is_floating_point())
    with torch.device("meta"):  # the checkpoint's mapped tensors are assigned as stored: no host copy
        text = CLIPTextTransformer().to(stored)
    load_strict(text, sd, f"{ctx.variant.ref} text encoder", assign=True)
    embed = text.eval().encode_float32(torch.tensor([prompt]))
    del text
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
    `torch.inference_mode`, so a module traced after an eager call can hold them as constants.
    """

    def __init__(self, seed: int, draws: int = 1) -> None:
        """No noise drawn yet."""
        self.seed, self.draws = seed, draws
        self.key: tuple[tuple[int, ...], torch.device, torch.dtype] | None = None
        self.z: tuple[torch.Tensor, ...] = ()

    def __call__(self, shape: torch.Size, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        """The `draws` noise tensors of `shape` on `device` in `dtype`."""
        key = (tuple(shape), device, dtype)
        if key != self.key:
            self.z = self._draw(shape, device, dtype)
            self.key = key
        return self.z

    @eager_in_compile
    def _draw(self, shape: torch.Size, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        with torch.inference_mode(mode=False):
            g = torch.Generator().manual_seed(self.seed)
            return tuple(
                torch.randn(shape, generator=g, dtype=torch.float32).to(device, dtype) for _ in range(self.draws)
            )
