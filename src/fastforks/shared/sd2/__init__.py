"""Stable Diffusion 2 UNet, VAE and CLIP text encoder, re-implemented without diffusers (Marigold, Lotus).

`SD2Net` holds the UNet, the VAE and the empty-prompt text embedding; `load_net` builds it from a checkpoint's UNet
(file 0), VAE (file 1) and text encoder (file 2, run once on the CPU in float32). `Noise` draws the seeded initial
latent (and any per-step noise) from a CPU generator outside the traced graph. Those live in `torch_net` and are
imported on first use, so the constants here and the MLX port (`mlx_net`) do not import torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .torch_net import Noise, SD2Net, load_net, text_states

__all__ = [
    "EMPTY_PROMPT",
    "EMPTY_PROMPT_77",
    "LATENT_SCALE",
    "Noise",
    "SD2Net",
    "load_net",
    "old_attention_names",
    "text_states",
]

LATENT_SCALE = 0.18215  # fixed: the Stable Diffusion VAE latent scale, hard-coded upstream
EMPTY_PROMPT = [49406, 49407]  # CLIPTokenizer("", padding="do_not_pad").input_ids: <|startoftext|>, <|endoftext|>
# CLIPTokenizer("", padding="max_length").input_ids of the SD2 tokenizer (pad token "!" = 0): diffusers `encode_prompt`
EMPTY_PROMPT_77 = [*EMPTY_PROMPT, *[0] * 75]
# fixed: the VAE mid-block attention of checkpoints saved by diffusers >= 0.14 (Lotus) -> the 0.8 names of `vae.py`
_VAE_ATTENTION = {".to_q.": ".query.", ".to_k.": ".key.", ".to_v.": ".value.", ".to_out.0.": ".proj_attn."}
_TORCH = frozenset({"Noise", "SD2Net", "load_net", "text_states"})


def old_attention_names(key: str) -> str:
    """A VAE key of diffusers >= 0.14 -> the 0.8 attention names of `vae.py` (other keys unchanged)."""
    for new, old in _VAE_ATTENTION.items():
        if ".attentions." in key and new in key:
            return key.replace(new, old)
    return key


def __getattr__(name: str) -> object:
    """The PyTorch names (`torch_net`), imported on first use."""
    if name in _TORCH:
        from . import torch_net  # noqa: PLC0415 - imports torch

        return getattr(torch_net, name)
    raise AttributeError(name)
