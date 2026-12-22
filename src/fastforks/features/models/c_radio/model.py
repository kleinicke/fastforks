"""C-RADIOv3 / v4 runners: the checkpoint on timm's `VisionTransformer`, walked by `fastforks.shared.libnet.features`.

Upstream (`hf_model.RADIOModel`, `trust_remote_code`) is a timm ViT (v3: B / L / H / g, v4: SO400M / H) at patch 16
whose patch embedding, position table and prefix tokens are replaced by its `ViTPatchGenerator` (CPE,
`enable_cpe_support.py`). At eval:

- patch embedding: `Im2Patches` (channel, row, column) then a bias-free `Linear(3 * 16 * 16, C)`, the same as a
  16 x 16 stride-16 convolution with that weight `.view(C, 3, 16, 16)` (bias zero);
- position table `[1, 128 * 128, C]` (2048 px): used as is at a 128 x 128 grid; otherwise resized bilinearly (float32,
  `align_corners` per variant) to the square `max(h, w)`, cropped top-left to `h x w`; added to the patches only;
- prefix: the learnt `cls_token.token` rows (v3: 8 = 4 summary tokens, one per teacher, then 4 registers; v4: 10 = 3
  summary tokens, then 7 registers) prepended after the position table;
- blocks: timm's (LayerScale on B / L, stored as `grandma`); no `norm_pre`, no final norm (`model_norm = false`);
- input: RGB in [0, 1] standardised with the OpenAI CLIP mean / std (`input_conditioner`, the card's `[io]`).

Outputs: `last_hidden_state` = all tokens of the last block (the prefix tokens, then the patches row-major; upstream's
`features` are the patches), `pooler_output` = upstream's `summary`: the summary tokens at `summary_idxs` (v3: clip,
siglip2, dino_v2; v4: siglip2, dino_v3) concatenated, `[B, len(summary_idxs) * C]`; `hidden_states[0]` = the
embeddings (the first block's input).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import CheckpointMismatchError
from fastforks.kernels import flash_hacc
from fastforks.kernels.fastbb import Flash64
from fastforks.shared.libnet import features, timm

from .params import Params

if TYPE_CHECKING:
    from fastforks.features._runner import Context

_PATCH = 16  # fixed: upstream every C-RADIOv3 / v4 checkpoint
_GRID = 128  # fixed: upstream position table side (cpe_max_size 2048 / 16)
_LS_INIT = 1e-5  # fixed: upstream LayerScale init (B / L), overwritten by the checkpoint
_PREFIX_KEY = "radio_model."
_MODEL_KEY = "radio_model.model."
# flash attention precision (fastbb `flash64_*`): "fh" = fp32 q k^T, fp16 64-key p v tiles; "hh" (fp16 q k^T) gives
# NaN on v3-B / L (logits overflow fp16), "fh" matches SDPA's error
_FLASH = "fh"
# fewest tokens for the flash kernel: SDPA is faster at 224 px (~200 tokens), flash from 512 px (1032 tokens) on
_FLASH_MIN_TOKENS = 1024  # fixed: measured kernel crossover, not an architecture number


class _FlashHacc(Flash64):
    """`Flash64`'s launcher for head dims 72 and 80: `flash_hacc` (scale `d ** -0.5`), SDPA for the fp32 fallback."""

    @staticmethod
    def _run(variant: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if variant == "ff":
            return F.scaled_dot_product_attention(q, k, v, scale=scale).transpose(1, 2).contiguous()
        return flash_hacc.attention(q, k, v, fp16_scores=variant == "hh").transpose(1, 2)


_FLASH_DIMS = {64: Flash64, 72: _FlashHacc, 80: _FlashHacc}  # fixed: head dims of the flash kernels


def _resample(pos: torch.Tensor, h: int, w: int, *, align_corners: bool) -> torch.Tensor:
    """Resize the square table to the longest grid side and crop its top left."""
    p = pos.reshape(1, _GRID, _GRID, -1).permute(0, 3, 1, 2)
    m = max(h, w)
    p = F.interpolate(p, size=(m, m), mode="bilinear", align_corners=align_corners)[..., :h, :w]
    return p.flatten(2).transpose(1, 2)


class _RadioWalk(features._Walk):  # noqa: SLF001 - the shared walk, with upstream's position rule
    """The shared walk with the checkpoint's 128 x 128 position table and `ViTPatchGenerator`'s eval resampling."""

    def __init__(self, net: Any, pos: torch.Tensor, *, align_corners: bool) -> None:  # noqa: ANN401 - timm ViT
        """`pos`: the checkpoint's position table `[1, 128 * 128, C]`; `align_corners`: as the variant's upstream."""
        super().__init__(net)
        self.align_corners = align_corners
        self.pos32 = pos.detach().float().clone()
        self.grid = (_GRID, _GRID)
        self.npt_pos = 0

    def resample(self, pos: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Upstream `_get_pos_embeddings` at eval (CPE mode) for an `h x w` patch grid."""
        return _resample(pos, h, w, align_corners=self.align_corners)


def _checkpoint(ctx: Context) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, list[int]]:
    """Read and validate the checkpoint: `(timm ViT state, position table, prefix tokens, summary token indices)`."""
    p: Params = ctx.params
    what = f"{ctx.variant.ref} checkpoint"
    sd = ctx.state_dict(0, strip="")
    io = ctx.variant.io
    for name, want in (("norm_mean", io.mean), ("norm_std", io.std)):
        got = sd.pop(f"{_PREFIX_KEY}input_conditioner.{name}", None)
        if got is None or not torch.allclose(got.flatten(), torch.tensor(want), atol=1e-6):
            msg = f"input_conditioner.{name} is {None if got is None else got.flatten().tolist()}, not {want}"
            raise CheckpointMismatchError(what, msg)
    idx = sd.pop(f"{_PREFIX_KEY}summary_idxs", None)
    if idx is None or idx.numel() == 0 or int(idx.max()) >= p.summary_tokens:
        raise CheckpointMismatchError(
            what, f"summary_idxs {idx} (expected indices of the {p.summary_tokens} summary tokens)"
        )
    # other keys stay as they are and are reported by `load_strict`
    state = {k.removeprefix(_MODEL_KEY).replace(".grandma", ".gamma"): v for k, v in sd.items()}
    pos = state.pop("patch_generator.pos_embed")
    tok = state.pop("patch_generator.cls_token.token")
    emb = state.pop("patch_generator.embedder.weight")
    state.pop("reg_token", None)  # B / L: an unused timm register table (the registers are in `cls_token.token`)
    prefix = tok.shape[0]
    if not p.summary_tokens < prefix or tok.shape[1:] != (p.embed_dim,) or pos.shape != (1, _GRID * _GRID, p.embed_dim):
        msg = f"prefix tokens {tuple(tok.shape)}, position table {tuple(pos.shape)}"
        raise CheckpointMismatchError(what, msg)
    state["patch_embed.proj.weight"] = emb.view(p.embed_dim, 3, _PATCH, _PATCH)
    return state, pos, tok, [int(i) for i in idx]


def _network(ctx: Context) -> tuple[Any, torch.Tensor, list[int]]:
    """Load and validate the ViT, position table and ordered summary token indices."""
    p: Params = ctx.params
    state, pos, tok, summary_idxs = _checkpoint(ctx)
    with torch.device("meta"):
        net: Any = (
            timm()
            .models.vision_transformer.VisionTransformer(
                img_size=_GRID * _PATCH,
                patch_size=_PATCH,
                num_classes=0,
                global_pool="",
                embed_dim=p.embed_dim,
                depth=p.depth,
                num_heads=p.num_heads,
                mlp_ratio=p.mlp_ratio,
                init_values=_LS_INIT if p.layer_scale else None,
                class_token=False,
                pos_embed="none",
                no_embed_class=True,
                final_norm=False,
                dynamic_img_size=True,
                weight_init="skip",
            )
            .eval()
        )
    state["patch_embed.proj.bias"] = torch.zeros(p.embed_dim)
    load_strict(net, state, f"{ctx.variant.ref} checkpoint", assign=True)
    prefix = tok.shape[0]
    net.cls_token = torch.nn.Parameter(tok[None].clone())
    net.num_prefix_tokens, net.num_reg_tokens = prefix, prefix - p.summary_tokens
    return net, pos, summary_idxs


class _Radio(features._TimmFeatures):  # noqa: SLF001 - the shared runner with this family's network and pool
    Params = Params  # type: ignore[assignment] - this family's params

    def network(self, ctx: Context) -> Any:  # noqa: ANN401 - timm VisionTransformer
        """The ViT with the checkpoint (prefix tokens as `cls_token`); keeps the position table and `summary_idxs`."""
        net, self._pos, self.summary_idxs = _network(ctx)
        self._idx: dict[torch.device, torch.Tensor] = {}
        self._align = ctx.params.pos_align_corners
        self.pooler_size = len(self.summary_idxs) * ctx.params.embed_dim
        return net

    def walker(self, net: Any) -> features._Walk:  # noqa: ANN401 - the network of `network`
        """The walk with upstream's position rule."""
        walk = _RadioWalk(net, self._pos, align_corners=self._align)
        del self._pos
        return walk

    def pool(self, net: Any, last: torch.Tensor) -> torch.Tensor:  # noqa: ANN401, ARG002 - the optimised network
        """Upstream's `summary`: the summary tokens at `summary_idxs`, concatenated (`[B, len(summary_idxs) * C]`).

        The indices as a tensor on the device, made on the first call: indexing with the list would copy it to the
        device on every call, which a CUDA-graph capture refuses (the kernels' graphs).
        """
        idx = self._idx.get(last.device)
        if idx is None:
            idx = self._idx[last.device] = torch.tensor(self.summary_idxs, device=last.device)
        return last.index_select(1, idx).flatten(1)


class Portable(_Radio, features.Portable):
    """Plain PyTorch through `fastforks._optimize` (SDPA attention, folded LayerScale): float32, or fp16 weights."""


class Kernels(_Radio, features.Kernels):
    """Our kernels through `fastforks._optimize` (fused fp16 GEMMs with bias / GELU / residual epilogues).

    Head dim 64 (v3-B / L / g), 72 (SO400M) or 80 (v3-H / v4-H): the attention is the `fastbb` / `flash_hacc` flash
    kernel on views of the packed qkv (`_FLASH` precision, from `_FLASH_MIN_TOKENS` tokens on); SDPA's
    fp32-accumulate flash otherwise, and with
    `fp32_accumulate` or `stream`.
    """

    def __init__(self, ctx: Context) -> None:
        """Build and optimise the network; route the attention of head dim 64 / 72 / 80 through one flash launcher."""
        super().__init__(ctx)
        p: Params = ctx.params
        if (
            p.embed_dim // p.num_heads in _FLASH_DIMS
            and p.embed_dim % p.num_heads == 0
            and ctx.device.type == "cuda"
            and not (p.fp32_accumulate or self.stream)
        ):
            flash = (_FLASH_DIMS[p.embed_dim // p.num_heads](_FLASH), _FLASH_MIN_TOKENS)
            for blk in self.net.blocks:
                blk._flash = flash  # noqa: SLF001 - read by `_optimize.transformer`'s kernels block


RUNNERS = {"portable": Portable, "kernels": Kernels}
