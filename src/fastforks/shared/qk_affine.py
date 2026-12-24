"""The rotary ViT of VGGT, AnySplat, LingBot-Map, Pi3 and MegaFlow: a DINOv2 ViT-L/14, then frame / global blocks.

`RotaryViT` is the runners' PyTorch side, `RotaryKernels` the kernels': flash attention, fused GEMMs and rotation, the
patch embedding as `FastViT`, the heads' convs on `cudnn_hacc`. The families keep their token layout, streaming and
heads.
"""

import functools
import weakref
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.mlx_cast import to_run_dtype
from fastforks._core.runner import Context, Runner
from fastforks._core.upload import device_tensor
from fastforks.shared.depth_anything_v2 import FastViT, vit_large
from fastforks.shared.depth_anything_v2.fast_vit import flash_attention, sdpa_tokens
from fastforks.shared.rope2d import add_swapped_, eager_rotation

Tables = tuple[torch.Tensor, torch.Tensor]  # per-token RoPE cos and sign-folded sin `[B, N, 1, 1, 64]`


@functools.cache
def _swap_index(device: torch.device) -> torch.Tensor:
    with torch.inference_mode(False):  # a cached tensor also serves autograd; positional for dynamo
        return torch.tensor([*range(16, 32), *range(16), *range(48, 64), *range(32, 48)], device=device)


def rope_swap(t: torch.Tensor) -> torch.Tensor:
    """Swap the two 16-wide quarters inside each 32-wide RoPE half of the last (64) dim (y half, x half).

    An `index_select`, not `flip`: MPS's flip of the `[..., 2, 2, 16]` view is ~70x slower (torch 2.14).
    """
    index = _swap_index.__wrapped__(t.device) if torch.compiler.is_compiling() else _swap_index(t.device)
    return t.index_select(-1, index)


def qk_rotate(
    nrm: torch.Tensor, w: torch.Tensor, bb: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, /
) -> torch.Tensor:
    """The q/k LayerNorm affine + 2D RoPE on the normalised q|k: `nrm*(w*cos) + swap(nrm)*(swap(w)*sin) + bb-terms`.

    `sin` carries the rotation sign (VGGT / Pi3 / AnySplat / MegaFlow tables).
    """
    y = torch.addcmul(bb * cos, rope_swap(bb), sin)
    out = torch.addcmul(y, nrm, w * cos)
    if eager_rotation(nrm):
        scale = rope_swap(w) * sin
        add_swapped_(out.unflatten(-1, (2, 32)), nrm.unflatten(-1, (2, 32)), scale.unflatten(-1, (2, 32)))
        return out
    return out.addcmul_(rope_swap(nrm), rope_swap(w) * sin)


def cached_qk_affine(
    attention: Any,  # noqa: ANN401 - vendored attention modules
    cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stacked Q/K weights and biases, each `[2, 1, head_dim]`."""
    # Graph capture can wrap modules in temporary objects whose IDs may be reused by other blocks.
    key = None if torch.compiler.is_compiling() else id(attention)
    if key is not None and key in cache:
        return cache[key]
    affine = (
        torch.stack([attention.q_norm.weight, attention.k_norm.weight])[:, None],
        torch.stack([attention.q_norm.bias, attention.k_norm.bias])[:, None],
    )
    if key is not None:
        cache[key] = affine
    return affine


class FusedRotary:
    """The kernels runners' parts of `rotary_block`: `dpt_fused` GEMMs, `rope_affine` and `fastbb` flash attention.

    fc1 + GELU and both `LayerScale * (out + bias) + residual` finish in the GEMMs' registers (LayerScale in fp32, one
    rounding instead of the two of `addcmul`). Not differentiable: `rotary_block` takes the PyTorch path under autograd.
    """

    def __init__(self, device: torch.device) -> None:
        """Load the libraries for `device`."""
        from fastforks.kernels import dpt_fused, fastbb, rope_affine  # noqa: PLC0415 - kernels runners only

        rope_affine.load(device)
        fastbb.load(device)
        self.flash = fastbb.Flash64("hh")
        self._rope = rope_affine
        self.dpt = dpt_fused.load(device)
        self.linear = self.dpt.gemm
        self._scales: weakref.WeakKeyDictionary[torch.nn.Module, torch.Tensor] = weakref.WeakKeyDictionary()
        self._no_norm = tuple(torch.full((2, 1, 64), i, dtype=torch.float16, device=device) for i in (1.0, 0.0))

    def rotate(
        self,
        qk: torch.Tensor,
        affine: tuple[torch.Tensor, torch.Tensor] | None,
        tab: Tables,
        eps: float,
    ) -> torch.Tensor:
        """The q/k LayerNorm (`affine`; None: no norm) + RoPE in one pass, rounded as the PyTorch ops.

        Raises:
            ValueError: An operand the kernels do not support.
        """
        if affine is None:
            out = self._rope.apply(qk, *self._no_norm, *tab)
        else:
            out = self._rope.norm_apply(qk, *affine, tab, eps)
        if out is None:
            msg = f"expected contiguous CUDA fp16 [B, N, 2, H, 64] q|k and matching tables, got {tuple(qk.shape)}"
            raise ValueError(msg)
        return out

    def scale(self, ls: Any) -> torch.Tensor | None:  # noqa: ANN401 - vendored LayerScale / Identity
        """The LayerScale `gamma` in fp32, cached per module; None without LayerScale."""
        if not hasattr(ls, "gamma"):
            return None
        s = self._scales.get(ls)
        if s is None:
            s = self._scales[ls] = ls.gamma.detach().float().contiguous()
        return s


def _rotary_attention(  # noqa: PLR0913 - see `rotary_block`
    a: Any,  # noqa: ANN401 - vendored attention
    xn: torch.Tensor,
    tab: Tables,
    *,
    attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor],
    affine: Callable[[Any], tuple[torch.Tensor, torch.Tensor]],
    fused: FusedRotary | None,
) -> torch.Tensor:
    """The attention output before its projection. Q and K are projected together: contiguous for their norm."""
    b, n, c = xn.shape
    heads, d = a.num_heads, c // a.num_heads
    linear = F.linear if fused is None else fused.linear
    qk = linear(xn, a.qkv.weight[: 2 * c], a.qkv.bias[: 2 * c]).view(b, n, 2, heads, d)
    v = linear(xn, a.qkv.weight[2 * c :], a.qkv.bias[2 * c :]).view(b, n, heads, d)
    del xn
    norm = not isinstance(a.q_norm, torch.nn.Identity)
    if fused is not None:
        qk = fused.rotate(qk, affine(a) if norm else None, tab, a.q_norm.eps if norm else 0.0)
    elif norm:
        nrm = F.group_norm(qk.reshape(b * n, 2 * heads, d), 2 * heads, None, None, a.q_norm.eps).view(qk.shape)
        qk = qk_rotate(nrm, *affine(a), *tab)
    else:
        cos, sin = tab
        qk = torch.addcmul(qk * cos, rope_swap(qk), sin)
    return attention(qk[:, :, 0], qk[:, :, 1], v, a.scale)


def rotary_block(  # noqa: PLR0913 - runner-specific attention, affine cache and kernels
    blk: Any,  # noqa: ANN401 - vendored VGGT and Pi3 blocks
    x: torch.Tensor,
    tab: Tables,
    *,
    attention: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor],
    affine: Callable[[Any], tuple[torch.Tensor, torch.Tensor]],
    fused: FusedRotary | None,
) -> torch.Tensor:
    """Apply rotary attention and the GELU MLP to frame or global tokens (only reads `x`: a head may still need it).

    `fused`: the kernels runners' passes (unused under autograd).
    """
    if torch.is_grad_enabled():
        fused = None
    # the attention output as a temporary: `residuals` frees it before the MLP
    return residuals(
        blk, x, _rotary_attention(blk.attn, blk.norm1(x), tab, attention=attention, affine=affine, fused=fused), fused
    )


def residuals(blk: Any, x: torch.Tensor, o: torch.Tensor, fused: FusedRotary | None) -> torch.Tensor:  # noqa: ANN401 - vendored Block
    """The block after its attention `o`: `x + ls1 * proj(o)`, then `+ ls2 * mlp(norm2(.))`. Only reads `x`.

    Pi3's output heads have no LayerScale.
    """
    a, m = blk.attn, blk.mlp
    if fused is not None:
        x = fused.linear(o, a.proj.weight, a.proj.bias, scale=fused.scale(blk.ls1), res=x)
        del o
        hidden = fused.linear(blk.norm2(x), m.fc1.weight, m.fc1.bias, act="gelu")
        return fused.linear(hidden, m.fc2.weight, m.fc2.bias, scale=fused.scale(blk.ls2), res=x, out=x)
    o = F.linear(o, a.proj.weight, a.proj.bias)
    x = torch.addcmul(x, o, blk.ls1.gamma) if hasattr(blk.ls1, "gamma") else x + o
    del o
    hidden = F.linear(blk.norm2(x), m.fc1.weight, m.fc1.bias)
    hidden = torch.ops.aten.gelu_(hidden) if eager_rotation(hidden) else F.gelu(hidden)
    out = F.linear(hidden, m.fc2.weight, m.fc2.bias)
    if hasattr(blk.ls2, "gamma"):
        return torch.addcmul(x, out, blk.ls2.gamma) if torch.is_grad_enabled() else x.addcmul_(out, blk.ls2.gamma)
    return x + out if torch.is_grad_enabled() else x.add_(out)


def token_positions(owner: Any, views: int, rows: int, cols: int, device: torch.device) -> torch.Tensor:  # noqa: ANN401 - vendored aggregator
    """The (y, x) RoPE positions `[views, N, 2]` of a view's tokens: patches from (1, 1), special tokens (0, 0)."""
    pos = owner.position_getter(views, rows, cols, device=device) + 1
    return torch.cat([pos.new_zeros(views, owner.patch_start_idx, 2), pos], 1)


def staged_block(blk: nn.Module, x: torch.Tensor, tab: Tables, runner: "RotaryViT") -> torch.Tensor:
    """The forward of a block of a `StreamedModuleList`: the runner's `block` on the weights now on the device."""
    return runner.block(blk, x, tab)


class RotaryViT(Runner):
    """A runner's DINOv2 patch tokens and rotary blocks in PyTorch; list it before the family's own base class."""

    dinov2 = "aggregator.patch_embed"  # the patch embedding's path in `net`
    rotary: FusedRotary | None = None  # the kernels' passes
    net: Any

    def __init__(self, ctx: Context) -> None:
        """Build the family's network."""
        super().__init__(ctx)
        self._aff: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.dt = torch.float32 if ctx.dtype == "float32" else torch.float16

    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """DINOv2 patch tokens `[B*S, P, C]` of normalised images."""
        return self.net.get_submodule(self.dinov2)(x, is_training=True)["x_norm_patchtokens"]

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        """`[B, N, heads, 64]` q / k / v -> `[B, N, heads * 64]`."""
        return sdpa_tokens(q, k, v, scale)

    def qk_affine(self, a: Any) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN401 - vendored Attention
        """The weights and biases of the q / k LayerNorms."""
        return cached_qk_affine(a, self._aff)

    def rope_tables(self, rope: Any, pos: torch.Tensor, b: int) -> tuple[Tables, Tables]:  # noqa: ANN401 - vendored RoPE
        """Tables of the tokens at `pos` `[B*S, N, 2]` for the frame `[B*S, N, ..]` and global `[B, S*N, ..]` blocks.

        The sin carries the rotation's sign: rot(x) = swap(x) * sign.
        """
        cc, sc = rope._compute_frequency_components(32, pos.shape[1] + 1, pos.device, self.dt)  # noqa: SLF001 - pos <= N
        sign = device_tensor([-1.0] * 16 + [1.0] * 16, device=pos.device, dtype=self.dt).repeat(2)
        cos, sin = F.embedding(pos, cc).flatten(-2), F.embedding(pos, sc).flatten(-2) * sign
        # in the run dtype: the MLX twin's float32 tables would lift a float16 replay to float32
        frame = to_run_dtype(cos, self.dt)[:, :, None, None], to_run_dtype(sin, self.dt)[:, :, None, None]
        return frame, (frame[0].view(b, -1, 1, 1, 64), frame[1].view(b, -1, 1, 1, 64))

    def block(self, blk: Any, x: torch.Tensor, tab: Tables) -> torch.Tensor:  # noqa: ANN401 - vendored Block
        """One frame or global block."""
        return rotary_block(blk, x, tab, attention=self.attention, affine=self.qk_affine, fused=self.rotary)


class RotaryKernels(RotaryViT):
    """`RotaryViT` on the kernels; list it before the family's PyTorch runner."""

    rotary: FusedRotary

    def __init__(self, ctx: Context) -> None:
        """Move the DINOv2 weights of the built network to the shared `FastViT`."""
        super().__init__(ctx)
        self.rotary = FusedRotary(ctx.device)
        with torch.device("meta"):
            vit = vit_large(
                img_size=518,
                patch_size=14,
                num_register_tokens=4,
                interpolate_antialias=True,
                interpolate_offset=0.0,
                block_chunks=0,
                init_values=1.0,
            )
        del vit.mask_token  # unused, and Pi3 has none
        state = self.net.get_submodule(self.dinov2).state_dict()
        vit.load_state_dict({k: v for k, v in state.items() if k != "mask_token"}, strict=True, assign=True)
        self.vit = FastViT(vit.eval(), fused=self.rotary.dpt)
        self.net.set_submodule(self.dinov2, nn.Identity().eval())

    def route_convs(self, *heads: nn.Module) -> None:
        """The convolutions of `heads` on `cudnn_hacc`."""
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels runners only

        cudnn_hacc.load(self.ctx.device)
        if cudnn_hacc.route_convs(m for h in heads for m in h.modules()) == 0:
            msg = f"{type(self).__module__}: no convolution routed through cudnn_hacc"
            raise RuntimeError(msg)

    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """DINOv2 patch tokens `[B*S, P, C]` (fp16) of normalised images from `FastViT`."""
        return self.vit.get_intermediate_layers(x, 1)[0]

    def attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        """`fastbb` flash attention (fp16 accumulation) on strided fp16 `[B, N, heads, 64]` views."""
        return flash_attention(q, k, v, scale, self.rotary.flash)
