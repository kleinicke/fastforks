"""Kernels inference path for BridgeDepth (general: any input size, no per-size compilation / tuning).

The portable path (`net/inference.py`: float16 autocast, float16 LayerNorms) on our kernels:
  - every WindowAttention (MRF inference: 6 x 6 cells x 4 candidates = 144 tokens, refinement: 4 x 4 x 1) as one fused
    kernel (`fastbb` `win_rpe_attn`, from our NMRF / BridgeDepth forks' general path): logits with the
    relative-position embeddings on q / k / v, mask, online softmax and the output in one pass, fp32 math, reading
    the packed qkv projection and writing the [windows, T, C] input of the output projection (no permute copies)
  - the Depth Anything V2 ViT of the mono branch as the fp16 DINOv2 of `fastforks.shared.depth_anything_v2`
    (`use_fast_vit`: fused GEMMs, `fastbb` flash attention)
  - every dense conv of the encoder, the mono branch's DPT head and the proposal network on the fused conv
    (`cudnn_hacc.route_convs`), the DPT head's ReLUs and residual adds in its epilogue
  - the stereo encoder's instance norms on the `fastbb` norm kernels, fp16 channels-last with the ReLUs and residual
    adds fused (`fastforks.shared.instance_norm.fuse_nmrf_encoder`; Scene Flow 994 x 1482 352 -> 335 ms)
  - the 31 channels of the disparity's embedding zero-padded to 32: the layers that read them next to the 128 of the
    tokens are fused GEMMs then, as the MLPs with their GELU
"""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.half import half_forward
from fastforks._core.patch import base_type, override
from fastforks._optimize.conv_ops import GELU, linear, rsc
from fastforks.kernels import cudnn_hacc, dpt_fused, fastbb
from fastforks.shared.depth_anything_v2 import use_fast_vit
from fastforks.shared.instance_norm import fuse_nmrf_encoder

from ..net.bridgedepth import BridgeDepth
from ..net.inference import LN16, forward, prepare
from ..net.nmp import Mlp, WindowAttention
from ..net.nmrf import NMRF

if TYPE_CHECKING:
    from fastforks._core.metal import MetalLibrary


class KernelsWindowAttention(nn.Module):
    """WindowAttention.forward(x, attn_mask) with the attention on `fastbb.win_rpe_attn` (head_dim 32)."""

    table: torch.Tensor

    def __init__(self, a: WindowAttention, attn: Callable[..., torch.Tensor] = fastbb.win_rpe_attn) -> None:
        """`attn`: `fastbb.win_rpe_attn` or a kernel with its signature (the Metal one)."""
        super().__init__()
        self.attn = attn
        if a.window_size[0] != a.window_size[1] or a.dim != 32 * a.num_heads:
            msg = f"BridgeDepth kernels: square windows with head_dim 32 only, got {a.window_size}, {a.dim} / {a.num_heads}"
            raise BackendUnavailableError(msg)
        self.ws, self.heads, self.scale = a.window_size[0], a.num_heads, a.scale
        self.qkv, self.proj = a.qkv, a.proj
        self.register_buffer("table", a.relative_position_enc_table.detach().half().contiguous(), persistent=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        """x [windows, T, C'] -> [windows, T, C]; attn_mask [nW, T, T] (window w: mask[w % nW]) or None."""
        _, t, _ = x.shape
        n = t // (self.ws * self.ws)
        mask = None if attn_mask is None else attn_mask.reshape(-1, t, t).float().contiguous()
        o = self.attn(
            self.qkv(x).contiguous(), self.table, mask, heads=self.heads, ws=self.ws, n=n, grid=(self.ws, self.ws),
            shift=0, scale=self.scale,
        )  # fmt: skip
        return self.proj(o)


def _swap(mod: nn.Module, make: Callable[[WindowAttention], nn.Module]) -> int:
    """Replace every WindowAttention `a` by `make(a)`; the count."""
    count = 0
    for name, c in mod.named_children():
        if isinstance(c, WindowAttention):
            setattr(mod, name, make(c))
            count += 1
        else:
            count += _swap(c, make)
    return count


def _mlp(self: Mlp, x: torch.Tensor) -> torch.Tensor:
    return linear(linear(x, self.fc1.weight, self.fc1.bias, act=GELU), self.fc2.weight, self.fc2.bias)


def _padded_embedding(self: NMRF, *args: torch.Tensor, **kwargs: int) -> tuple[torch.Tensor, torch.Tensor]:
    x, disparity = base_type(self).construct_hypothesis_embedding(self, *args, **kwargs)
    return x, F.pad(disparity, (0, 1))


def _fuse_layers(model: BridgeDepth) -> None:
    """The MLPs and the layers that read the disparity's embedding as fused GEMMs."""
    override(model.stereo_encoder, _padded_embedding, "construct_hypothesis_embedding")
    for name, m in model.named_modules():
        if isinstance(m, Mlp):
            override(m, _mlp)
        elif name.rsplit(".", 1)[-1] in {"q", "k", "qkv", "projq", "projkv"} and m.in_features % 8:
            m.weight.data = F.pad(m.weight.data, (0, 1))
            m.in_features += 1


@torch.no_grad()
def prepare_kernels(model: BridgeDepth, device: torch.device, *, stage_on_cpu: bool = False) -> BridgeDepth:
    """The portable float16 preparation plus the fused window attention and the fp16 DINOv2.

    Raises:
        KernelUnavailableError: The `fastbb` kernels cannot be loaded for `device`.
        BackendUnavailableError: A window geometry does not fit the kernel on `device` (the reason says which).
        RuntimeError: No WindowAttention was replaced (the module tree changed).
    """
    fastbb.load(device)
    prepare(model, half=True)
    candidates = max(getattr(m, "num_proposals", 1) for m in model.modules())

    def make(c: WindowAttention) -> KernelsWindowAttention:
        a = KernelsWindowAttention(c)
        if reason := fastbb.win_rpe_attn_reason(device, ws=a.ws, n=candidates):
            msg = f"BridgeDepth kernels: {reason}"
            raise BackendUnavailableError(msg)
        return a

    if not _swap(model, make):
        msg = "BridgeDepth kernels: no WindowAttention found"
        raise RuntimeError(msg)
    if not stage_on_cpu:
        model.to(device)
    fast = use_fast_vit(model.mono.pretrained, fused=dpt_fused.load(device))
    # fp16 weights: autocast cast every conv / linear weight and `LN16` every LayerNorm weight to fp16 on each call
    # (about 1100 copies); the casts are the same values, so the disparity is bit-identical. `get_v` stays fp32:
    # `get_rpe` also multiplies by its weight outside the conv, in fp32 by promotion.
    keep = {id(m.get_v): m.get_v for m in model.modules() if isinstance(getattr(m, "get_v", None), nn.Conv2d)}
    for m in model.modules():
        if isinstance(m, LN16):
            m.weight.data, m.bias.data = m.weight.data.half(), m.bias.data.half()
        elif isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)) and id(m) not in keep:
            m.half()
    fuse_nmrf_encoder(model.stereo_encoder)
    _fuse_layers(model)
    if stage_on_cpu:
        model.to(device)
        # The helper is not a registered submodule. Move its preserved float32 table explicitly.
        fast.pos_fp32 = fast.pos_fp32.to(device)
    cudnn_hacc.load(device)
    cudnn_hacc.route_convs(model.modules())
    for conv in keep.values():
        conv._taps = rsc(conv.weight.half())  # for `module_depthwise`
        override(conv, cudnn_hacc.module_depthwise)
    override(model.mono.depth_head, half_forward)  # autocast would upsample the 256 channels in fp32
    return model


@torch.no_grad()
def use_metal_attention(model: nn.Module, lib: "MetalLibrary") -> None:
    """Swap every WindowAttention of the (float16-prepared) portable network for the Metal kernel; in place.

    Raises:
        RuntimeError: No WindowAttention was replaced (the module tree changed).
    """
    from fastforks.kernels.stereo_metal.modules import win_rpe_attn  # noqa: PLC0415 - Apple MPS only

    attn = partial(win_rpe_attn, lib)
    if not _swap(model, lambda c: KernelsWindowAttention(c, attn)):
        msg = "BridgeDepth kernels: no WindowAttention found"
        raise RuntimeError(msg)


def forward_kernels(model: BridgeDepth, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The portable test-mode forward under float16 autocast; returns the disparity."""
    return forward(model, left, right, half=True)
