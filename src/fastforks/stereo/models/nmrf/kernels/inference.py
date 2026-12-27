"""Kernels inference path for NMRF (general: any input size /8, no per-size compilation / tuning).

The portable path (`net/inference.py`: float16 autocast, float16 LayerNorms) on our kernels:
  - every WindowAttention (MRF inference: 6 x 6 cells x 4 candidates = 144 tokens, refinement: 4 x 4 x 1) as one fused
    kernel (`fastbb` `win_rpe_attn`, from our NMRF fork's general path `nmrf/models/fast.py`): logits with the
    relative-position embeddings on q / k / v, mask, online softmax and the output in one pass, fp32 math, straight on
    the packed qkv projection (no cyclic shift, window partition or reverse copies)
  - the feature encoder's instance norms on the `fastbb` norm kernels, fp16 channels-last with the ReLUs and residual
    adds fused (`fastforks.shared.instance_norm.fuse_nmrf_encoder`; Middlebury-H 195 -> 175 ms)
  - the convs on the fused conv (`cudnn_hacc.route_convs`), the stripe attention on `flash_hacc` (`F` drop-in)
  - the 31 channels of the disparity's embedding zero-padded to 32: the layers that read them next to the 128 of the
    tokens are fused GEMMs then, as the MLPs with their GELU
"""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.patch import base_type, override
from fastforks._optimize.conv_ops import GELU, linear, rsc
from fastforks.kernels import cudnn_hacc, fastbb
from fastforks.shared.instance_norm import fuse_nmrf_encoder

from ..net.inference import LN16, forward, prepare
from ..net.nmp import Inference, Mlp, WindowAttention

if TYPE_CHECKING:
    from fastforks._core.metal import MetalLibrary


class KernelsWindowAttention(nn.Module):
    """WindowAttention.forward(qkv, attn_mask) on `fastbb.win_rpe_attn` (fp16 qkv, head_dim 32)."""

    table: torch.Tensor

    def __init__(self, a: WindowAttention, attn: Callable[..., torch.Tensor] = fastbb.win_rpe_attn) -> None:
        """`attn`: `fastbb.win_rpe_attn` or a kernel with its signature (the Metal one)."""
        super().__init__()
        self.attn = attn
        if a.window_size[0] != a.window_size[1] or a.dim != 32 * a.num_heads:
            msg = (
                f"NMRF kernels: square windows with head_dim 32 only, got {a.window_size}, dim {a.dim} / {a.num_heads}"
            )
            raise BackendUnavailableError(msg)
        self.ws, self.shift, self.heads, self.scale = a.window_size[0], a.shift_size, a.num_heads, a.scale
        self.register_buffer("table", a.relative_position_enc_table.detach().half().contiguous(), persistent=False)

    def forward(self, qkv: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        """qkv [B, H, W, N, 3C] -> [B, H, W, N, C]; attn_mask [nW, T, T] (window w: mask[w % nW]) or None."""
        _, ht, wd, n, _ = qkv.shape
        t = self.ws * self.ws * n
        mask = None if attn_mask is None else attn_mask.reshape(-1, t, t).float().contiguous()
        return self.attn(
            qkv.contiguous(), self.table, mask, heads=self.heads, ws=self.ws, n=n, grid=(ht, wd), shift=self.shift,
            scale=self.scale,
        )  # fmt: skip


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


def _padded_layers(self: Inference, label_rep: torch.Tensor, abs_encoding: torch.Tensor, *args: Any) -> torch.Tensor:  # noqa: ANN401
    return base_type(self)._layers(self, label_rep, F.pad(abs_encoding, (0, 1)), *args)


def _fuse_layers(model: nn.Module) -> None:
    """The MLPs and the layers that read the disparity's embedding as fused GEMMs."""
    for m in model.modules():
        if isinstance(m, Mlp):
            override(m, _mlp)
        elif isinstance(m, Inference):  # the refinement too
            override(m, _padded_layers, "_layers")
            for name, layer in m.layers.named_modules():
                if name.rsplit(".", 1)[-1] in {"q", "k", "qkv"}:
                    layer.weight.data = F.pad(layer.weight.data, (0, 1))
                    layer.in_features += 1


@torch.no_grad()
def prepare_kernels(model: nn.Module, device: torch.device) -> nn.Module:
    """The portable float16 preparation plus the fused window attention, convs, MLPs and norms.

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
            msg = f"NMRF kernels: {reason}"
            raise BackendUnavailableError(msg)
        return a

    if not _swap(model, make):
        msg = "NMRF kernels: no WindowAttention found"
        raise RuntimeError(msg)
    # fp16 weights: autocast would cast every fp32 conv / linear weight (and LN16 its affine) on each call. A stripe
    # attention's `get_v` weight also scales a tensor outside its conv (fp32 product there) and stays fp32.
    keep = {id(m.get_v): m.get_v for m in model.modules() if isinstance(getattr(m, "get_v", None), nn.Conv2d)}
    for m in model.modules():
        if isinstance(m, LN16):
            m.weight.data, m.bias.data = m.weight.data.half(), m.bias.data.half()
        elif isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)) and id(m) not in keep:
            m.half()
    model.to(device)
    fuse_nmrf_encoder(model)
    _fuse_layers(model)
    cudnn_hacc.load(device)
    cudnn_hacc.route_convs(model.modules())
    for conv in keep.values():
        conv._taps = rsc(conv.weight.half())
        override(conv, cudnn_hacc.module_depthwise)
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
        msg = "NMRF kernels: no WindowAttention found"
        raise RuntimeError(msg)


def forward_kernels(model: nn.Module, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The portable test-mode forward under float16 autocast; returns the disparity."""
    return forward(model, left, right, half=True)
