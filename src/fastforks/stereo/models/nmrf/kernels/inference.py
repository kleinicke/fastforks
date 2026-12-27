"""Kernels inference path for NMRF (general: any input size /8, no per-size compilation / tuning).

The portable path (`net/inference.py`: float16 autocast, float16 LayerNorms) on our kernels:
  - every window attention (candidates of a pixel, 6 x 6 cells x 4 candidates, refinement 4 x 4 x 1) as one fused
    kernel (`fastbb` `win_rpe_attn`): logits with the relative-position embeddings on q / k / v, mask, online softmax
    and the output in one pass, fp32 math, straight on the packed qkv projection (no shift or window copies)
  - q, k and v of a layer as one GEMM; a LayerNorm writes in front of the embedding or context its projection reads
    too; the MLPs' GELUs and the residual adds run in the GEMMs' epilogue (`blocks`, BridgeDepth's too)
  - the stripe attention on `flash_hacc`, the rows in place
  - the group correlation volume and the features of the disparity hypotheses on `stereo_ops`
  - the instance norms on the `fastbb` norm kernels, fp16 channels-last with the ReLUs and residual adds fused
    (`fastforks.shared.instance_norm.fuse_nmrf_encoder`); the convs on the fused conv (`cudnn_hacc.route_convs`)
  - the 31 channels of the disparity's embedding zero-padded to 32
"""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.patch import override
from fastforks.kernels import cudnn_hacc, fastbb, stereo_ops
from fastforks.shared.instance_norm import backbone_layers, fuse_nmrf_encoder

from ..net.dpn import DPN
from ..net.inference import LN16, forward, prepare
from ..net.nmp import MLP, BasicAttention, CSWinNMP, Inference, Mlp, Refinement, SwinNMP, WindowAttention
from ..net.nmrf import NMRF
from . import blocks

if TYPE_CHECKING:
    from fastforks._core.metal import MetalLibrary


class KernelsWindowAttention(nn.Module):
    """WindowAttention.forward(qkv, attn_mask) on a kernel like `fastbb.win_rpe_attn` (fp16 qkv, head_dim 32)."""

    table: torch.Tensor

    def __init__(self, a: WindowAttention, attn: Callable[..., torch.Tensor]) -> None:
        """`attn`: a kernel with the signature of `fastbb.win_rpe_attn` (the Metal one)."""
        super().__init__()
        self.attn = attn
        self.ws, self.shift, self.heads, self.scale = a.window_size[0], a.shift_size, a.num_heads, a.scale
        self.register_buffer("table", blocks.table(a), persistent=False)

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


def _nmrf(self: NMRF, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """`NMRF.forward`."""
    m: Any = self
    maps = tuple(zip(*m.extract_feature(left, right), strict=True))  # the pair at low, at high resolution
    b, _, h, w = maps[0][0].shape
    labels = m.dpn(blocks.volume(*maps[0], m.max_disp // 8, m.dpn.cost_group), maps[0][0])

    def features(level: int) -> list[torch.Tensor]:
        return [layers(t) for layers in (m.concatconv, m.gw) for t in maps[level]]

    # The best scored candidate of each pixel, the lower median of 4 x 4 pixels
    x = m.inference(labels, *features(0))
    best = blocks.fused(m.infer_score_head, x).argmax(1, keepdim=True)
    disparity = F.relu((labels[..., None] + m.infer_head(x)).gather(1, best)) * 2
    del x, best
    cells = disparity.view(b, h, w, 2, 4, 2, 4).permute(0, 1, 3, 2, 5, 4, 6).reshape(b, 2 * h, 2 * w, 16)
    labels = cells.sort(-1)[0][..., 7]
    delta = m.refine_head(m.refinement(labels, *features(1))).view(b, 2 * h, 2 * w, 16)
    disparity = F.relu(labels[..., None] + delta)
    return disparity.unflatten(-1, (4, 4)).transpose(2, 3).reshape(b, 8 * h, 8 * w) * 4


def _proposals(self: DPN, volume: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """`DPN.forward` of a `blocks.volume`."""
    m: Any = self
    _, seeds = blocks.proposals(m, volume)
    context = m.proj(features).permute(0, 2, 3, 1).contiguous()
    x, seeds = blocks.propagate(m.propagation, m.propagation.cost_encoder, volume, seeds, context)
    return F.relu(m.prop_head(x).view(*seeds.shape) + seeds)


def _tokens(self: Inference, labels: torch.Tensor, *maps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`Inference._tokens`, the refinement's too, as `[B, H, W, N, C]`."""
    b, _, h, w = maps[0].shape
    x = self.ffn(
        stereo_ops.hypotheses(stereo_ops.load(labels.device), maps[:2], maps[2:], labels.reshape(b * h * w, -1))
    )
    return x, blocks.embedding(labels.view(b, h, w, -1), 128 if isinstance(self, Refinement) else 64)


def _layers(
    self: Inference, x: torch.Tensor, embedding: torch.Tensor, masks: Callable[..., list[torch.Tensor]], h: int, w: int
) -> torch.Tensor:
    """`Inference._layers`; `[B * H * W, N, C]`."""
    m: Any = self
    pad = m._pad(h, w)
    if any(pad):
        x, embedding = F.pad(x, pad), F.pad(embedding, pad)
    mask = masks(*x.shape[1:3])
    for i, layer in enumerate(m.layers):
        if hasattr(layer, "self_nmp"):
            x = layer.self_nmp(x, embedding)
        x = layer.nmp(x, embedding, mask[i % 2])
    return m.norm(x[:, pad[6] :, pad[4] :][:, :h, :w].flatten(0, 2))


def _swin(self: SwinNMP, x: torch.Tensor, embedding: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    return blocks.swin(self, self.qkv, self.proj, x, embedding, mask)


def _fuse_layers(model: NMRF, device: torch.device) -> None:
    """The network on `device`: fused GEMMs and the attentions, see the module's docstring."""
    net: Any = model
    for m in cast("list[Any]", list(model.modules())):
        if isinstance(m, Mlp):
            override(m, blocks.mlp)
        elif isinstance(m, MLP):
            override(m, blocks.head)
        elif isinstance(m, SwinNMP):
            m.attn.table = blocks.table(m.attn)
            m.qkv.weight.data = F.pad(m.qkv.weight.data, (0, 1))
            override(m, _swin)
        elif isinstance(m, BasicAttention):
            blocks.fuse_self_edges(m)
        elif isinstance(m, CSWinNMP):
            # `get_v` runs on each stripe alone: only its taps along the stripe read something
            m.attns[0].get_v.weight.data[..., 0::2] = 0
            m.attns[1].get_v.weight.data[..., 0::2, :] = 0
            blocks.fuse_stripes(m)
        elif isinstance(m, Inference):  # the refinement too
            override(m, _tokens, "_tokens")
            override(m, _layers, "_layers")
    p = net.dpn.propagation
    blocks.fuse_lines(net.dpn, p.cost_encoder)
    p.proj.weight.data = F.pad(p.proj.weight.data, (0, 1))
    override(net.dpn, _proposals)
    override(net, _nmrf)
    override(net, blocks.features, "extract_feature")
    net.layers, net.statistics = backbone_layers, torch.full((2, 3), 127.5, device=device)


@torch.no_grad()
def prepare_kernels(model: NMRF, device: torch.device) -> NMRF:
    """The portable float16 preparation plus the fused window attention, convs, MLPs and norms.

    Raises:
        KernelUnavailableError: The `fastbb` or `stereo_ops` kernels cannot be loaded for `device`.
        BackendUnavailableError: A window geometry does not fit the kernel on `device` (the reason says which).
    """
    fastbb.load(device)
    stereo_ops.load(device)
    prepare(model, half=True)
    candidates = max(getattr(m, "num_proposals", 1) for m in model.modules())
    for m in model.modules():
        if isinstance(m, WindowAttention) and (
            reason := fastbb.win_rpe_attn_reason(device, ws=m.window_size[0], n=candidates)
        ):
            msg = f"NMRF kernels: {reason}"
            raise BackendUnavailableError(msg)
    # fp16 weights: autocast would cast every fp32 conv / linear weight (and LN16 its affine) on each call
    for m in model.modules():
        if isinstance(m, LN16):
            m.weight.data, m.bias.data = m.weight.data.half(), m.bias.data.half()
        elif isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            m.half()
    model.to(device)
    fuse_nmrf_encoder(model)
    _fuse_layers(model, device)
    cudnn_hacc.load(device)
    cudnn_hacc.route_convs(model.modules())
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
