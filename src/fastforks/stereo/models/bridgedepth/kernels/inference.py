"""Kernels inference path for BridgeDepth (general: any input size, no per-size compilation / tuning).

The portable path (`net/inference.py`: float16 autocast, float16 LayerNorms) on our kernels:
  - every window attention (candidates of a pixel, 6 x 6 cells x 2 candidates, refinement 4 x 4 x 1, and between the
    stereo and the mono map) as one fused kernel (`fastbb` `win_rpe_attn`, `win_rpe_cross`): logits with the
    relative-position embeddings on q / k / v, mask, online softmax and the output in one pass, fp32 math, straight from
    the projections' maps (no shift, window or padding copies)
  - q, k and v of a layer as one GEMM; a LayerNorm writes in front of the embedding or context its projection reads too
  - the stripe attention of the proposal network on `flash_hacc`, the rows in place
  - the group correlation volume and the features of the disparity hypotheses on `stereo_ops`
  - the Depth Anything V2 ViT of the mono branch as the fp16 DINOv2 of `fastforks.shared.depth_anything_v2`
    (`use_fast_vit`: fused GEMMs, flash attention)
  - every conv on the fused conv (`cudnn_hacc.route_convs`), the DPT heads' ReLUs and residual adds in its epilogue, as
    those of the MLPs and of the ConvNeXt encoder's blocks in the GEMMs'
  - the stereo encoder's instance norms on the `fastbb` norm kernels, fp16 channels-last with the ReLUs and residual
    adds fused (`fastforks.shared.instance_norm.fuse_nmrf_encoder`; Scene Flow 994 x 1482 352 -> 335 ms)
  - the 31 channels of the disparity's embedding zero-padded to 32
"""

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.half import half_forward
from fastforks._core.patch import override
from fastforks._optimize.conv_ops import GELU
from fastforks.kernels import cudnn_hacc, dpt_fused, fastbb, stereo_ops
from fastforks.shared.depth_anything_v2 import use_fast_vit
from fastforks.shared.instance_norm import backbone_layers, fuse_nmrf_encoder
from fastforks.stereo.models.nmrf.kernels import blocks
from fastforks.stereo.models.nmrf.kernels.blocks import fused, joined

from ..net.backbone import ConvNextDPT
from ..net.blocks import CrossAttention, CrossBlock
from ..net.bridgedepth import BridgeDepth
from ..net.convnext import CNBlock
from ..net.dpn import DPN
from ..net.inference import LN16, forward, prepare
from ..net.mono import DepthAnything
from ..net.nmp import (
    Attention,
    CSWinNMP,
    Head,
    Mlp,
    Propagation,
    SwinNMP,
    WindowAttention,
)
from ..net.nmrf import NMRF

if TYPE_CHECKING:
    from fastforks._core.metal import MetalLibrary


class KernelsWindowAttention(nn.Module):
    """WindowAttention.forward(x, attn_mask) with the attention on a kernel like `fastbb.win_rpe_attn` (head_dim 32)."""

    table: torch.Tensor

    def __init__(self, a: WindowAttention, attn: Callable[..., torch.Tensor]) -> None:
        """`attn`: a kernel with the signature of `fastbb.win_rpe_attn` (the Metal one)."""
        super().__init__()
        self.attn = attn
        self.ws, self.heads, self.scale = a.window_size[0], a.num_heads, a.scale
        self.qkv, self.proj = a.qkv, a.proj
        self.register_buffer("table", blocks.table(a), persistent=False)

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


def _swin(self: SwinNMP, x: torch.Tensor, pos_embed: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
    return blocks.swin(self, self.attn.qkv, self.attn.proj, x, pos_embed, attn_mask)


def _cross(
    self: CrossBlock,
    x: torch.Tensor,
    context: torch.Tensor,
    x_pos: torch.Tensor | None = None,
    context_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    """`CrossBlock.forward`."""
    m: Any = self
    a = m.attn
    q = fused(a.projq, m.norm1(x) if x_pos is None else joined(m.norm1, x, x_pos))
    kv = fused(a.projkv, m.norm_y(context) if context_pos is None else joined(m.norm_y, context, context_pos))
    ws = a.window_size[0], int(a.window_size[0] * a.stride)
    x = fused(a.proj, fastbb.win_rpe_cross(q, kv, a.table, ws=ws, scale=a.scale), x)
    return blocks.mlp(m.mlp, m.norm2(x), x)


def _propagate(
    self: Propagation, volume: torch.Tensor, label_seed: torch.Tensor, context: torch.Tensor, geo_prior: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`Propagation.forward` of a `blocks.volume`."""
    return blocks.propagate(self, self.corr_encoder, volume, label_seed, context, geo_prior)


def _proposals(
    self: DPN, volume: torch.Tensor, context: torch.Tensor, depth_prior: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`DPN.forward` of a `blocks.volume`."""
    m: Any = self
    prob, seeds = blocks.proposals(m, volume)
    context = self.proj(context).permute(0, 2, 3, 1).contiguous()
    tgt, seeds = m.propagation(volume, seeds, context, self.prior_proj(depth_prior))
    return prob, F.relu(self.prop_head(tgt).view(*seeds.shape) + seeds)


def _hypotheses(
    self: NMRF,
    proposal: torch.Tensor,
    fmap1: torch.Tensor,
    fmap2: torch.Tensor,
    fmap1_gw: torch.Tensor,
    fmap2_gw: torch.Tensor,
    normalizer: float = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`NMRF.construct_hypothesis_embedding`."""
    b, _, h, w = fmap1.shape
    k = stereo_ops.load(fmap1.device)
    x = self.ffn(stereo_ops.hypotheses(k, (fmap1, fmap2), (fmap1_gw, fmap2_gw), proposal))
    return x, blocks.embedding(proposal.view(b, h, w, -1), normalizer)


def _convnext_layers(self: Any, x: torch.Tensor) -> list[torch.Tensor]:  # noqa: ANN401 - a `ConvNextDPT`
    """`ConvNextDPT.forward` behind its scaling of the images, channels-last throughout."""
    s, maps = self.scratch, []
    for i, stage in enumerate(self.features):
        x = stage(x)
        if i % 2:
            maps.append(self.norms[i // 2](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
    high, middle, low = (rn(x) for rn, x in zip((s.layer1_rn, s.layer2_rn, s.layer3_rn), maps, strict=True))
    del maps
    x = s.refinenet2(s.refinenet3(low, size=middle.shape[2:]), middle, size=high.shape[2:])
    x = s.refinenet1(x, high)
    return [x, F.avg_pool2d(x, kernel_size=2, stride=2)]


def _convnext_block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `CNBlock`, its LayerScale in the last layer
    conv, _, norm, up, _, down, _ = self.block
    y = fused(down, fused(up, norm(conv(x).permute(0, 2, 3, 1)), act=GELU), x.permute(0, 2, 3, 1))
    return y.permute(0, 3, 1, 2)


def _infer(self: DepthAnything, image: torch.Tensor) -> torch.Tensor:
    return self(image)  # fp16: the next conv's input


def _nmrf(self: NMRF, inputs: dict[str, torch.Tensor]) -> dict[str, Any]:
    """`NMRF.forward`."""
    left, right = self.extract_feature(inputs["img1"], inputs["img2"])
    volume = blocks.volume(left[0], right[0], self.max_disp // 8, self.dpn.cost_group)
    prob, labels = self.dpn(volume, left[0], inputs["depth_prior"])
    del volume
    return {
        "prob": prob,
        "proposal": labels.reshape(inputs["img1"].shape[0], -1, self.num_proposals),
        "fmap1_concat_list": [self.concatconv(x) for x in left],
        "fmap2_concat_list": [self.concatconv(x) for x in right],
        "fmap1_gw_list": [self.gw(x) for x in left],
        "fmap2_gw_list": [self.gw(x) for x in right],
    }


def _fuse_dpn(dpn: Any) -> None:  # noqa: ANN401 - a `DPN` on the device
    p = dpn.propagation
    blocks.fuse_lines(dpn, p.corr_encoder)
    corr, pos, prior = p.proj.weight.split([p.embed_dim // 2, 31, p.embed_dim // 2], 1)
    p.proj.weight.data = F.pad(torch.cat((corr, prior, pos), 1), (0, 1))
    override(dpn, _proposals)
    override(p, _propagate)


def _fuse_layers(model: BridgeDepth) -> None:
    """The network on `model`'s device: fused GEMMs and the attentions, see the module's docstring."""
    nmrf: Any = model.stereo_encoder
    device = nmrf.dpn.prop_head.layers[0].weight.device
    for m in cast("list[Any]", list(model.modules())):
        if isinstance(m, WindowAttention | CrossAttention):
            m.table = blocks.table(m)
        if isinstance(m, Mlp):
            override(m, blocks.mlp)
        elif isinstance(m, Head):
            override(m, blocks.head)
        elif isinstance(m, SwinNMP):
            m.attn.qkv.weight.data = F.pad(m.attn.qkv.weight.data, (0, 1))
            override(m, _swin)
        elif isinstance(m, CrossBlock):
            for layer in (m.attn.projq, m.attn.projkv):
                layer.weight.data = F.pad(layer.weight.data, (0, -layer.weight.shape[1] % 8))
            override(m, _cross)
        elif isinstance(m, Attention):
            blocks.fuse_self_edges(m)
        elif isinstance(m, CSWinNMP):
            blocks.fuse_stripes(m)
        elif isinstance(m, CNBlock):
            scale, down = m.layer_scale.flatten(), m.block[5]
            down.weight.data = (down.weight.float() * scale[:, None]).half()
            down.bias.data = (down.bias.float() * scale).half()
            override(m, _convnext_block)
    _fuse_dpn(nmrf.dpn)
    override(nmrf, _nmrf)
    override(nmrf, blocks.features, "extract_feature")
    override(nmrf, _hypotheses, "construct_hypothesis_embedding")
    override(model.mono, _infer, "infer")
    if isinstance(nmrf.backbone, ConvNextDPT):
        nmrf.layers, scale = _convnext_layers, (nmrf.backbone.mean, nmrf.backbone.std)
    else:
        nmrf.layers, scale = backbone_layers, (torch.full((3,), 127.5),) * 2
    nmrf.statistics = torch.stack([t.flatten() for t in scale]).to(device)


@torch.no_grad()
def prepare_kernels(model: BridgeDepth, device: torch.device) -> BridgeDepth:
    """On the host: the portable float16 preparation plus the fused layers and the fp16 DINOv2.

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
            msg = f"BridgeDepth kernels: {reason}"
            raise BackendUnavailableError(msg)
    fast = use_fast_vit(model.mono.pretrained, fused=dpt_fused.load(device))
    # fp16 weights: autocast cast every conv / linear weight and `LN16` every LayerNorm weight to fp16 on each call
    # (about 1100 copies); the casts are the same values, so the disparity is bit-identical
    for m in model.modules():
        if isinstance(m, LN16):
            m.weight.data, m.bias.data = m.weight.data.half(), m.bias.data.half()
        elif isinstance(m, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
            m.half()
    fuse_nmrf_encoder(model.stereo_encoder)
    model.to(device)
    fast.pos_fp32 = fast.pos_fp32.to(device)  # not a registered submodule
    _fuse_layers(model)
    cudnn_hacc.load(device)
    cudnn_hacc.route_convs(model.modules())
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
