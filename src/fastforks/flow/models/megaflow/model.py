"""MegaFlow runners: weights -> network and the portable / kernels forward passes of a pair.

Upstream `MegaFlow.forward` on the pair as a two-frame video (`num_reg_refine` = `iters`): the frames are resized to
width 952 (`fix_width`) for the DINOv2 + alternating-attention aggregator, a DPT head fuses four of its layers with
the ResNet CNN's features into 128-channel features, a global softmax correlation gives the initial flow, and
`iters` RAFT-style updates on 9 x 9 local correlations of the CNN's 1/4 features refine it (convex 4x upsampling).

float32 runs the upstream modules. The float16 path (`_Fast`): aggregator in pure fp16 with q / k LayerNorm + 2D
RoPE fused as in the VGGT port (only the four layers the head reads are kept), head, CNN and update block in fp16
channels-last, the global correlation as one fp32 attention (values: the pixel grid centred on the image, so no
`[HW, HW]` matrix), the local correlation in pixel chunks (no `[HW, C, 81]` window tensor), the temporal attention
of the update block as what it is on a pair (a length-1 sequence: `proj(v)`), no `torch.cuda.empty_cache()` per
iteration. Kernels: the head-dim-64 flash kernel and the shared fast DINOv2, fused GEMMs and
convolutions and the correlation windows computed on the fly (`raft_flow`).
"""

from __future__ import annotations

import contextlib
import functools
import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import check_fits, load_strict
from fastforks._core.patch import override
from fastforks._core.sampling import grid_sample
from fastforks._core.upload import device_tensor
from fastforks.flow._raft import convnext_mlp, coords_grid, fuse_convnext, kernel_flow_lookup
from fastforks.flow._runner import Forward, Runner, encoded_pairs
from fastforks.kernels import gmflow_match
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_batchnorms
from fastforks.shared.cuda_graphs import TunablePairGraph
from fastforks.shared.qk_affine import RotaryKernels, RotaryViT, token_positions
from fastforks.shared.sine_position import add_uv_position_, eager_uv

from .net.layer import BasicBlock
from .net.megaflow import MegaFlow, slice_expand_and_flatten
from .net.model_utils import create_uv_grid, position_grid_to_embed, upsample_flow_with_mask
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from fastforks.flow._runner import Context
    from fastforks.kernels.dpt_fused import DptFused

PATCH = 14  # fixed: the ViT patch size
WIDTH = 952  # fixed: upstream `fix_width`, the aggregator's trained input width
LAYERS = (4, 11, 17, 23)  # fixed: the aggregator layers the flow head reads
RADIUS = 4  # fixed: trained with a local correlation window 9 x 9
UP = 4  # fixed: trained with refinement at 1/4 resolution, convex 4x upsampling
CHUNK = 8192  # fixed: memory bound; pixels per local-correlation chunk of the portable fp16 path

_Frames = tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]  # resized frames, patch tokens, CNN features


def _net(ctx: Context) -> MegaFlow:
    direct = ctx.device.type == "cuda" and ctx.dtype == "float16"
    with torch.device("meta") if direct else contextlib.nullcontext():
        net = MegaFlow(fuse_cnn=True, use_temporal_attn=True, fix_width=True)  # upstream `from_pretrained`
    sd = ctx.state_dict()
    checkpoint = f"{ctx.variant.ref} checkpoint"
    check_fits(net.state_dict(), sd, checkpoint)
    if direct:
        load_strict(net, sd, checkpoint, assign=True)
        fold_batchnorms(net.backbone)
        return net.eval().requires_grad_(requires_grad=False).to(device=ctx.device, dtype=torch.float16)
    net.load_state_dict(sd)
    return net.eval().requires_grad_(requires_grad=False).to(ctx.device)


def _pos_embed(self: nn.Module, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:  # noqa: N803 - upstream names
    """Upstream `FlowFeature._apply_pos_embed` with the table in fp32 and the sum in `x`'s dtype (upstream promotes)."""
    del self
    if eager_uv(x):
        return add_uv_position_(x, W / H, ratio, coord_dtype=torch.float32)
    pe = create_uv_grid(x.shape[-1], x.shape[-2], aspect_ratio=W / H, dtype=torch.float32, device=x.device)
    pe = position_grid_to_embed(pe, x.shape[1]) * ratio
    return x + pe.permute(2, 0, 1)[None].to(x.dtype)


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`softmax(q k^T / sqrt(C)) v` as one fp32 SDPA call, the two values padded to 8 channels."""
    return F.scaled_dot_product_attention(q.float()[:, None], k.float()[:, None], F.pad(v, (0, 6))[:, None])[
        :, 0, :, :2
    ]


def global_flow(f0: torch.Tensor, f1: torch.Tensor, attend: Callable[..., torch.Tensor] = _attend) -> torch.Tensor:
    """Upstream `global_correlation_softmax`: `softmax(f0 f1^T / sqrt(C)) (grid - centre)`.

    The values are the pixel grid minus the image centre (softmax rows sum to 1, so the centre cancels): smaller
    magnitudes than upstream's grid.
    """
    b, _, h, w = f0.shape
    g = coords_grid(1, h, w, f0.device)[0].flatten(1).t()  # [HW, 2]
    g = g - device_tensor([(w - 1) / 2, (h - 1) / 2], device=g.device)
    o = attend(f0.flatten(2).transpose(1, 2), f1.flatten(2).transpose(1, 2), g.expand(b, -1, -1))
    return (o - g).transpose(1, 2).reshape(b, 2, h, w)


def _window(device: torch.device) -> torch.Tensor:
    """The 81 offsets `[81, 2]` (dx, dy) in upstream's channel order: channel `a * 9 + b` is (b - 4, a - 4)."""
    r = torch.arange(-RADIUS, RADIUS + 1, device=device, dtype=torch.float32)
    dy, dx = torch.meshgrid(r, r, indexing="ij")
    return torch.stack([dx, dy], -1).view(-1, 2)


def local_corr(f0: torch.Tensor, f1: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Upstream `local_correlation_with_flow` (radius 4) in pixel chunks: `[B, 81, H, W]` in `f0`'s dtype.

    Sampling in fp32 (upstream: grid_sample of fp32 features at fp32 coordinates), one chunk of `CHUNK` pixels'
    windows at a time instead of the whole `[B, C, HW, 81]` tensor.
    """
    b, c, h, w = f0.shape
    xy = (coords_grid(b, h, w, flow.device) + flow.float()).flatten(2).transpose(1, 2)  # [B, HW, 2]
    norm = device_tensor([2 / (w - 1), 2 / (h - 1)], device=flow.device)
    win = _window(flow.device)
    f1f = f1.float()
    a = f0.flatten(2).transpose(1, 2)  # [B, HW, C]
    out = []
    for s in range(0, h * w, CHUNK):
        g = (xy[:, s : s + CHUNK, None] + win) * norm - 1  # [B, m, 81, 2]
        wf = grid_sample(f1f, g, padding_mode="zeros", align_corners=True)  # [B, C, m, 81]
        out.append((torch.einsum("bcmk,bmc->bmk", wf, a[:, s : s + CHUNK].float()) / math.sqrt(c)).to(f0.dtype))
        del wf
    return torch.cat(out, 1).view(b, h, w, -1).permute(0, 3, 1, 2)


def _fold_attention(a: Any) -> nn.Linear:  # noqa: ANN401 - vendored attention
    """`proj(v)`, the attention over a sequence of length 1, as one linear layer."""
    c = a.proj.in_features
    v, bias = (x.data[2 * c :].float() for x in (a.qkv.weight, a.qkv.bias))
    w = a.proj.weight.data.float()
    out = nn.Linear(c, c, device="meta")
    out.weight, out.bias = nn.Parameter(w @ v), nn.Parameter(w @ bias + a.proj.bias.data)
    return out.requires_grad_(requires_grad=False)


def _temporal(blk: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - vendored Block
    """The update block's temporal-attention `Block` on a pair (`_fold_attention`)."""
    t = x.permute(0, 2, 3, 1)  # NHWC (a view of a channels-last tensor)
    t = t + blk.attn(blk.norm1(t))
    t = t + blk.mlp(blk.norm2(t))
    return t.permute(0, 3, 1, 2)


def _temporal_fused(blk: Any, x: torch.Tensor, *, gemms: DptFused) -> torch.Tensor:  # noqa: ANN401 - vendored Block
    """`_temporal` in three GEMMs."""
    t = x.permute(0, 2, 3, 1)
    y = blk.norm1(t).flatten(0, 2)
    t = gemms.gemm(y, blk.attn.weight, blk.attn.bias, res=t.reshape(y.shape)).view(t.shape)
    return convnext_mlp(gemms, t.permute(0, 3, 1, 2), blk.norm2(t), blk.mlp.fc1, blk.mlp.fc2)


class _Fast(TunablePairGraph, RotaryViT, Runner):
    """float32: the upstream modules; float16: the fused fp16 path (see the module docstring)."""

    dtypes = ("float32", "float16")
    Params = Params
    dinov2 = "patch_embed"
    attend: Callable[..., torch.Tensor] = staticmethod(_attend)

    def __init__(self, ctx: Context) -> None:
        """Build the network; for float16 convert it."""
        super().__init__(ctx)
        self.net = net = _net(ctx)
        self.fp16 = ctx.dtype == "float16"
        a: Any = net.frame_blocks[0].attn  # vendored attention (head_dim, rope)
        u = net.refine
        if (
            a.head_dim != 64  # noqa: PLR2004 - fused qk path
            or a.rope is None
            or list(net.aa_order) != ["frame", "global"]
            or net.aa_block_size != 1
            or tuple(net.flow_head.intermediate_layer_idx) != LAYERS
            or not all(
                isinstance(b.ls1, nn.Identity) and isinstance(b.ls2, nn.Identity) for b in u.temporal_attn_refine
            )
        ):
            msg = "MegaFlow fast path: unexpected network structure"
            raise ValueError(msg)
        self.lookup: Callable[..., torch.Tensor] | None = None
        if not self.fp16:
            return
        for block in u.temporal_attn_refine:
            block.attn = _fold_attention(block.attn)
        self.temporal: Callable[..., torch.Tensor] = _temporal
        net.half()
        for m in (net.flow_head, net.backbone, net.refine_proj, net.refine):
            m.to(memory_format=torch.channels_last)
        override(net.flow_head, _pos_embed, "_apply_pos_embed")
        self.adjacent = self._adjacent

    # ------------------------------------------------------------------------------------------------ aggregator
    def aggregate(self, pt: torch.Tensor, b: int, rows: int) -> list[torch.Tensor | None]:
        """Upstream `extract_feature` in fp16 on patch tokens `[B*2, N, C]`: the tokens of `LAYERS` (others `None`)."""
        net: Any = self.net
        s, c = pt.shape[0] // b, pt.shape[-1]
        tokens = torch.cat([slice_expand_and_flatten(net.register_token, b, s), pt], 1)
        p = tokens.shape[1]
        pos = token_positions(net, b * s, rows, WIDTH // PATCH, pt.device)
        tf, tg = self.rope_tables(net.rope, pos, b)
        out: list[torch.Tensor | None] = [None] * len(net.frame_blocks)
        for i in range(max(LAYERS) + 1):
            tokens = self.block(net.frame_blocks[i], tokens.view(b * s, p, c), tf)
            # The global block produces new tokens, so the frame view stays valid until concatenation.
            fr = tokens.view(b, s, p, c) if i in LAYERS else None
            tokens = self.block(net.global_blocks[i], tokens.view(b, s * p, c), tg)
            if fr is not None:
                out[i] = torch.cat([fr, tokens.view(b, s, p, c)], -1)
        return out

    # ------------------------------------------------------------------------------------------------ refinement
    def correlate(self, f0: torch.Tensor, f1: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """The local correlation of `f0` against `f1` as a function of the flow."""
        return functools.partial(local_corr, f0, f1)

    def update(
        self, h: torch.Tensor, inp: torch.Tensor, corr: torch.Tensor, flow: torch.Tensor, *, last: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Upstream `RAFTUpdateBlock.forward` on a pair -> (hidden state, flow update, upsampling mask if `last`)."""
        u: Any = self.net.refine
        # Channels-last flow: the encoder's output cat and the block inputs stay channels-last like the other operands
        # (an NCHW flow made every `cat` NCHW, and each block's depthwise conv copied its 384-channel input back).
        mf = u.encoder(flow.to(torch.float16, memory_format=torch.channels_last), corr)
        for blk, ta in zip(u.refine, u.temporal_attn_refine, strict=True):
            h = self.temporal(ta, blk(torch.cat([h, inp, mf], 1)))
        return h, u.flow_head(h), 0.25 * u.mask(h) if last else None

    def encode(self, x: torch.Tensor) -> _Frames:
        """What the frames `[N, 3, H, W]` need of themselves alone."""
        net: Any = self.net
        h, w = x.shape[-2:]
        rh = round(h * WIDTH / w / PATCH) * PATCH  # upstream fix_width
        xr = F.interpolate(x, (rh, WIDTH), mode="bilinear", align_corners=True)
        # Run the full-size CNN before retaining the transformer's intermediate tokens.
        cnn = net.backbone(x.half().contiguous(memory_format=torch.channels_last))
        return xr, self.patch_tokens(xr.half()), cnn

    def _adjacent(self, frames: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """The flow between consecutive frames `[1, 3, H, W]`; each is encoded once."""

        def encode(a: torch.Tensor, b: torch.Tensor) -> tuple[_Frames, _Frames]:
            nonlocal size
            size = tuple(a.shape[-2:])
            xr, tokens, cnn = self.encode(torch.cat([a, b]))
            first, second = ((xr[i], tokens[i], [c[i] for c in cnn]) for i in (slice(1), slice(1, 2)))
            return first, second

        def retain(x: _Frames) -> _Frames:
            return x[0].clone(), x[1].clone(), [c.clone() for c in x[2]]

        size: tuple[int, ...] = ()
        for a, b in encoded_pairs(frames, encode, retain):
            cnn = [torch.cat(c) for c in zip(a[2], b[2], strict=True)]
            yield self.match((torch.cat([a[0], b[0]]), torch.cat([a[1], b[1]]), cnn), size, self.ctx.params.iters)[0]
            del a, b, cnn

    def match(self, frames: _Frames, size: tuple[int, ...], iters: int) -> torch.Tensor:
        """The flow `[B, 2, H, W]` (fp32) of encoded pairs of `size` images, the two frames of a pair adjacent."""
        net: Any = self.net
        xr, tokens, cnn = frames
        h, w = size
        b, rh = len(xr) // 2, xr.shape[-2]
        toks = self.aggregate(tokens, b, rh // PATCH)
        feats = net.flow_head(
            toks, images=xr.view(b, 2, 3, rh, WIDTH), patch_start_idx=net.patch_start_idx, cnn_features=cnn
        )
        del xr, tokens, toks, frames
        f0 = feats[:, 0]
        hf, wf = f0.shape[-2:]
        flow = global_flow(f0, feats[:, 1], self.attend)
        h4, w4 = h // UP, w // UP
        flow = F.interpolate(flow, (h4, w4), mode="bilinear", align_corners=True)
        flow = flow * device_tensor([w4 / wf, h4 / hf], device=flow.device).view(1, 2, 1, 1)
        ref = F.interpolate(f0, (h4, w4), mode="bilinear", align_corners=True)
        hid, inp = net.refine_proj(ref).chunk(2, 1)
        c = cnn[-1].view(b, 2, *cnn[-1].shape[1:])
        corr_fn = self.correlate(c[:, 0], c[:, 1])
        del feats, f0, ref, cnn, c
        mask = None
        for i in range(iters):
            hid, delta, mask = self.update(hid, inp, corr_fn(flow), flow, last=i == iters - 1)
            flow = flow + delta.float()
        if mask is None:
            msg = "MegaFlow: iters must be >= 1"
            raise ValueError(msg)
        del hid, inp, corr_fn
        return upsample_flow_with_mask(flow, mask.float(), upsample_factor=UP)

    def forward(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        """Flow `[B, 2, H, W]` of a padded, normalised batch."""
        iters = self.ctx.params.iters
        if self.fp16:
            with torch.autocast(image1.device.type, enabled=False):
                x = torch.stack([image1, image2], 1).flatten(0, 1)
                return self.match(self.encode(x), x.shape[-2:], iters)
        return self.net(torch.stack([image1, image2], 1), num_reg_refine=iters)["flow_preds"][-1][:, 0]

    def _pair_pixels(self, image1: torch.Tensor, _image2: torch.Tensor) -> int:
        b, _, h, w = image1.shape
        rh = round(h * WIDTH / w / PATCH) * PATCH
        return b * max(h * w, rh * WIDTH)

    def _run_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        # The upstream float32 loop empties the CUDA allocator cache, which a graph capture does not allow.
        return super()._run_pair(image1, image2) if self.fp16 else self._forward_pair(image1, image2)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        return {"flow": self.forward(image1, image2)}


class Portable(_Fast):
    """Plain PyTorch: float32 = upstream modules; float16 (CUDA) = the fused fp16 path with SDPA attention."""

    def module(self) -> torch.nn.Module:
        """The network; returns the flow."""
        return Forward(self.net, lambda _net, image1, image2: self.forward(image1, image2))


class Kernels(RotaryKernels, _Fast):
    """Flash attention + fast DINOv2, fused GEMMs and convs, the global matching in one pass, on-the-fly windows."""

    attend = staticmethod(gmflow_match.expected_match)

    def __init__(self, ctx: Context) -> None:
        """Build the network, convert it and bind the kernels."""
        super().__init__(ctx)
        from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - kernels only
        from fastforks.shared.cnn_kernels.raft import prepare_motion  # noqa: PLC0415

        net: Any = self.net
        for m in net.backbone.modules():
            if isinstance(m, BasicBlock):
                override(m, cudnn_hacc.raft_block)
        cudnn_hacc.join_act(net.backbone)
        cudnn_hacc.join_act(net.refine.flow_head)
        for block in net.refine.refine:
            fuse_convnext(block, self.rotary.dpt)
        self.temporal = functools.partial(_temporal_fused, gemms=self.rotary.dpt)
        c1 = net.refine.encoder.convc1  # the kernel's window is x-offset major: transpose the input channels
        side = 2 * RADIUS + 1
        c1.weight.data = c1.weight.data.view(-1, side, side, 1, 1).transpose(1, 2).reshape(c1.weight.shape).contiguous()
        prepare_motion(net.refine.encoder)
        self.route_convs(net.flow_head, net.backbone, net.refine, net.refine_proj)

    def correlate(self, f0: torch.Tensor, f1: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """The windows from the `raft_flow` lookup kernel."""
        return kernel_flow_lookup(f0, f1)

    def module(self) -> torch.nn.Module:
        """No exportable module: kernel launches."""
        return Runner.module(self)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
