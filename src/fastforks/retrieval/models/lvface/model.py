"""LVFace runners: the authors' ViT face encoder (`backbones/vit.py`, bytedance/LVFace) re-implemented for inference.

Inference as the authors' `inference_onnx.py`: an aligned face crop resized to 112 x 112 (bilinear, no antialiasing,
as `cv2.resize`), RGB normalised to `[-1, 1]`; a ViT with 9 x 9 patches (12 x 12 tokens, learned position table, no cls
token, ReLU6 MLP, attention scale `head_dim ** -0.5`), a final LayerNorm, all tokens flattened and projected by
`Linear -> BatchNorm1d -> Linear -> BatchNorm1d` to 512 values, L2-normalised here (the cosine similarity of two
descriptors is their dot product; the authors' code compares the raw features by cosine similarity, the same number).
The training-time token masking is dropped.

`portable`: plain PyTorch, float32 or float16 (SDPA attention). `kernels`: fp16, fused GEMM epilogues, fp16-accumulate
token GEMMs and the network replayed from a CUDA graph (eagerly the fp16 call is launch bound; `Kernels`).
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks._core.half import fp16_accumulate, fp32_accumulate, graph_sized
from fastforks.retrieval._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import GraphCache

from .params import Params

if TYPE_CHECKING:
    from fastforks.retrieval._runner import Context


_PATCH = 9  # fixed: the authors' patch size (the position table and the feature head are sized for 12 x 12 tokens)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu6(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _Mlp(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, _PATCH, _PATCH)


class LVFaceNet(nn.Module):
    """Upstream `VisionTransformer` (eval): `[B, 3, size, size]` -> raw features `[B, dim]`."""

    def __init__(self, p: Params) -> None:
        """Build the network for the variant's `params`."""
        super().__init__()
        tokens = (p.size // _PATCH) ** 2
        self.patch_embed = _PatchEmbed(p.embed)
        self.pos_embed = nn.Parameter(torch.zeros(1, tokens, p.embed))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, p.embed))  # training-time masking only; kept to load strictly
        self.blocks = nn.ModuleList(_Block(p.embed, p.heads) for _ in range(p.depth))
        self.norm = nn.LayerNorm(p.embed)
        self.feature = nn.Sequential(
            nn.Linear(p.embed * tokens, p.embed, bias=False),
            nn.BatchNorm1d(p.embed, eps=2e-5),
            nn.Linear(p.embed, p.dim, bias=False),
            nn.BatchNorm1d(p.dim, eps=2e-5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Raw (not normalised) features."""
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.feature(self.norm(x).flatten(1))


class Portable(Runner):
    """Plain PyTorch, float32 or float16 (SDPA attention)."""

    Params = Params
    dtypes = ("float32", "float16")
    batch = None

    def __init__(self, ctx: Context) -> None:
        """Build the network and load the checkpoint strictly."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        self.net = _network(ctx).to(ctx.device, self.dtype)

    def _features(self, image: torch.Tensor) -> torch.Tensor:
        s = self.ctx.params.size
        x = F.interpolate(image, (s, s), mode="bilinear", align_corners=False)
        return F.normalize(self.net(scale(x, self.ctx.io).to(self.dtype)).float(), dim=-1)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Descriptors `[B, dim]` float32 of `[B, 3, H, W]` RGB in `[0, 1]`."""
        return {"descriptor": self._features(image)}

    def module(self) -> torch.nn.Module:
        """The network with its pre-processing: `[B, 3, H, W]` in `[0, 1]` -> descriptors `[B, dim]`."""
        return Forward(self.net, lambda _net, image: self._features(image))


def _skeleton(p: Params) -> LVFaceNet:
    """The network of `p` without weights."""
    return LVFaceNet(p)


def _network(ctx: Context) -> LVFaceNet:
    """The upstream network with the checkpoint (float32, CPU)."""
    net = _skeleton(ctx.params)
    load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint")
    return net.eval()


_RELU6 = 2  # fixed: the fused GEMM epilogue's ReLU6 code (`fastforks._optimize.conv_ops`)


def _w4(w: torch.Tensor) -> torch.Tensor:
    """A Linear weight `[out, in]` as the fused GEMM's fp16 `[out, in, 1, 1]` channels-last filter."""
    return w.detach().half().reshape(*w.shape, 1, 1).contiguous(memory_format=torch.channels_last)


class Kernels(Portable):
    """fp16: fused GEMM epilogues (`fvm_conv`), fp16-accumulate token GEMMs, the network replayed from a CUDA graph.

    The token GEMMs run `_optimize.conv_ops.lin` (bias / ReLU6 / residual in the epilogue; cuBLAS for the small
    ones inside `graph_sized`, as their graph does), accumulating in fp16; the feature head (one GEMM over all
    `144 x embed` values, its two batch norms folded) accumulates in fp32. Resize and normalisation run eagerly, the
    network and the L2 normalisation from one CUDA graph per batch size (captured on its second call).
    """

    def __init__(self, ctx: Context) -> None:
        """The fp16 network with the fused filters and the folded head; the graph cache."""
        super().__init__(ctx)
        net: Any = self.net
        for blk in net.blocks:
            a, m = blk.attn, blk.mlp
            bufs = {"ff_qkv": _w4(a.qkv.weight), "ff_o": _w4(a.proj.weight)}
            bufs |= {"ff_1": _w4(m.fc1.weight), "ff_2": _w4(m.fc2.weight)}
            for k, v in bufs.items():
                blk.register_buffer(k, v, persistent=False)
        lin1, bn1, lin2, bn2 = net.feature
        with torch.no_grad():
            s1 = bn1.weight.float() / (bn1.running_var.float() + bn1.eps).sqrt()
            t1 = bn1.bias.float() - bn1.running_mean.float() * s1
            s2 = bn2.weight.float() / (bn2.running_var.float() + bn2.eps).sqrt()
            t2 = bn2.bias.float() - bn2.running_mean.float() * s2
            # bn2(lin2(bn1(lin1 x))) = (s2 W2 s1) (W1 x) + s2 W2 t1 + t2: one Linear after lin1
            w2 = lin2.weight.float() * s2[:, None]
            self.head1 = lin1.weight.detach().half()
            self.head2 = (w2 * s1[None]).half()
            self.head2_b = (w2 @ t1 + t2).half()
        self.graphs = GraphCache(self._descriptor, graphs=2, capture_warmup=sys.platform != "linux")

    def _block(self, blk: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a _Block (attributes of nn.Module)
        from fastforks._optimize.conv_ops import lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

        a, m = blk.attn, blk.mlp
        b, n, c = x.shape
        q, k, v = lin(blk.norm1(x), blk.ff_qkv, None).view(b, n, 3, a.heads, c // a.heads).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = lin(o, blk.ff_o, a.proj.bias, res=x)
        y = lin(blk.norm2(x), blk.ff_1, m.fc1.bias, act=_RELU6)
        return lin(y, blk.ff_2, m.fc2.bias, res=x)

    def _descriptor(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised fp16 `[B, 3, size, size]` -> unit descriptors `[B, dim]` float32."""
        net: Any = self.net
        with fp16_accumulate(), graph_sized():
            t = net.patch_embed.proj(x).flatten(2).transpose(1, 2) + net.pos_embed
            for blk in net.blocks:
                t = self._block(blk, t)
            t = net.norm(t).flatten(1)
            with fp32_accumulate():
                f = F.linear(F.linear(t, self.head1), self.head2, self.head2_b)
        return F.normalize(f.float(), dim=-1)

    def _features(self, image: torch.Tensor) -> torch.Tensor:
        s = self.ctx.params.size
        x = scale(F.interpolate(image, (s, s), mode="bilinear", align_corners=False), self.ctx.io).half()
        out = self.graphs.run((x.device, x.shape[0]), x) if x.is_cuda and self.ctx.params.cuda_graphs else None
        return self._descriptor(x) if out is None else out

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool."""
        self.graphs.release()

    def module(self) -> torch.nn.Module:
        """No exportable module: the kernels are not PyTorch operations.

        Raises:
            NotImplementedError: Always (export `mode="portable"`).
        """
        msg = f"{type(self).__name__} has no exportable module"
        raise NotImplementedError(msg)


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
