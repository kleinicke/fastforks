"""BEN2 runners: weights -> network and the portable / kernels forward passes.

Inference as the authors' `BEN_Base.inference`: the image resized to `size x size` (upstream: PIL Lanczos on the
8-bit image; here bicubic, antialiased, on the float image), ImageNet normalisation, the network's mask, resized back
to the image size (bilinear) and min-max normalised per image (upstream then rounds it to 8 bits).

`portable`: upstream's modules in plain PyTorch, fp32 or fp16 weights and activations (the authors run fp16 autocast
on CUDA), SDPA attention (Swin windows and the decoder's cross-attention). `kernels`: fp16 channels-last; every conv
runs as a cuDNN fp16-accumulate graph (`cudnn_hacc`) with an fp32 bias epilogue, the GEMMs accumulate in fp16 and the
InstanceNorms run as one pass each (`shared.cnn_kernels`); the two nearest 2x upsamplings and the convs after them
run as stride-2 transposed convs (`up_deconv`); the fixed-size network replays a CUDA graph (one or two images per
call) when `cuda_graphs` is enabled. It is opt-in because the modest replay benefit at 1024x1024 comes with a
larger reserved memory footprint.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate
from fastforks.kernels import attn128, bilinear_cl, cudnn_hacc, swin_attn, vit_gemm, window_norm
from fastforks.matting._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap, swin_v1
from fastforks.shared.cnn_kernels import CL, prepare_generic, up_deconv
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunableImageGraph

from .net.ben2 import INTERPOLATE, BEN_Base
from .params import Params

if TYPE_CHECKING:
    from fastforks.matting._runner import Context


def _cpu_net(ctx: Context) -> BEN_Base:
    net = BEN_Base()  # the skeleton of the MLX conversion cache too
    net.load_state_dict(ctx.state_dict())
    return net.eval()


# the Swin windows (144 tokens, a bias mask) on the memory-efficient kernel, the decoder's attention on the runner's
# cuDNN-first order (1080p, RTX 5060 Ti, Windows: windows 9.3 -> 7.6 ms; the decoder on memory-efficient 8.9 -> 22 ms)
_SWIN_SDPA = "efficient,cudnn,math"
_TINY = 1e-8  # fixed: our floor of the normalisation divisors (constant image / map: not 0 / 0)


def _attn128(mha: torch.nn.MultiheadAttention) -> None:
    """Run a single-head d = 128 `MultiheadAttention` (eval, sequence first) on attn128.

    The projections are PyTorch's (`_in_projection_packed`, the output linear); the kernel reads k and v as views of
    the packed kv projection (PyTorch copies them). Weights requested or other inputs: the module's own forward.
    """
    e, w, b, out = mha.embed_dim, mha.in_proj_weight, mha.in_proj_bias, mha.out_proj
    forward = mha.forward

    def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *, need_weights: bool = True):  # noqa: ANN202
        if need_weights or query.dim() != 3 or query.dtype != torch.float16 or not query.is_cuda:  # noqa: PLR2004
            return forward(query, key, value, need_weights=need_weights)
        if key is value:
            q, kv = F.linear(query, w[:e], b[:e]), F.linear(key, w[e:], b[e:])
            k, v = kv[..., :e], kv[..., e:]
        else:
            q, k, v = map(F.linear, (query, key, value), w.chunk(3), b.chunk(3))
        o = attn128.attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))  # [B, L, 128] views
        return F.linear(o.transpose(0, 1), out.weight, out.bias), None

    mha.forward = attention  # ty: ignore[invalid-assignment] - an instance patch with the call signature it replaces


class _Matting(TunableImageGraph, Runner):
    """Resize, normalise, network, sigmoid, resize back, min-max."""

    Params = Params
    net: BEN_Base
    dtype: torch.dtype

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        s = self.ctx.params.size
        x = F.interpolate(image, (s, s), mode="bicubic", align_corners=False, antialias=True)
        y = self._net(scale(x, self.ctx.io).to(self.dtype)).float().sigmoid()
        y = F.interpolate(y, image.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        lo, hi = y.amin((1, 2), keepdim=True), y.amax((1, 2), keepdim=True)
        return {"alpha": (y - lo) / (hi - lo).clamp_min(_TINY)}

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> alpha `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image, None)["alpha"])


class Portable(_Matting):
    """Upstream's modules in plain PyTorch, float32 or float16 (SDPA attention)."""

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        self.net = _cpu_net(ctx).to(ctx.device, self.dtype)


class Kernels(_Matting):
    """fp16 channels-last network, cuDNN fp16-accumulate convs and GEMMs, InstanceNorm kernels, a CUDA graph."""

    def __init__(self, ctx: Context) -> None:
        """Build the network and convert its convs and norms."""
        super().__init__(ctx)
        net = _cpu_net(ctx).to(ctx.device)
        # the two nearest 2x + conv stages as transposed convs (1024 input, RTX 5060 Ti: 88.2 -> 81.7 ms)
        net.up_deconv1, net.up_deconv2 = up_deconv(net.upsample1[0]), up_deconv(net.upsample2[0])
        prepare_generic(net, ctx.device)  # no BatchNorm to fuse: convs + InstanceNorms
        window_norm.load(ctx.device)
        bilinear_cl.load(ctx.device)  # the decoder's channels-last bilinear resizes (`_eager`)
        attn = swin_attn if "swin_attn" in ctx.card.kernel_libs_on(ctx.device) else None
        swin_v1.fast(net.backbone, sdpa_auto=_SWIN_SDPA, gemm=vit_gemm.load(ctx.device), norm=window_norm, attn=attn)
        net.backbone._out_channels_last = True  # noqa: SLF001 - the decoder convs read the Swin outputs channels-last
        if "attn128" in ctx.card.kernel_libs_on(ctx.device):  # the decoder's single-head d = 128 cross-attention
            for m in net.modules():
                if isinstance(m, torch.nn.MultiheadAttention) and m.embed_dim == attn128.HEAD_DIM and m.num_heads == 1:
                    _attn128(m)
        self.dtype = torch.float16
        self.net = net
        self.graphs = SmallShapeGraphs(
            self._eager,
            pixels=2**21,
            enabled=ctx.params.cuda_graphs,
            capture_warmup=sys.platform != "linux" or cudnn_hacc.BUILD_AFTER > 0,
        )

    def _eager(self, x: torch.Tensor) -> torch.Tensor:
        token = INTERPOLATE.set(bilinear_cl.interpolate)
        try:
            return self.net(x.contiguous(memory_format=CL))
        finally:
            INTERPOLATE.reset(token)

    def _net(self, x: torch.Tensor) -> torch.Tensor:
        with fp16_accumulate():  # the Swin and decoder GEMMs (1080p 102 -> 96 ms, golden error unchanged)
            return self.graphs(x)

    def release_graphs(self) -> None:
        """Release captured activation buffers."""
        self.graphs.release()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
