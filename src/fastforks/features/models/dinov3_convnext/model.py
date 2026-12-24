"""DINOv3 ConvNeXt T/S/B/L in plain PyTorch, with the parameter names of the Hugging Face checkpoints.

Same maths as `transformers` `DINOv3ConvNextModel` in eval: 4 stages (stem conv 4x4 + LayerNorm, then LayerNorm +
conv 2x2 downsampling), blocks = depthwise conv 7x7, LayerNorm, Linear 4x, GELU, Linear, LayerScale, residual.
Outputs as HF: `last_hidden_state` = final LayerNorm of `[mean-pooled token, stage-4 grid tokens]` (stride 32), so the
"cls" token is the pooled token and there are no registers; `pooler_output` = its first token. No `hidden_states`:
HF's per-stage maps have different sizes (not one token grid).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import load_strict
from fastforks.features._runner import Forward, Runner
from fastforks.kernels import torch_ln
from fastforks.shared.convnext_trunk import stem_ln, stem_weights
from fastforks.shared.cuda_graphs import SmallShapeGraphs

from .params import SIZES, Params

if TYPE_CHECKING:
    from fastforks.features._runner import Context

EPS = 1e-6


class _LayerNorm2d(nn.LayerNorm):
    """LayerNorm over the channels of `[B, C, H, W]` (HF `data_format="channels_first"`)."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - nn.LayerNorm's parameter name
        return super().forward(input.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class _Layer(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.depthwise_conv = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.layer_norm = nn.LayerNorm(c, eps=EPS)
        self.pointwise_conv1, self.pointwise_conv2 = nn.Linear(c, 4 * c), nn.Linear(4 * c, c)
        self.gamma = nn.Parameter(torch.empty(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.layer_norm(self.depthwise_conv(x).permute(0, 2, 3, 1))
        y = self.pointwise_conv2(F.gelu(self.pointwise_conv1(y))) * self.gamma
        return x + y.permute(0, 3, 1, 2)


class _Stage(nn.Module):
    def __init__(self, cin: int, cout: int, depth: int, *, stem: bool) -> None:
        super().__init__()
        self.downsample_layers = nn.ModuleList(
            [nn.Conv2d(cin, cout, 4, 4), _LayerNorm2d(cout, eps=EPS)]
            if stem
            else [_LayerNorm2d(cin, eps=EPS), nn.Conv2d(cin, cout, 2, 2)]
        )
        self.layers = nn.Sequential(*(_Layer(cout) for _ in range(depth)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for m in self.downsample_layers:
            x = m(x)
        return self.layers(x)


class ConvNext(nn.Module):
    """`forward(x)`: normalised `[B, 3, H, W]` (multiples of 32) -> `last_hidden_state` `[B, 1 + h * w, C]`."""

    def __init__(self, arch: str) -> None:
        """Uninitialised network (assign a checkpoint with `load_strict(..., assign=True)`)."""
        super().__init__()
        depths, widths = SIZES[arch]
        cins = (3, *widths[:-1])
        self.stages = nn.ModuleList(
            _Stage(ci, co, d, stem=i == 0) for i, (ci, co, d) in enumerate(zip(cins, widths, depths, strict=True))
        )
        self.layer_norm = nn.LayerNorm(widths[-1], eps=EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """HF `last_hidden_state`."""
        for s in self.stages:
            x = s(x)
        t = x.flatten(2).transpose(1, 2)
        return self.layer_norm(torch.cat([t.mean(1, keepdim=True), t], 1))


def _forward(net: ConvNext, x: torch.Tensor) -> torch.Tensor:
    """`ConvNext.forward` with the blocks as functional ops, same maths.

    Small calls are CPU launch bound, and the module calls of a block cost more than its GPU work; the LayerScale +
    residual is one `addcmul` (one fp16 rounding instead of two).
    """
    for st in cast("list[_Stage]", net.stages):
        for m in st.downsample_layers:
            x = m(x)
        for blk in cast("list[_Layer]", st.layers):
            dw, ln, fc1, fc2 = blk.depthwise_conv, blk.layer_norm, blk.pointwise_conv1, blk.pointwise_conv2
            y = F.conv2d(x, dw.weight, dw.bias, padding=3, groups=x.shape[1])
            y = F.layer_norm(y.permute(0, 2, 3, 1), ln.normalized_shape, ln.weight, ln.bias, ln.eps)
            y = F.linear(F.gelu(F.linear(y, fc1.weight, fc1.bias)), fc2.weight, fc2.bias)
            x = torch.addcmul(x, y.permute(0, 3, 1, 2), blk.gamma[:, None, None])
    t = x.flatten(2).transpose(1, 2)
    return net.layer_norm(torch.cat([t.mean(1, keepdim=True), t], 1))


class Portable(Runner):
    """Plain PyTorch (functional blocks): float32, or fp16 weights / activations."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        with torch.device("meta"):  # every tensor is assigned
            net = ConvNext(ctx.params.arch)
        load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint", assign=True)
        self.half = ctx.dtype == "float16"
        self.net = (net.half() if self.half else net).eval().to(ctx.device)
        self.hidden_size, self.num_layers = SIZES[ctx.params.arch][1][-1], 4
        self.num_prefix_tokens, self.num_register_tokens = 1, 0

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        return _forward(self.net, x.half() if self.half else x).float()

    def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Features of a resized, normalised batch (`layers` is always empty: the card has no hidden_states)."""
        del layers
        last = self._run(image)
        return {"last_hidden_state": last, "pooler_output": last[:, 0]}

    def module(self) -> torch.nn.Module:
        """The network: normalised `[B, 3, h, w]` (sides multiples of 32) -> `last_hidden_state` `[B, N, C]`."""
        return Forward(self.net, lambda _net, x: self._run(x))


# CUDA graphs while the call is CPU launch bound: up to this many input pixels (batch x H x W), measured
_GRAPH_PIXELS = 1 << 20  # fixed: launch-bound threshold, measured
_GRAPHS = 4  # fixed: graph cache policy, not architecture


def _h(t: torch.Tensor | None, dev: torch.device) -> torch.Tensor:
    assert t is not None  # noqa: S101 - every conv / norm here has a bias
    return t.detach().half().to(dev)


def _w4(w: torch.Tensor, dev: torch.device) -> torch.Tensor:
    """Linear `[N, K]` or conv weight as a channels-last fp16 conv weight `[N, K, R, S]`."""
    w = w.detach().half()
    return (w[:, :, None, None] if w.dim() == 2 else w).contiguous(memory_format=torch.channels_last).to(dev)  # noqa: PLR2004


def _kernels_layer(blk: _Layer, dev: torch.device) -> tuple[torch.Tensor, ...]:
    """Depthwise `[7, 7, C]` + bias, LayerNorm, fc1, fc2 with the LayerScale folded in (fp32 product, then fp16)."""
    from fastforks._optimize.conv_ops import rsc  # noqa: PLC0415 - kernels mode only

    g = blk.gamma.detach().float()
    fc2 = blk.pointwise_conv2
    dw = _h(rsc(blk.depthwise_conv.weight), dev)
    return (
        dw,
        _h(blk.depthwise_conv.bias, dev),
        _h(blk.layer_norm.weight, dev),
        _h(blk.layer_norm.bias, dev),
        _w4(blk.pointwise_conv1.weight, dev),
        _h(blk.pointwise_conv1.bias, dev),
        _w4(fc2.weight.detach().float() * g[:, None], dev),
        _h(fc2.bias.detach().float() * g, dev),
    )


class Kernels(Runner):
    """fvm_conv kernels on fp16 channels-last activations.

    Depthwise convs on `dw_conv`; stem conv + LayerNorm as one `convnext_trunk.stem_ln` pass (fp32 sums),
    the downsampling convs and the MLP GEMMs as fused convs with bias + GELU, and LayerScale (folded) + residual in the
    epilogue. LayerNorms on `torch_ln`. Small calls (`_GRAPH_PIXELS`) replay a CUDA
    graph per input shape, captured on its second call. Outputs float32.
    """

    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Load the checkpoint, fold LayerScale into the second MLP GEMM, keep fp16 channels-last weights."""
        super().__init__(ctx)
        from fastforks._optimize import conv_ops  # noqa: PLC0415 - fvm_conv only (not `ops`: all fvm_* libraries)
        from fastforks.kernels import fvm_seg  # noqa: PLC0415

        self.ops, self.lin = conv_ops, conv_ops.lin
        self.seg = fvm_seg.load(ctx.device)
        with torch.device("meta"):  # every tensor is assigned
            net = ConvNext(ctx.params.arch)
        load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint", assign=True)
        dev = ctx.device
        self.stages = []
        with torch.no_grad():
            for i, st in enumerate(net.stages):
                dl = list(cast("nn.ModuleList", st.downsample_layers))
                conv, norm = dl if i == 0 else dl[::-1]
                assert isinstance(conv, nn.Conv2d), conv  # noqa: S101 - fixed architecture
                assert isinstance(norm, nn.LayerNorm), norm  # noqa: S101
                w = _w4(conv.weight, dev) if i else stem_weights(conv, dev)
                down = (w, _h(conv.bias, dev), list(conv.stride))
                layers = [_kernels_layer(cast("_Layer", blk), dev) for blk in cast("nn.Sequential", st.layers)]
                self.stages.append((down, (_h(norm.weight, dev), _h(norm.bias, dev)), layers))
            self.final = (_h(net.layer_norm.weight, dev), _h(net.layer_norm.bias, dev))
        self.hidden_size, self.num_layers = SIZES[ctx.params.arch][1][-1], 4
        self.num_prefix_tokens, self.num_register_tokens = 1, 0
        self.graphs = SmallShapeGraphs(self._forward, pixels=_GRAPH_PIXELS, graphs=_GRAPHS)

    def _forward(self, image: torch.Tensor) -> torch.Tensor:
        """fp16 channels-last forward: `[B, 3, H, W]` float32 -> `last_hidden_state` float32."""
        ops, lin = self.ops, self.lin
        x = image
        for i, ((wd, bd, sd), (lw, lb), layers) in enumerate(self.stages):
            if i == 0:
                x = stem_ln(self.seg, x, (wd, bd), (lw, lb), EPS).permute(0, 3, 1, 2)
            else:
                x = torch_ln.norm_rows(x.permute(0, 2, 3, 1), lw, lb, EPS).permute(0, 3, 1, 2)
                x = ops.conv_fused(x, wd, bd, None, [0, 0], sd, 0)
            for dw, dwb, nw, nb, w1, b1, w2, b2 in layers:
                h = torch_ln.norm_rows(ops.dwconv(x, dw, dwb, padding=(3, 3)).permute(0, 2, 3, 1), nw, nb, EPS)
                h = lin(h, w1, b1, act=ops.GELU)
                r = x.permute(0, 2, 3, 1)
                x = lin(h, w2, b2, res=r).permute(0, 3, 1, 2)
        b, c = x.shape[:2]
        t = x.permute(0, 2, 3, 1).reshape(b, -1, c)
        t = torch.cat([t.float().mean(1, keepdim=True).half(), t], 1)
        return torch_ln.norm_rows(t, *self.final, EPS).float()

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self.graphs.release()

    def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Features of a resized, normalised batch (`layers` is always empty: the card has no hidden_states)."""
        del layers
        with torch.autocast("cuda", enabled=False):
            last = self.graphs(image)
        return {"last_hidden_state": last, "pooler_output": last[:, 0]}


class Mlx(Runner):
    """DINOv3 ConvNeXt in MLX with the HF pooled prefix and per-token final norm."""

    batch = None
    Params = Params
    num_prefix_tokens = 1

    def __init__(self, ctx: Context) -> None:
        """Load the verified checkpoint and convert its convolutional trunk."""
        super().__init__(ctx)
        from fastforks.shared.libnet.mlx_cnn import DinoConvNext  # noqa: PLC0415 - optional MLX dependency

        with torch.device("meta"):
            net = ConvNext(ctx.params.arch)
        load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint", assign=True)
        self.hidden_size, self.num_layers = SIZES[ctx.params.arch][1][-1], len(net.stages)
        self.net = DinoConvNext(net, ctx)

    def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Normalised pooled and stride-32 grid tokens."""
        del layers
        last = self.net(image)
        return {"last_hidden_state": last, "pooler_output": last[:, 0]}


RUNNERS = {"portable": Portable, "kernels": Kernels, "portable_mlx": Mlx, "kernels_mlx": Mlx}
