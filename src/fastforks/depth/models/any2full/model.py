"""Any2Full runners: weights -> network and the portable / kernels forward passes.

Both follow upstream `Any2Full.forward` (`resize_mode="resize"`, `init_scailing`): the image is scaled so that its
shorter side is at least `short_side` (518) with both sides rounded up to a multiple of 14 (bicubic, align_corners),
the depth map (nearest) to the same size. Missing depth (0, negative, NaN, inf) enters as zero disparity; the
disparity is normalised by the mean / std of its non-zero values. The network's disparity is fitted to the prompt's
disparity by least squares (scale and shift over the pixels with depth), inverted (disparity clamped to >= 1e-3,
depth to [1e-6, 1e3]) and resampled to the input size (bilinear, align_corners). Upstream fits with `pinverse` and
1e-10 noise; here the closed-form fit (float32, centred sums).
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import latin1_encode, load_strict, numeric_scalar
from fastforks._core.half import pure_half
from fastforks._core.mlx_cast import keep_float32
from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Forward, Runner, scale
from fastforks.depth.models.depth_anything_v2.fused import FusedHead, FusedViT
from fastforks.kernels.dpt_fused import load as load_dpt_fused
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.depth_anything_v2 import fold_layer_scale, sdpa_attention

from .net import GRIDS, PATCH, Any2FullNet, PromptBranch, _pool_matrix

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.depth._runner import Context

_FIT_MIN = 1e-5  # fixed: upstream fits on prompt disparities above this
_DISP_MIN = 1e-3  # fixed: upstream clamps the fitted disparity to 1 / max_depth (1e3)
_DEPTH = (1e-6, 1e3)  # fixed: upstream min_depth / max_depth
_EPS = 1e-8  # fixed: upstream's 1 / (disparity + eps)
EXTRA: dict[tuple[str, str], object] = {  # the released files also pickle the epoch, best RMSE and optimizer state
    ("numpy", "dtype"): np.dtype,
    ("_codecs", "encode"): latin1_encode,
    **{(m, "scalar"): numeric_scalar for m in ("numpy.core.multiarray", "numpy._core.multiarray")},
}


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "vits", "vitb" or "vitl"
    short_side: int  # upstream resize_lower_size: the shorter network side is at least this
    cuda_graphs: bool  # option: kernels replays CUDA graphs for repeated input shapes


def network_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    """Upstream `resize_to_multiple`: scale so the shorter side reaches `short_side`, round both sides up to 14."""
    s = max(short_side / h, short_side / w)
    return int(((h * s + PATCH - 1) // PATCH) * PATCH), int(((w * s + PATCH - 1) // PATCH) * PATCH)


def _net(ctx: Context) -> Any2FullNet:
    assign = (
        ctx.device.type == "cuda"
        and ctx.variant.ref == "any2full-l@1"
        and ctx.user_weights is None
        and ctx.user_state is None
    )
    with torch.device("meta") if assign else nullcontext():
        net = Any2FullNet(ctx.params.arch)
    state = net.checkpoint_keys(ctx.state_dict(key="state_dict", extra=EXTRA))
    if assign:
        # The sparse-depth pooling matrices are deterministic, nonpersistent buffers.
        with torch.device("cpu"):
            for grid in GRIDS[1:]:
                setattr(net.embed, f"pool{grid}", _pool_matrix(grid))
        load_strict(net, state, f"{ctx.variant.ref} checkpoint", assign=True)
    else:
        net.load_state_dict(state)
    return net.eval()


def prepare(
    image: torch.Tensor, prompt: torch.Tensor, short_side: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Image `[B, 3, H, W]` in [0, 1], depth `[B, 1, h, w]` -> network-size image, disparity, normalised disparity."""
    size = network_size(*image.shape[-2:], short_side)
    x = image if tuple(image.shape[-2:]) == size else F.interpolate(image, size, mode="bicubic", align_corners=True)
    d = prompt.float()
    if tuple(d.shape[-2:]) != size:
        d = F.interpolate(d, size, mode="nearest")
    disp = torch.where(torch.isfinite(d) & (d > 0), 1 / (d + _EPS), 0)
    m = disp != 0
    n = m.sum((1, 2, 3), keepdim=True)
    mean = torch.where(n > 0, disp.sum((1, 2, 3), keepdim=True) / n.clamp_min(1), 0)
    var = torch.where(m, (disp - mean) ** 2, 0).sum((1, 2, 3), keepdim=True) / (n - 1).clamp_min(1)
    std = torch.where((n > 1) & (var > 0), var.sqrt(), 1)  # upstream's fallbacks: one value / zero std -> 1
    return x, disp, (disp - mean) / std


def finish(pred: torch.Tensor, disp: torch.Tensor, size: Sequence[int]) -> torch.Tensor:
    """Network disparity `[B, 1, h, w]` + prompt disparity -> metric depth `[B, H, W]` (float32) at the input size."""
    pred = pred.float()
    sel = disp > _FIT_MIN
    n = sel.sum((1, 2, 3), keepdim=True).clamp_min(1)
    pm = torch.where(sel, pred, 0).sum((1, 2, 3), keepdim=True) / n
    tm = torch.where(sel, disp, 0).sum((1, 2, 3), keepdim=True) / n
    pc = torch.where(sel, pred - pm, 0)
    num = (pc * (disp - tm)).sum((1, 2, 3), keepdim=True)
    den = (pc * pc).sum((1, 2, 3), keepdim=True)
    a = torch.where(den > 0, num / den.clamp_min(1e-30), 0)
    fit = a * pred + (tm - a * pm)  # no prompt pixel: n -> 1, tm = 0, fit 0 (upstream's pinverse of an empty system)
    depth = (1 / (fit.clamp_min(_DISP_MIN) + _EPS)).clamp(*_DEPTH)
    if tuple(depth.shape[-2:]) != tuple(size):
        depth = F.interpolate(depth, tuple(size), mode="bilinear", align_corners=True)
    return depth[:, 0]


class Portable(Runner):
    """Plain PyTorch with fused SDPA attention: float32, or on CUDA fp16 weights without autocast.

    In fp16 the depth embedding (pooling, hole filling, its convs) and the head's 1-channel output conv stay float32.
    """

    dtypes = ("float32", "float16")
    batch = None
    Params = Params
    prompt_depth = "required"
    prompt_sparse = True

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        net = _net(ctx).to(ctx.device)
        sdpa_attention(net.pretrained)
        fold_layer_scale(net.pretrained)
        if ctx.dtype == "float16":
            for m in (net.pretrained, net.branches, net.prompt_norm, net.fusion, net.scale):
                m.half()
            pure_half(net.depth_head, fp32=[net.depth_head.scratch.output_conv2[2]])
        elif mlx_wrap.twin_dtype() == "float16":  # the twin of a float16 MLX replay: the same parts stay float32
            keep_float32(net.embed)
            keep_float32(net.depth_head.scratch.output_conv2[2])
        self.net = net

    def _run(self, image: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        x, disp, dn = prepare(image, prompt, self.ctx.params.short_side)
        return finish(self.net(scale(x, self.ctx.io), dn), disp, image.shape[-2:])

    def __call__(  # ty: ignore[invalid-method-override]
        self,
        image: torch.Tensor,
        _intrinsics: torch.Tensor | None,
        prompt_depth: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Metric depth `[B, H, W]` of a batch and its sparse depth maps `[B, 1, h, w]` (0 / NaN: missing)."""
        return {"depth": self._run(image, prompt_depth)}

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `([B, 3, H, W] in [0, 1], depth [B, 1, h, w])` -> depth `[B, H, W]`."""
        return Forward(self.net, lambda _net, image, prompt: self._run(image, prompt))


def _linears(seq: torch.nn.Module) -> tuple[torch.nn.Linear, torch.nn.Linear]:
    """The two linears of a `Linear, GELU, Linear` sequential."""
    return cast("torch.nn.Linear", seq.get_submodule("0")), cast("torch.nn.Linear", seq.get_submodule("2"))


# CUDA graphs (kernels): ViT, prompt branches, the depth embedding's hole filling (13 + 6 + 2 conv steps) and the fit
# are launch-bound on Windows at the default short side. ViT-S, ms, image 480x640 15.4 -> 7.1, 994x1482 15.5 -> 8.3,
# 1080x1920 15.7 -> 10.4 (+450-480 MiB reserved); the network size sets the cost and the graph pool.
_GRAPH_PIXELS = 640_000  # fixed: batch x network H x W, as Depth Anything V2's kernels graph (default short side)
_GRAPH_IMAGE_PIXELS = 2048 * 2048  # fixed: batch x image H x W; a graph keeps copies of the image, depth and output
_GRAPHS = 2  # fixed: graph cache policy


class Kernels(Runner):
    """dpt_fused kernels: fused-epilogue CUTLASS GEMMs (fp16 accumulation), flash attention, the NHWC fp16 DPT head.

    The ViT and head are Depth Anything V2's (`depth_anything_v2.fused`); the prompt branches and the feature fusion
    MLPs are fused-epilogue GEMMs, their attention SDPA (the first one masked). The depth embedding is the portable
    float32 module; the input resize is PyTorch (so the kernels' patch resize is the identity). A repeated input shape
    up to `_GRAPH_PIXELS` network pixels replays a CUDA graph (`fastforks.shared.cuda_graphs`).
    """

    batch = None
    Params = Params
    prompt_depth = "required"
    prompt_sparse = True

    def __init__(self, ctx: Context) -> None:
        """Build the network on the CPU, convert it, move it to the device."""
        super().__init__(ctx)
        dev = ctx.device
        k = load_dpt_fused(dev)  # before the weights: a kernel build / load failure costs no weight load
        net = _net(ctx)
        self.k = k
        self.layers = net.layers
        self.vit = FusedViT(net.pretrained, dev, k, "hh")
        self.head = FusedHead(net.depth_head, dev, k)
        self.embed = net.embed.to(dev)
        self.branches = cast("list[PromptBranch]", list(net.branches))
        self.gamma2 = [br.ls2.gamma.detach().float().to(dev) for br in self.branches]
        for m in (net.branches, net.prompt_norm, net.fusion, net.scale):
            m.half().to(dev)
        self.prompt_norm = net.prompt_norm
        self.fusion = [_linears(s) for s in net.fusion]
        self.scale = [_linears(s) for s in net.scale]
        self._graphs = SmallShapeGraphs(
            self._run, pixels=_GRAPH_PIXELS, graphs=_GRAPHS, enabled=ctx.params.cuda_graphs, size=self._size
        )

    def _size(self, image: torch.Tensor, *_rest: torch.Tensor) -> int:
        """The graph size of a call: batch x network H x W (images above `_GRAPH_IMAGE_PIXELS`: too large)."""
        b, _, hh, ww = image.shape
        if b * hh * ww > _GRAPH_IMAGE_PIXELS:
            return sys.maxsize
        h, w = network_size(hh, ww, self.ctx.params.short_side)
        return b * h * w

    def _mlp(self, lin: tuple[torch.nn.Linear, torch.nn.Linear], x: torch.Tensor) -> torch.Tensor:
        """`Linear, GELU, Linear` as two GEMMs (GELU in the first one's epilogue)."""
        a, b = lin
        return self.k.gemm(self.k.gemm(x, a.weight, a.bias, act=self.vit.gelu), b.weight, b.bias)

    def _branch(self, j: int, x1: torch.Tensor, p: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """`PromptBranch.forward` with fused-epilogue GEMMs; updates `p` in place."""
        br, k = self.branches[j], self.k
        b, n, c = p.shape
        h = br.heads
        qk = k.gemm(x1, br.qk.weight, br.qk.bias).view(b, n, 2, h, c // h).permute(2, 0, 3, 1, 4)
        v = k.gemm(br.norm(p), br.bias.weight, br.bias.bias).view(b, n, h, c // h).transpose(1, 2)
        o = F.scaled_dot_product_attention(qk[0], qk[1], v, attn_mask=mask).transpose(1, 2).reshape(b, n, c)
        k.gemm(o, br.proj.weight, br.proj.bias, res=p, out=p)
        hid = k.gemm(br.norm2(p), br.mlp.fc1.weight, br.mlp.fc1.bias, act=self.vit.gelu)
        return k.gemm(hid, br.mlp.fc2.weight, br.mlp.fc2.bias, scale=self.gamma2[j], res=p, out=p)

    @torch.inference_mode()
    def __call__(  # ty: ignore[invalid-method-override]
        self,
        image: torch.Tensor,
        _intrinsics: torch.Tensor | None,
        prompt_depth: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Metric depth `[B, H, W]` of a batch and its sparse depth maps `[B, 1, h, w]` (0 / NaN: missing)."""
        h, w = network_size(*image.shape[-2:], self.ctx.params.short_side)
        pos, cls = self.vit._pos_tables(h // PATCH, w // PATCH)  # noqa: SLF001 - the fused ViT's own tables
        return {"depth": self._graphs(image, prompt_depth, pos, cls)}

    def _run(
        self, image: torch.Tensor, prompt_depth: torch.Tensor, pos: torch.Tensor, cls: torch.Tensor
    ) -> torch.Tensor:
        """The depth of `image` with the position tables of its grid (graph inputs: they outlive the cache)."""
        vit, layers = self.vit, self.layers
        x, disp, dn = prepare(image, prompt_depth, self.ctx.params.short_side)
        size = (x.shape[-2], x.shape[-1])
        with torch.autocast("cuda", enabled=False):
            t = vit.embed_tokens(x.float(), size, (pos, cls))  # identity resize: exact
            feats, pres = [], []
            for i in range(max(layers) + 1):
                if i in layers[1:]:
                    pres.append(t.clone())  # `_block` updates its input in place
                t = vit._block(i, t)  # noqa: SLF001 - the shared fused block
                if i in layers:
                    feats.append(vit.vit.norm(t[:, 1:]))
            del t, x
            pres.reverse()  # consume each saved pre-block tensor at its last use
            p, has = self.embed(dn, pres[-1].float())
            del dn
            p = p.half()
            mask: torch.Tensor | None = has[:, None, None]
            for j, layer in enumerate(layers[1:]):
                p = self._branch(j, vit.blocks[layer].norm1(pres.pop()), p, mask)
                q = self.prompt_norm(p[:, 1:])
                f = self._mlp(self.fusion[j], torch.cat([feats[j + 1], q], -1))
                s = self._mlp(self.scale[j], q)
                feats[j + 1] = f.addcmul_(s, feats[j + 1]).add_(feats[j + 1])
                del q, f, s
                mask = None
            del p
            pred = self.head(feats, size[0] // PATCH, size[1] // PATCH)[:, None]
        return finish(pred, disp, image.shape[-2:])

    def release_graphs(self) -> None:
        """Free the CUDA graphs and their memory pool on the device."""
        self._graphs.release()


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2 ViT, the DPT head and the prompt stream in MLX operations.

    NumPy in and out (`arrays`): the prompt's resize and normalisation run in NumPy, the image resize (bicubic,
    `align_corners=True`, as dense matrices), the network, the least-squares fit and the output resize in MLX. Float32
    or fp16 (the depth embedding and the 1-channel output convolution stay float32).
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    prompt_depth = "required"
    prompt_sparse = True
    cache_mb = 128  # the default: 256 / 512 end to end changed warm by under 2 % (s, l, both dtypes) and raised nothing

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        arch = ctx.params.arch

        def build() -> dict[str, Any]:
            return mlx_net.prepare(ctx.state_dict(key="state_dict", extra=EXTRA), arch)

        p32 = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        self.engine = mlx_net.Engine(p32, arch, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"any2full: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).reshape(1, 3, 1, 1) for v in norm)
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        _intrinsics: np.ndarray | None,
        prompt_depth: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Metric depth `[B, H, W]` of a `[B, 3, H, W]` float32 batch and its sparse depth maps `[B, 1, h, w]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        from . import mlx_net  # noqa: PLC0415

        size = network_size(*image.shape[-2:], self.ctx.params.short_side)
        x = mlx_net.image_input(mx.array(image), size, *self.norm)
        disp, dn = mlx_net.prepare_inputs(prompt_depth, size)
        depth = mlx_net.finish(self.engine(x, mx.array(dn)), mx.array(disp))
        if tuple(image.shape[-2:]) != size:
            depth = mlx_resize.bilinear_aligned(depth[:, None], image.shape[-2:])[:, 0]
        mx.eval(depth)
        return {"depth": np.asarray(depth)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
    "portable_mlx": MlxPortable,
    "kernels_mlx": MlxPortable,
}
GRAPH_RUNNERS = {  # `FASTFORKS_MLX_GRAPH=1`: the exported-graph translation the hand port replaced
    "portable_mlx": mlx_wrap.port(Portable),
    "kernels_mlx": mlx_wrap.port(Portable),
}
