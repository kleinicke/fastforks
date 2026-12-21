"""InSPyReNet runners: weights -> network and the portable and kernels forward passes.

Inference as transparent-background's `Remover.process` (what ComfyUI's InSPyReNet nodes call), static resize: the
image resized to `size x size` (PIL bilinear, antialiased; here `F.interpolate` with `antialias=True` on floats),
ImageNet-normalised, the network's finest saliency map `d0` (`threshold=None`: one pyramid, no LR/HR blending),
sigmoid, min-max normalised, resized back to the image (bilinear, `align_corners=True`). Upstream normalises min-max
over the whole batch (it runs one image); here per image.

`portable`: upstream's modules in plain PyTorch, fp32 or fp16. In fp16 the attention modules (`SICA`) compute their
context vectors (a sum over all positions of a stage: up to 156 049 on the golden image) and the key / value convs
on them in float32; those convs are never cast to float16 (their batch-norm running stats exceed its range).
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.deferred_init import skipped_init
from fastforks._core.half import fp16_accumulate, fp32_accumulate
from fastforks._core.mlx_cast import to_float32
from fastforks._core.patch import override
from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks._optimize import conv_ops
from fastforks.kernels import bilinear_cl, fvm_conv, image_normalize, sr_conv, swin_attn, vit_gemm, window_norm
from fastforks.matting._runner import Forward, Runner, scale
from fastforks.shared import mlx_wrap, swin_v1
from fastforks.shared.cnn_kernels import fold_bn
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunableImageGraph, graph_replay_allowed
from fastforks.shared.swin_v1.fast import geometry_stamp

from .net import InSPyReNet_SwinB
from .net.modules.attention_module import SICA
from .net.modules.context_module import PAA_e, PAA_kernel
from .net.modules.decoder_module import PAA_d
from .net.modules.layers import Conv2d
from .params import Params

if TYPE_CHECKING:
    from fastforks.matting._runner import Context
    from fastforks.shared.swin_v1.net.swin_v1 import BasicLayer

    from .net.inspyrenet import InSPyReNet


def _conv_relu(lib: sr_conv.SrConvs, m: Conv2d, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """`relu(conv(x) + bias)` of a folded 3x3 `Conv2d` block in one `sr_conv` pass (fp16 NHWC in and out)."""
    if out is None:
        n, _, h, w = x.shape
        k = m.conv.out_channels
        out = torch.empty((n, k, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    return lib.conv(x, m.conv.weight, cast("torch.Tensor", m.conv.bias), out, scale=0.0)


def _packed_query(m: SICA, sr: sr_conv.SrConvs, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Project the input from the left side of the buffer that will also hold conv_out1."""
    b, _, h, w = x.shape
    packed = torch.empty(
        (b, x.shape[1] + m.depth, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last
    )
    view = packed[:, : x.shape[1]].copy_(x)
    query = _conv_relu(sr, cast("Conv2d", m.conv_query[0]), view)
    query = _conv_relu(sr, cast("Conv2d", m.conv_query[1]), query)
    return packed, query.permute(0, 2, 3, 1).reshape(b, h * w, m.depth)


def _sica(
    m: SICA, x: torch.Tensor, smap: torch.Tensor, lmap: torch.Tensor | None = None, *, nhwc: bool = False
) -> tuple[torch.Tensor, ...]:
    """`SICA.forward` with the context vector and the key / value convs in float32.

    `nhwc` (kernels): the query and output convs run channels-last (their weights moved by `Kernels`). cuDNN runs a
    fp16 conv in NHWC, so in NCHW each of the six converted its input and output; channels-last, the query tokens and
    the refined context are views of the conv / GEMM outputs, and only `x` and the outputs change layout. It also
    sums the context vector from the float16 inputs in a float32-accumulate GEMM.
    """
    if nhwc and not x.is_contiguous(memory_format=torch.channels_last):
        x = x.contiguous()  # the context GEMM reads NCHW or channels-last (`_context`)
    b, _, h, w = x.shape
    p = torch.sigmoid(F.interpolate(smap, size=x.shape[-2:], mode="bilinear", align_corners=False)) - m.threshold
    prob = [torch.clip(p, 0, 1), torch.clip(-p, 0, 1), m.threshold - torch.abs(p)]
    if lmap is not None:  # SICA asserts that `lmap_in` modules get one
        lp = torch.sigmoid(F.interpolate(lmap, size=x.shape[-2:], mode="bilinear", align_corners=False)) - m.lthreshold
        prob += [torch.clip(lp, 0, 1), torch.clip(-lp, 0, 1)]
    shape = m.stage_size if m.stage_size is not None else (h, w)
    n = shape[0] * shape[1]
    at_size = shape == (h, w)
    f = (
        x
        if at_size and (nhwc or x.is_contiguous())
        else F.interpolate(x, size=shape, mode="bilinear", align_corners=False)
    )
    pr = torch.cat(prob, dim=1)
    if not at_size:
        pr = F.interpolate(pr, size=shape, mode="bilinear", align_corners=False)
    # Keep the upstream channel layout for the context projection.
    if nhwc and pr.dtype == f.dtype == torch.float16:
        # kernels: the float16 operands into a float32-accumulate, float32-output GEMM (1024 x 1024, RTX 5060 Ti:
        # 4.4 -> 0.18 ms for the [5, 262144] x [262144, 128] one), not upcast copies into a float32 GEMM
        with fp32_accumulate():
            context = _context(pr.reshape(b, m.ctx, n), f)
    else:
        context = torch.bmm(to_float32(pr.reshape(b, m.ctx, n)), to_float32(f.contiguous().view(b, n, -1)))
    context = context.permute(0, 2, 1).unsqueeze(3)
    if CTX_SCALE_ATTR in m.__dict__:  # a float16 MLX replay: its key / value convs read float16 (see `_scale_context`)
        context = context * (1 / m.__dict__[CTX_SCALE_ATTR])
    del f, pr, prob
    sr = m.__dict__.get(SR_ATTR) if nhwc else None
    if sr is not None:  # x and conv_out1's output side by side in one NHWC buffer: conv_out2 reads it, no cat
        x, query = _packed_query(m, sr, x)
    elif nhwc:
        x = x.contiguous(memory_format=torch.channels_last)
        query = m.conv_query(x).permute(0, 2, 3, 1).reshape(b, h * w, m.depth)  # a view of the NHWC output
    else:
        query = m.conv_query(x).view(b, m.depth, -1).permute(0, 2, 1)
    key = m.conv_key(context).to(x.dtype).view(b, m.depth, -1)
    value = m.conv_value(context).to(x.dtype).view(b, m.depth, -1).permute(0, 2, 1)
    sim = F.softmax((m.depth**-0.5) * torch.bmm(query, key), dim=-1)
    del query, key
    if nhwc:
        context = torch.bmm(sim, value).view(b, h, w, -1).permute(0, 3, 1, 2)  # channels-last [B, C, H, W]
    else:
        context = torch.bmm(sim, value).permute(0, 2, 1).contiguous().view(b, -1, h, w)
    del sim, value
    if sr is not None:
        return _sica_out(m, sr, x, context)
    x = torch.cat([x, m.conv_out1(context)], dim=1)
    del context
    x = m.conv_out3(m.conv_out2(x))
    out = m.conv_out4(x)
    return (x.contiguous(), out.contiguous()) if nhwc else (x, out)


def _context(pr: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Upstream's float32 context `pr @ f.view(b, n, -1)` (`f`'s NCHW memory read as `[n, C]` rows) for fp16 inputs.

    A channels-last `f` with `C | n` is read in place: with `n = C * q`, row `c * q + j` of the NCHW view is pixels
    `j * C ... j * C + C - 1` of channel `c`, i.e. a `[C, C]` block of the channels-last rows transposed. So the
    context is the sum over `j` of `q` small GEMMs. Torch's channels-last -> NCHW copy of `f` cost more than the
    whole SICA block otherwise (`[1, 64, 1024, 1024]`: 24 ms on a Jetson Orin Nano).
    """
    b, ctx, n = pr.shape
    c = f.shape[1]
    if not f.is_contiguous() and f.is_contiguous(memory_format=torch.channels_last) and n % c == 0:
        q = n // c
        p = pr.view(b, ctx, c, q).permute(0, 3, 1, 2).reshape(b * q, ctx, c)
        rows = f.permute(0, 2, 3, 1).reshape(b * q, c, c).transpose(1, 2)
        return torch.bmm(p, rows, out_dtype=torch.float32).view(b, q, ctx, c).sum(1)
    return torch.bmm(pr, f.contiguous().view(b, n, -1), out_dtype=torch.float32)


def _sica_out(
    m: SICA, sr: sr_conv.SrConvs, packed: torch.Tensor, context: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """SICA's output convs with `sr_conv`: `packed` holds `x` in front of the slice conv_out1 writes (no cat)."""
    _conv_relu(sr, m.conv_out1, context, packed[:, -m.depth :])
    x = _conv_relu(sr, m.conv_out3, _conv_relu(sr, m.conv_out2, packed))
    # x stays channels-last: `forward_inspyre` resizes it (`_res_cl`) and concatenates it, and the next stage's `_sica`
    # makes the NCHW copy its context GEMM views
    return x, m.conv_out4(x).contiguous()


def _res_cl(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """`InSPyReNet.res` on `bilinear_cl`: channels-last features stay channels-last."""
    return bilinear_cl.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _rows(x: torch.Tensor) -> torch.Tensor:
    """`[B * H * W, C]` rows of a channels-last `[B, C, H, W]` tensor (a view)."""
    b, c, h, w = x.shape
    return x.permute(0, 2, 3, 1).reshape(b * h * w, c)


def _stacked_1x1(blocks: list[Conv2d], scales: list[float] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The folded 1x1 `Conv2d` blocks' weights `[sum K, C]` and biases stacked (each times its scale) for one GEMM."""
    ws, bs = [], []
    for i, blk in enumerate(blocks):
        s = 1.0 if scales is None else scales[i]
        ws.append(blk.conv.weight.detach().float().flatten(1) * s)
        bs.append(cast("torch.Tensor", blk.conv.bias).detach().float() * s)
    return torch.cat(ws).half(), torch.cat(bs).half()


def _prep_attn(m: PAA_kernel | PAA_d) -> None:
    """Stack the `Hattn` / `Wattn` query, key and gamma-scaled value convs of `m` into one 1x1 GEMM."""
    h, w = m.Hattn, m.Wattn
    m.__dict__[ATTN_ATTR] = _stacked_1x1(
        [h.query_conv, h.key_conv, w.query_conv, w.key_conv, h.value_conv, w.value_conv],
        [1, 1, 1, 1, float(h.gamma.detach()), float(w.gamma.detach())],
    )


def _attn2(m: PAA_kernel | PAA_d, a: torch.Tensor) -> torch.Tensor:
    """`m.Hattn(a) + m.Wattn(a)` of a channels-last square `a`, channels-last: `2 a + gamma_h O_h + gamma_w O_w`.

    On a square map both modules attend over rows of `[C', H, W]` memory viewed as `[-1, W]`: in NHWC terms each of
    the W "positions" is a column, its features the C' x H values. The stacked GEMM gives the four C/8 query / key
    maps and both gamma-scaled value maps per pixel; the attention products add into `2 a` (`baddbmm`, beta 2).
    """
    b, c, n, n2 = a.shape
    if n != n2:
        msg = f"InSPyReNet kernels: the channels-last attention needs a square map, got {n} x {n2}"
        raise ValueError(msg)
    wz, bz = m.__dict__[ATTN_ATTR]
    z = torch.addmm(bz, _rows(a), wz.t()).view(b, n, n, -1)
    d = c // 8
    qk = z[..., : 4 * d].reshape(b, n, n, 4, d).permute(0, 3, 2, 1, 4).reshape(b, 4, n, n * d)
    out = torch.empty_like(a, memory_format=torch.channels_last)
    o, av = out.permute(0, 2, 3, 1), a.permute(0, 2, 3, 1)
    v = 4 * d
    for i in range(b):
        ah = torch.softmax(torch.mm(qk[i, 0], qk[i, 1].t()), -1)
        aw = torch.softmax(torch.mm(qk[i, 2], qk[i, 3].t()), -1)
        torch.baddbmm(av[i], ah.expand(n, n, n), z[i, :, :, v : v + c], beta=2, out=o[i])
        o[i].baddbmm_(aw.expand(n, n, n), z[i, :, :, v + c : v + 2 * c])
    return out


def _conv_cl(m: Conv2d, x: torch.Tensor, res: torch.Tensor | None = None, act: int = 0) -> torch.Tensor:
    """A folded `Conv2d` block on `fvm_conv` (fp16 NHWC, bias / residual / ReLU in the epilogue; no dilation)."""
    c = m.conv
    return conv_ops.conv_fused(x, c.weight, c.bias, res, cast("tuple[int, int]", c.padding), c.stride, act)


def _paa_e(m: PAA_e, x: torch.Tensor) -> torch.Tensor:
    """`PAA_e.forward` channels-last: the four input 1x1 convs and `conv_res` as two GEMMs, the branches in place.

    cuDNN ran each fp16 conv of the context modules NHWC with a layout transpose in and out, the BatchNorm-folded
    bias as one more pass, the attention value / query / key convs separately and the concat as a copy.
    """
    x = x.contiguous(memory_format=torch.channels_last)
    b, _, h, w = x.shape
    rows = _rows(x)
    (w0, b0), (wr, br) = m.__dict__[PAA_ATTR]
    y = torch.addmm(b0, rows, w0.t()).view(b, h, w, -1).permute(0, 3, 1, 2)  # branch0 | conv0 of branches 1-3
    res = torch.addmm(br, rows, wr.t()).view(b, h, w, -1).permute(0, 3, 1, 2)
    d = m.branch0.conv.out_channels
    for i, k in enumerate((m.branch1, m.branch2, m.branch3)):
        sl = y[:, d * (i + 1) : d * (i + 2)]
        c3 = k.conv3.conv
        s = _attn2(k, _conv_cl(k.conv2, _conv_cl(k.conv1, sl)))
        sl.copy_(F.conv2d(s, c3.weight, c3.bias, c3.stride, c3.padding, c3.dilation))  # dilated: cuDNN, NHWC
    return _conv_cl(m.conv_cat, y, res, 1)


def _paa_d(m: PAA_d, fs: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """`PAA_d.forward` channels-last (after `_paa_e`), its two attentions as `_attn2`."""
    fx = fs[0]
    fs = [fx] + [bilinear_cl.interpolate(f, size=fx.shape[-2:], mode="bilinear", align_corners=True) for f in fs[1:]]
    fx = torch.cat([f.contiguous(memory_format=torch.channels_last) for f in fs[::-1]], dim=1)
    fx = _conv_cl(m.conv2, _attn2(m, _conv_cl(m.conv1, fx)))
    fx = _conv_cl(m.conv4, _conv_cl(m.conv3, fx))
    return fx, m.conv5(fx)


def _paa_nhwc(net: torch.nn.Module, device: torch.device) -> None:
    """Run the context modules (`PAA_e`) and the decoder (`PAA_d`) channels-last (`_paa_e`, `_paa_d`)."""
    fvm_conv.load(device)
    for m in net.modules():
        if isinstance(m, PAA_e):
            m.__dict__[PAA_ATTR] = (
                _stacked_1x1([m.branch0, m.branch1.conv0, m.branch2.conv0, m.branch3.conv0]),
                _stacked_1x1([m.conv_res]),
            )
            for k in (m.branch1, m.branch2, m.branch3):
                _prep_attn(k)
                for c in (k.conv1, k.conv2, k.conv3):
                    c.conv.to(memory_format=torch.channels_last)
            m.conv_cat.conv.to(memory_format=torch.channels_last)
            override(m, _paa_e)
        elif isinstance(m, PAA_d):
            _prep_attn(m)
            for c in (m.conv1, m.conv2, m.conv3, m.conv4, m.conv5):
                c.conv.to(memory_format=torch.channels_last)
            override(m, _paa_d)


CTX_SCALE_ATTR = "_ff_ctx_scale"
PAA_ATTR = "_ff_paa"  # kernels, `_paa_nhwc`: a PAA_e's stacked input / residual 1x1 GEMMs (weight, bias)
ATTN_ATTR = "_ff_attn"  # kernels, `_paa_nhwc`: the stacked Hattn / Wattn query, key, value GEMM (weight, bias)
UNUSED_X_ATTR = "_ff_unused_x"  # kernels: attention0, whose refined features `forward_inspyre` discards
SR_ATTR = "_ff_sr_conv"  # kernels, float16: the loaded `sr_conv` library for the SICA 3x3 conv + ReLU blocks
# network side from which the SICA blocks use `sr_conv` (1024, RTX 5060 Ti: 77.3 -> 60.5 ms per image); at 384 it saves
# ~1.3 of 28 ms eager, and inspyrenet-fast runs as a measured CUDA graph admitted for its current kernel set
SR_MIN_SIZE = 768  # fixed: a speed threshold between the two variants, not an architecture value
CTX_SCALE = 4096.0  # fixed: float16 range; base checkpoint context sums reach 1.6e5, key / value BN variances 5.4e10


@torch.no_grad()
def _scale_context(m: SICA) -> None:
    """Divide `m`'s context vector by `CTX_SCALE` and its first key / value batch-norm statistics to match.

    A float16 MLX replay runs the key / value convs in float16: the context vector and those running statistics
    overflow it. Bias-free 1x1 convs are linear, so the batch norm output is unchanged (up to its eps).
    """
    m.__dict__[CTX_SCALE_ATTR] = CTX_SCALE
    for seq in (m.conv_key, m.conv_value):
        bn = cast("torch.nn.BatchNorm2d", seq[0].bn)
        cast("torch.Tensor", bn.running_mean).div_(CTX_SCALE)  # tracked statistics: never None here
        cast("torch.Tensor", bn.running_var).div_(CTX_SCALE**2)


def _sica_nhwc(
    m: SICA, x: torch.Tensor, smap: torch.Tensor, lmap: torch.Tensor | None = None
) -> tuple[torch.Tensor, ...]:
    """`_sica` with its query and output convs channels-last (kernels)."""
    return _sica(m, x, smap, lmap, nhwc=True)


def _fold_batchnorms(net: torch.nn.Module) -> int:
    """Fold each decoder `Conv2d` block's eval BatchNorm into its conv (float32, before any fp16 cast); how many."""
    n = 0
    for m in net.modules():
        if isinstance(m, Conv2d) and m.bn is not None:
            fold_bn(m.conv, m.bn)
            m.bn = None
            n += 1
    return n


def _assign_checkpoint(ctx: Context) -> bool:
    """Keep official Linux CUDA checkpoint tensors mapped until the FP32 device move."""
    return (
        sys.platform == "linux"
        and ctx.mode == "kernels"
        and ctx.device.type == "cuda"
        and ctx.dtype == "float16"
        and ctx.user_weights is None
        and ctx.user_state is None
        and (
            ctx.variant.ref == "inspyrenet-fast@1"
            # Base added first-request VRAM in a paired cudaMallocAsync run.
            or (ctx.variant.ref == "inspyrenet@1" and torch.cuda.get_allocator_backend() == "native")
        )
    )


def _net(ctx: Context, dtype: torch.dtype, *, fold: bool = False) -> torch.nn.Module:
    s = ctx.params.size
    assign = fold and _assign_checkpoint(ctx)
    with skipped_init() if assign else nullcontext():
        net = InSPyReNet_SwinB(depth=64, pretrained=False, base_size=[s, s], threshold=None)
    if assign:
        load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint", assign=True)
    else:
        net.load_state_dict(ctx.state_dict())
    torch.nn.Module.to(net, ctx.device)  # upstream's `to(device)` takes no dtype; folding mutates the device copy
    if fold and not _fold_batchnorms(net):
        msg = "InSPyReNet kernels: no Conv2d BatchNorm to fold (the module tree changed)"
        raise RuntimeError(msg)
    half = dtype == torch.float16 or mlx_wrap.twin_dtype() == "float16"  # also the float32 twin of a float16 replay
    sica = [m for m in net.modules() if isinstance(m, SICA)] if half else []
    keep = [(m, m.conv_key, m.conv_value) for m in sica]
    for m in sica:  # their batch-norm running stats overflow float16 (|mean| > 65504): converted, they turn NaN
        del m.conv_key, m.conv_value
    torch.nn.Module.to(net, dtype)
    for m, key, value in keep:
        m.conv_key, m.conv_value = key, value
        override(m, _sica)
        if mlx_wrap.twin_dtype() == "float16":
            _scale_context(m)
    net.image_pyramid.kernel = net.image_pyramid.kernel.to(ctx.device, dtype)  # a plain tensor, not a buffer
    return net.eval()


class Portable(TunableImageGraph, Runner):
    """Upstream's modules in plain PyTorch, float32 or float16."""

    Params = Params
    sdpa_auto = "efficient,cudnn,math"  # Swin window attention: cuDNN rebuilds per shape (`fastforks.shared.sdpa`)
    dtypes = ("float32", "float16")
    batch = None
    fold = False  # kernels: the decoder's BatchNorms folded into their convs
    # network pixels (images x size^2) per call: the eager call is launch bound at 384 (RTX 5060 Ti, Windows, fp16,
    # 8 images: inspyrenet-fast 57.4 -> 13.9 ms per image), not at 1024 (115 vs 107 ms, 7.5 GB): one image there
    net_pixels = 1_300_000

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        self.net = _net(ctx, self.dtype, fold=self.fold)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return scale(x, self.ctx.io)

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.forward_inspyre(x)["saliency"][3]  # ty: ignore[call-non-callable] - the upstream class

    def _nets(self, x: torch.Tensor) -> torch.Tensor:
        step = max(1, self.net_pixels // (x.shape[-2] * x.shape[-1]))
        return torch.cat([self._net(x[i : i + step]) for i in range(0, len(x), step)])

    def __call__(self, image: torch.Tensor, trimap: torch.Tensor | None) -> dict[str, torch.Tensor]:  # noqa: ARG002 - unused
        """Alpha `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        s = self.ctx.params.size
        x = F.interpolate(image, (s, s), mode="bilinear", align_corners=False, antialias=True)
        y = torch.sigmoid(self._nets(self._normalize(x).to(self.dtype)).float())
        lo, hi = y.amin((1, 2, 3), keepdim=True), y.amax((1, 2, 3), keepdim=True)
        y = (y - lo) / (hi - lo + 1e-8)
        return {"alpha": F.interpolate(y, image.shape[-2:], mode="bilinear", align_corners=True)[:, 0]}

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> alpha `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image, None)["alpha"])


class Kernels(Portable):
    """Fuse input normalization, gather-based Swin blocks, fp16-accumulate GEMMs, capture the fixed-size network."""

    module = Runner.module
    # the eval BatchNorms after the decoder convs (SICA, the context branches) were a pass each: 5 ms of 86 in the SICA
    # modules alone (1024 x 1024, RTX 5060 Ti)
    fold = True
    # >= SR_MIN_SIZE: context modules and decoder channels-last (`_paa_nhwc`; 1024, RTX 5060 Ti: 52.5 -> 47.5 ms per
    # 1080p image). Not at 384: inspyrenet-fast's CUDA graph is admitted by a measured profile of its current code.
    paa_nhwc = True

    def __init__(self, ctx: Context) -> None:
        """Prepare the accelerated inference path on the model device."""
        super().__init__(ctx)
        sr_size = self.dtype == torch.float16 and ctx.device.type == "cuda" and ctx.params.size >= SR_MIN_SIZE
        fp16_cuda = self.dtype == torch.float16 and ctx.device.type == "cuda"
        swin_v1.fast(
            self.net.backbone,
            gemm=vit_gemm.load(ctx.device) if sr_size else None,
            norm=window_norm if fp16_cuda and window_norm.load(ctx.device) else None,
            attn=swin_attn if fp16_cuda and "swin_attn" in ctx.card.kernel_libs_on(ctx.device) else None,
        )
        if self.dtype == torch.float16:
            for m in self.net.modules():
                if isinstance(m, SICA):
                    for conv in (m.conv_query, m.conv_out1, m.conv_out2, m.conv_out3, m.conv_out4):
                        conv.to(memory_format=torch.channels_last)
                    if sr_size and m.depth % 8 == 0 and m.in_channel % 8 == 0:
                        m.__dict__[SR_ATTR] = sr_conv.load(ctx.device)
                    override(m, _sica_nhwc)
            self.net.attention0.__dict__[UNUSED_X_ATTR] = True
        if sr_size and self.paa_nhwc:
            _paa_nhwc(self.net, ctx.device)
            net = cast("InSPyReNet", self.net)
            net.backbone._out_channels_last = True  # noqa: SLF001 - the context modules read the Swin outputs channels-last
            # the channels-last resizes on `bilinear_cl` (same bits as F.interpolate)
            bilinear_cl.load(ctx.device)
            net.res = _res_cl
        self.mean = torch.tensor(IMAGENET_MEAN, device=ctx.device)
        self.std = torch.tensor(IMAGENET_STD, device=ctx.device)
        policy = ctx.params.cuda_graph_policy
        enabled = policy == "on" or (policy == "auto" and (sys.platform != "linux" or ctx.params.cuda_graph_on_linux))
        self._track_geometry = (
            enabled
            and sys.platform == "linux"
            and ctx.device.type == "cuda"
            and ctx.variant.ref == "inspyrenet-fast@1"
            and ctx.user_weights is None
            and ctx.user_state is None
            and self.dtype == torch.float16
        )
        self._prepared_geometry: tuple[object, int] | None = None
        self.graphs = SmallShapeGraphs(
            self._forward_crop, pixels=2**21, enabled=enabled, capture_warmup=self._needs_network_warmup
        )

    def _needs_network_warmup(self, image: torch.Tensor) -> bool:
        """A successful eager Fast call prepares the window tables and biases for native capture."""
        return (
            not self._track_geometry
            or self._prepared_geometry is None
            or image.shape != (1, 3, 384, 384)
            or image.dtype != torch.float16
            or self._prepared_geometry != geometry_stamp()
            or any(
                (bias := getattr(block.attn, "_fast_bias", None)) is None or bias.dtype != image.dtype
                for layer in cast("swin_v1.SwinTransformer", self.net.backbone).layers
                for block in cast("BasicLayer", layer).blocks
            )
        )

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return image_normalize.normalize(x, self.mean, self.std)

    def _net(self, x: torch.Tensor) -> torch.Tensor:
        with fp16_accumulate():  # also while a graph captures: its GEMMs keep the fp16-accumulate kernels
            if (
                self._track_geometry
                and self._prepared_geometry is None
                and x.shape == (1, 3, 384, 384)
                and graph_replay_allowed()
                and torch.cuda.get_allocator_backend() == "native"
            ):
                result = self.graphs(x)
                self._prepared_geometry = geometry_stamp()
                return result
            return self.graphs(x)

    def release_graphs(self) -> None:
        """Release captured activation buffers."""
        self.graphs.release()
        self._prepared_geometry = None


class _OneImage(Portable):
    """Portable for the MLX port: one image per call, as before batching (not measured on Apple GPUs)."""

    batch = 1


def _skeleton(params: Params) -> torch.nn.Module:
    """The network without weights (the MLX conversion cache builds it on the meta device)."""
    s = params.size
    return InSPyReNet_SwinB(depth=64, pretrained=False, base_size=[s, s], threshold=None)


def _cpu_net(ctx: Context) -> torch.nn.Module:
    net = _skeleton(ctx.params)
    net.load_state_dict(ctx.state_dict())
    return net.eval()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_OneImage, attrs=(), methods=("_net",))}
