"""AllTracker runners: weights -> network and the windowed offline pass.

The frames are resized to the card's `height x width` (bilinear, as upstream's cv2 resize), padded to multiples of 64
(centred, replicated; upstream InputPadder) and encoded `FRAME_CHUNK` at a time, once per call. Per query frame `t0`
the network tracks every pixel of `t0` forwards through frames `t0..T-1` and, if `t0 > 0`, backwards through the
reversed frames `t0..0` (upstream demo.py). A direction of `L >= 3` frames runs as upstream `Net.forward`: 16-frame
windows with stride 8 (the last frame repeated to fill the last one), each warm-started from the earlier windows'
1/8 flow, the later window overwriting the overlap; `L == 2` is upstream's two-frame flow (one window of 1 frame).
The anchor frame of a 1- or 2-frame direction is the query itself (visible). Only the last refinement step is
upsampled (8x convex), and only for the frames it keeps; the tracks are the query plus that flow, sampled bilinearly
at the query (upstream's evaluation rounds the query to a pixel). The visibility is upstream's `visible * confident`
raised to `ln 0.5 / ln 0.6`, so that > 0.5 is upstream's 0.6 threshold. `Kernels` runs the ConvNeXt blocks, the update
block and the heads in float16 through fvm_conv (fused convs / GEMMs with their epilogues).
"""

from __future__ import annotations

import contextlib
import functools
import math
import weakref
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.mlx_cast import to_float32
from fastforks._core.patch import override
from fastforks._core.upload import device_tensor
from fastforks.kernels import cudnn_hacc
from fastforks.shared import mlx_wrap
from fastforks.tracking import _resnet
from fastforks.tracking._clip import read_frames
from fastforks.tracking._runner import Forward, Runner

from .net.alltracker import (
    DIM,
    WINDOW,
    AllTracker,
    CNBlock1d,
    CNBlock2d,
    CorrPyramid,
    LayerNorm2d,
    UpdateBlock,
    scale_xy,
    upsample,
)
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.tracking._runner import Context

FRAME_CHUNK = 16  # fixed: memory chunking of the feature pass, not an architecture value
MPS_FRAME_CHUNK = 2  # fixed: the same on MPS, where smaller chunks cost no time but save memory
STRIDE = WINDOW // 2  # fixed: upstream's window stride at inference
VIS_POWER = math.log(0.5) / math.log(0.6)  # fixed: maps upstream's 0.6 visibility threshold to 0.5


def load_weights(ctx: Context) -> dict[str, torch.Tensor]:
    """The variant's checkpoint tensors (upstream `{"model": state_dict}`)."""
    return ctx.state_dict(key="model", strip="")


def build(ctx: Context) -> AllTracker:
    """The variant's network from its weights."""
    sd = load_weights(ctx)
    net = AllTracker(tiny=ctx.params.encoder == "basic")
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net


def _pad(h: int, w: int) -> tuple[int, int, int, int]:
    """Upstream InputPadder ('sintel'): `(left, right, top, bottom)` to the next multiples of 64, centred."""
    ph, pw = (-h) % 64, (-w) % 64
    return pw // 2, pw - pw // 2, ph // 2, ph - ph // 2


def _sample_sparse(
    flows8: torch.Tensor, visconfs8: torch.Tensor, mask: torch.Tensor, pts: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate the upsampling stencil only at the four pixels used by each query."""
    n, _, h, w = flows8.shape
    xy = pts + offset
    limit = device_tensor((8 * w - 1, 8 * h - 1), device=xy.device, dtype=xy.dtype)
    grid = xy * device_tensor((2 / (8 * w - 1), 2 / (8 * h - 1)), device=xy.device, dtype=xy.dtype) - 1
    # Match grid_sample's align_corners=True coordinates, including its border padding.
    sample = ((grid + 1) * 0.5 * limit).clamp_min(0).minimum(limit)
    x, y = sample.unbind(-1)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = x0 + 1, y0 + 1
    xx = torch.stack([x0, x1, x0, x1]).clamp_max(8 * w - 1)
    yy = torch.stack([y0, y0, y1, y1]).clamp_max(8 * h - 1)
    cells = yy.div(8, rounding_mode="floor") * w + xx.div(8, rounding_mode="floor")
    subpixels = 8 * yy.remainder(8) + xx.remainder(8)
    weights = mask.view(n, 9, 64, h, w)[:, :, subpixels, yy // 8, xx // 8].softmax(1)
    values = torch.cat([flows8, visconfs8], 1)
    patches = F.unfold(8 * values, (3, 3), padding=1).view(n, 4, 9, h * w)
    samples = (patches[:, :, :, cells] * weights[:, None]).sum(dim=2).to(values.dtype)
    samples = torch.cat([samples[:, :2], samples[:, 2:].sigmoid()], 1).float()
    left, right, top, bottom = x1 - x, x - x0, y1 - y, y - y0
    out = samples[:, :, 0] * (left * top)
    out = out.addcmul(samples[:, :, 1], right * top)
    out = out.addcmul(samples[:, :, 2], left * bottom)
    out = out.addcmul(samples[:, :, 3], right * bottom)
    return pts + out[:, :2].transpose(1, 2), out[:, 2] * out[:, 3]


def _sample(
    flows8: torch.Tensor, visconfs8: torch.Tensor, mask: torch.Tensor, pts: torch.Tensor, offset: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tracks `[S, K, 2]` and `visible * confident` `[S, K]` of the points `pts` `[K, 2]` (unpadded network pixels)."""
    if flows8.is_cuda and not torch.compiler.is_compiling() and pts.shape[0] <= flows8.shape[-2] * flows8.shape[-1]:
        return _sample_sparse(flows8, visconfs8, mask, pts, offset)
    mask = to_float32(mask)  # float32 islands of a float16 MLX replay (`.float()` records nothing there)
    flow = upsample(to_float32(flows8), mask)
    vis = upsample(to_float32(visconfs8), mask).sigmoid()
    h, w = flow.shape[-2:]
    xy = pts + offset
    grid = (scale_xy(xy, 2 / (w - 1), 2 / (h - 1)) - 1)[None, None].expand(flow.shape[0], -1, -1, -1)
    f = F.grid_sample(torch.cat([flow, vis], 1).float(), grid, align_corners=True, padding_mode="border")[:, :, 0]
    return pts + f[:, :2].transpose(1, 2), f[:, 2] * f[:, 3]


def _direction(  # noqa: PLR0913 - feature window, point coordinates, and traversal options
    net: AllTracker, fmaps: torch.Tensor, pts: torch.Tensor, offset: torch.Tensor, iters: int, *, reverse: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tracks and visibility in traversal order, anchored at the first or last feature frame."""
    n, k = fmaps.shape[0], pts.shape[0]
    tracks, vis = pts[None].repeat(n, 1, 1), pts.new_ones(n, k)
    if n == 1:
        return tracks, vis
    anchor = fmaps[-1] if reverse else fmaps[0]
    zeros = to_float32(fmaps.new_zeros((1, 2, *fmaps.shape[-2:])))  # the carried window state: float32 on MLX too
    if n == 2:  # noqa: PLR2004 - upstream's two-frame flow
        adjacent = fmaps[:1] if reverse else fmaps[1:]
        f8, v8, m = net.window(anchor, adjacent, zeros, zeros, iters)
        tracks[1:], vis[1:] = _sample(f8, v8, m, pts, offset)
        return tracks, vis
    starts = list(range(0, n - WINDOW, STRIDE)) or [0]
    if starts[-1] + WINDOW < n:
        starts.append(starts[-1] + STRIDE)
    flows8 = zeros.repeat(WINDOW, 1, 1, 1)
    visconfs8 = zeros.repeat(WINDOW, 1, 1, 1)
    for i, s in enumerate(starts):
        stop = min(s + WINDOW, n)
        window = fmaps[n - stop : n - s].flip(0) if reverse else fmaps[s:stop]
        if (pad := WINDOW - len(window)) > 0:
            window = torch.cat((window, window[-1:].expand(pad, -1, -1, -1)))
        f8, v8, m = net.window(anchor, window, flows8, visconfs8, iters)
        another = i + 1 < len(starts)
        keep = min(STRIDE if another else WINDOW, n - s)  # later windows overwrite the rest
        tracks[s : s + keep], vis[s : s + keep] = _sample(f8[:keep], v8[:keep], m[:keep], pts, offset)
        if another:
            # Keep the overlap and seed only the incoming frames from the last visited frame.
            for state, updated in ((flows8, f8), (visconfs8, v8)):
                state[:-STRIDE].copy_(updated[STRIDE:])
                state[-STRIDE:].copy_(updated[-1:])
        del f8, v8, m, window
    return tracks, vis


def track(  # noqa: PLR0913, PLR0917 - the runner call's arguments plus params and the autocast dtype
    net: AllTracker,
    frames: Callable[[int], torch.Tensor],
    n: int,
    size: tuple[int, int],
    queries: torch.Tensor,
    params: Params,
    amp: torch.dtype | None,
    group: int | None = None,
) -> dict[str, torch.Tensor]:
    """`{"tracks": [T, Q, 2], "visibility": [T, Q]}` of frames `frames(t)` `[1, 3, H, W]` in `[0, 1]`.

    `group`: every query starts on this frame (no data-dependent grouping: the graph the MLX port exports).
    """
    h, w = size
    queries = to_float32(queries)  # the point coordinates stay float32 in a float16 MLX replay
    nh, nw = params.height, params.width
    left, right, top, bottom = _pad(nh, nw)
    offset = device_tensor((left, top), device=queries.device, dtype=torch.float32)
    region = torch.autocast(queries.device.type, amp) if amp is not None else contextlib.nullcontext()
    tracks = queries.new_zeros(n, queries.shape[0], 2)
    vis = queries.new_zeros(n, queries.shape[0])
    with region:
        chunks = []
        step = MPS_FRAME_CHUNK if queries.device.type == "mps" else FRAME_CHUNK
        for s in range(0, n, step):
            video = read_frames(frames, range(s, min(n, s + step)), (nh, nw))
            padded = F.pad(video, (left, right, top, bottom), mode="replicate") if (nh | nw) % 64 else video
            chunks.append(net.encode(padded))
            del video, padded
        fmaps = torch.cat(chunks)
        del chunks
        pts = scale_xy(queries[:, 1:] + 0.5, nw / w, nh / h) - 0.5
        for t0 in [group] if group is not None else queries[:, 0].long().unique().tolist():
            sel = (
                torch.arange(queries.shape[0], device=queries.device)
                if group is not None
                else ((queries[:, 0] == t0).nonzero()[:, 0])
            )
            tr, vi = _direction(net, fmaps[t0:], pts[sel], offset, params.iters)
            tracks[t0:, sel], vis[t0:, sel] = tr, vi
            if t0 > 0:
                tr, vi = _direction(net, fmaps[: t0 + 1], pts[sel], offset, params.iters, reverse=True)
                tracks[:t0, sel], vis[:t0, sel] = tr[1:].flip(0), vi[1:].flip(0)
    return {"tracks": scale_xy(tracks + 0.5, w / nw, h / nh) - 0.5, "visibility": vis.clamp(0, 1) ** VIS_POWER}


class Portable(Runner):
    """Plain PyTorch."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = build(ctx).eval().requires_grad_(requires_grad=False).to(ctx.device)
        self.amp = torch.float16 if ctx.dtype == "float16" else None
        if self.amp is not None and ctx.device.type == "cuda" and ctx.mode == "portable":
            half_weights(self.net, channels_last=False)

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        return track(self.net, frames, n, size, queries, self.ctx.params, self.amp)

    def module(self) -> torch.nn.Module:
        """The network with the resizing; `forward(video [T, 3, H, W], queries [Q, 3])`."""
        amp, params = self.amp, self.ctx.params

        def fn(net: AllTracker, video: torch.Tensor, queries: torch.Tensor) -> dict[str, torch.Tensor]:
            size = (video.shape[-2], video.shape[-1])
            return track(net, lambda t: video[t : t + 1], video.shape[0], size, queries, params, amp)

        return Forward(self.net, fn)


CL = torch.channels_last


def _w(w: torch.Tensor, k: int | None = None, c: int | None = None) -> torch.Tensor:
    """A conv / Linear weight as the fused conv's fp16 channels-last `[K, C, R, S]`, zero-padded to `k` x `c`."""
    w = w.detach().float()
    w = w.reshape(*w.shape, 1, 1) if w.dim() == 2 else w  # noqa: PLR2004 - a Linear weight
    w = F.pad(w, (0, 0, 0, 0, 0, (c or w.shape[1]) - w.shape[1], 0, (k or w.shape[0]) - w.shape[0]))
    return w.half().contiguous(memory_format=CL)


def _b(b: torch.Tensor | None, k: int | None = None) -> torch.Tensor:
    """A bias as fp16, zero-padded to `k`."""
    b = torch.as_tensor(b).detach().float()
    return F.pad(b, (0, (k or b.shape[0]) - b.shape[0])).half()


def _bias(conv: torch.nn.Conv2d) -> torch.Tensor:
    """The bias of a conv that has one."""
    return cast("torch.Tensor", conv.bias)


def _cnblock2d(m: CNBlock2d) -> Callable[[torch.Tensor], torch.Tensor]:
    """`CNBlock2d.forward` on the depthwise and fused-GEMM kernels (NHWC fp16; layer scale folded into the MLP)."""
    from fastforks._optimize.conv_ops import GELU, dwconv, lin, rsc  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    layers = tuple(b for b in m.block if not isinstance(b, (torch.nn.Identity, torch.nn.GELU)))
    conv, ln, fc1, fc2 = cast("tuple[torch.nn.Conv2d, torch.nn.LayerNorm, torch.nn.Linear, torch.nn.Linear]", layers)
    wd, bd = rsc(conv.weight).half(), _b(conv.bias)
    ls = m.layer_scale.detach().view(-1)
    w1, b1 = _w(fc1.weight), _b(fc1.bias)
    w2, b2 = _w(fc2.weight * ls[:, None]), _b(fc2.bias * ls)

    lnw, lnb = ln.weight.detach().half(), ln.bias.detach().half()
    shape, eps = ln.normalized_shape, ln.eps

    @torch.autocast("cuda", enabled=False)  # fp16 LayerNorm output (float32 statistics)
    def forward(x: torch.Tensor) -> torch.Tensor:
        x = x.half().contiguous(memory_format=CL)
        y = dwconv(x, wd, bd, [1, 1], [3, 3], 0).permute(0, 2, 3, 1)
        y = F.layer_norm(y, shape, lnw, lnb, eps)
        return lin(lin(y, w1, b1, act=GELU), w2, b2, res=x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    return forward


def _norm2d(m: LayerNorm2d, x: torch.Tensor) -> torch.Tensor:
    """`LayerNorm2d.forward` in fp16 (float32 statistics), where autocast makes float32 copies."""
    from fastforks.kernels.torch_ln import norm16  # noqa: PLC0415 - kernels mode only

    return norm16(m, x.half().permute(0, 2, 3, 1).contiguous()).permute(0, 3, 1, 2)


def _cnblock1d(m: CNBlock1d) -> Callable[[torch.Tensor], torch.Tensor]:
    """`CNBlock1d.forward` of a window's fp16 channels-last map, its projections and MLP as fused GEMMs (one q / k / v).

    The tokens stay in the map's order `[S, H W, C]`: only the attention reads and writes them over the frames. The
    attention scale is folded into the q projection.
    """
    from fastforks._optimize.conv_ops import GELU_TANH, epilogue, lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)
    from fastforks.kernels.flash_hacc import attention_into  # noqa: PLC0415 - kernels mode only

    blk = m.block
    at, mlp, heads = blk.attn, blk.mlp, blk.attn.heads
    eps1, eps2 = blk.norm1.eps, blk.norm2.eps
    scale = (at.to_q.out_features // heads) ** -0.5
    wqkv = _w(torch.cat([at.to_q.weight * scale, at.to_kv.weight]))
    bqkv = _b(torch.cat([at.to_q.bias * scale, at.to_kv.bias]))
    wo, bo = _w(at.to_out.weight), _b(at.to_out.bias)
    w1, b1 = _w(mlp.fc1.weight), _b(mlp.fc1.bias)
    w2, b2 = _w(mlp.fc2.weight), _b(mlp.fc2.bias)
    ls = m.layer_scale.detach().view(-1).float().contiguous()

    @torch.autocast("cuda", enabled=False)  # fp16 LayerNorm outputs (float32 statistics)
    def forward(x: torch.Tensor) -> torch.Tensor:
        s, c, h, w = x.shape
        t = x.permute(0, 2, 3, 1).reshape(s, h * w, c)
        qkv = lin(F.layer_norm(t, (c,), eps=eps1), wqkv, bqkv).view(s, h * w, 3, heads, -1).permute(2, 1, 3, 0, 4)
        a = torch.empty_like(t)
        attention_into(a.view(s, h * w, heads, -1).permute(1, 2, 0, 3), *qkv, 1.0)
        del qkv
        y = lin(a, wo, bo, res=t)
        del a
        y = lin(lin(F.layer_norm(y, (c,), eps=eps2), w1, b1, act=GELU_TANH), w2, b2, res=y)
        y = y.view(s, h, w, c).permute(0, 3, 1, 2)
        return epilogue(y, None, x, scale=ls, out=y)

    return forward


class _Pyramid(CorrPyramid):
    """`CorrPyramid` on the fused GEMM."""

    @staticmethod
    def products(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """`a @ b / sqrt(C)`, one GEMM per frame."""
        from fastforks._optimize.conv_ops import lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

        a = (a / a.shape[1] ** 0.5).contiguous()
        if b.shape[-1] % 8:
            return a @ b
        out = b.new_empty((b.shape[0], a.shape[0], b.shape[-1]))
        for y, w in zip(out, b.mT.contiguous(), strict=True):
            lin(a, w, out=y)
        return out


def _sample_windows(pyramid: CorrPyramid, coords: torch.Tensor, padding: int) -> torch.Tensor:
    """The windows with `padding` zero channels before the motion encoder's first convolution."""
    from fastforks.kernels import locotrack_sample  # noqa: PLC0415 - kernels mode only

    n, _, h, w = coords.shape
    channels = len(pyramid.levels) * pyramid.delta[..., 0].numel() + padding
    out = locotrack_sample.windows(pyramid.levels, coords.permute(0, 2, 3, 1).reshape(-1, 2), channels)
    return out.view(n, h, w, channels).permute(0, 3, 1, 2)


class _Update:
    """`UpdateBlock` + flow / visibility heads of one window step on the fused-conv kernels (NHWC fp16).

    The motion encoder's correlation input is padded to a multiple of 8 channels, its flow input to 8; its last conv
    to 128 outputs (2 zero ones, which the flow overwrites); the compressor reads one map `[flow features, motion, flow,
    visconf, zeros]`, whose parts their convs write in place, and adds the
    window-constant context term (its context columns times the context features plus its bias), computed once per
    window; the two heads' first convs run as one 512-output conv, their second as one block-diagonal conv.
    """

    def __init__(self, net: AllTracker) -> None:
        """Repacked fp16 weights of `net`'s update block and heads."""
        from fastforks._optimize.conv_ops import RELU, conv_fused  # noqa: PLC0415 - loads the fvm_conv kernels

        self.conv, self.relu = conv_fused, RELU
        u: UpdateBlock = net.update_block
        me = u.motion_encoder
        self.cc = me.convc1.in_channels
        self.ccp = -(-self.cc // 8) * 8
        self.c1 = _w(me.convc1.weight, c=self.ccp), _b(me.convc1.bias)
        self.c2 = _w(me.convc2.weight), _b(me.convc2.bias)
        self.f1 = _w(me.convf1.weight, c=8), _b(me.convf1.bias)
        self.f2 = _w(me.convf2.weight), _b(me.convf2.bias)
        self.mc = _w(me.conv.weight, k=DIM), _b(me.conv.bias, DIM)
        wc = u.compressor.weight.detach()  # inputs: flowfeat 128, ctxfeat 128, motion 126, flow 2, visconf 2
        d = DIM
        self.cmp = _w(torch.cat([wc[:, :d], wc[:, 2 * d :]], 1), c=-(-(wc.shape[1] - d) // 8) * 8)
        self.cmp_ctx = _w(wc[:, d : 2 * d]), _b(u.compressor.bias)
        self.attn = [_cnblock1d(b) for b in u.refine if isinstance(b, CNBlock1d)]
        self.conv2d = [_cnblock2d(b) for b in u.refine if isinstance(b, CNBlock2d)]
        self.final = _w(u.final_conv.weight), _b(u.final_conv.bias)
        fh, vh = (cast("list[torch.nn.Conv2d]", list(h)) for h in (net.flow_head, net.visconf_head))
        self.h1 = _w(torch.cat([fh[0].weight, vh[0].weight])), _b(torch.cat([_bias(fh[0]), _bias(vh[0])]))
        w2 = fh[2].weight.new_zeros(8, 4 * d, 3, 3)
        w2[:2, : 2 * d], w2[2:4, 2 * d :] = fh[2].weight, vh[2].weight
        self.h2 = _w(w2), _b(torch.cat([_bias(fh[2]), _bias(vh[2])]), 8)
        uw = cast("list[torch.nn.Conv2d]", list(net.upsample_weight))
        self.u1 = _w(uw[0].weight), _b(uw[0].bias)
        self.u2 = _w(0.25 * uw[2].weight), _b(0.25 * _bias(uw[2]))

    def c(
        self, x: torch.Tensor, wb: tuple[torch.Tensor, torch.Tensor], act: int = 0, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        p = wb[0].shape[-1] // 2
        return self.conv(x, wb[0], wb[1], None, [p, p], [1, 1], act, out=out)

    def window(  # noqa: PLR0913, PLR0917 - AllTracker.window's arguments
        self, net: AllTracker, anchor: torch.Tensor, fmaps: torch.Tensor, flows8: torch.Tensor, visconfs8: torch.Tensor,
        iters: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # fmt: skip
        """`AllTracker.window` on the kernels."""
        s, _, h, w = fmaps.shape
        corr_fn = _Pyramid(anchor.half(), fmaps.half())
        ys, xs = torch.meshgrid(
            torch.arange(h, device=anchor.device, dtype=torch.float32),
            torch.arange(w, device=anchor.device, dtype=torch.float32),
            indexing="ij",
        )
        coords1 = torch.stack((xs, ys))[None]
        f1 = anchor.half()[None].expand(s, -1, -1, -1)
        flowfeat, ctxfeat = (f1, f1) if net.tiny else f1.split(DIM, 1)
        ctxfeat = ctxfeat + net.time_embed(s).half()[:, :, None, None]
        ctx = self.c(ctxfeat.contiguous(memory_format=CL), self.cmp_ctx)  # compressor context term + bias

        def new(c: int) -> torch.Tensor:
            return torch.empty((s, c, h, w), device=anchor.device, dtype=torch.float16, memory_format=CL)

        flow, state = new(8).zero_(), new(self.cmp.shape[1]).zero_()
        state[:, :DIM] = flowfeat
        flowfeat = state[:, :DIM]
        for _ in range(iters):
            corr = _sample_windows(corr_fn, coords1 + flows8, self.ccp - self.cc)
            state[:, 2 * DIM : 2 * DIM + 2] = visconfs8
            flow[:, :2] = flows8
            mot = new(2 * DIM)
            self.c(self.c(corr, self.c1, self.relu), self.c2, self.relu, mot[:, : self.c2[0].shape[0]])
            self.c(self.c(flow, self.f1, self.relu), self.f2, self.relu, mot[:, self.c2[0].shape[0] :])
            self.c(mot, self.mc, self.relu, state[:, DIM : 2 * DIM])
            state[:, 2 * DIM - 2 : 2 * DIM] = flows8
            del corr, mot
            x = self.conv(state, self.cmp, None, ctx, [0, 0], [1, 1], 0)
            for attn, conv in zip(self.attn, self.conv2d, strict=True):
                x = conv(attn(x))
            self.c(x, self.final, out=flowfeat)
            d = self.c(self.c(flowfeat, self.h1, self.relu), self.h2)
            flows8 = flows8 + d[:, :2].float()
            visconfs8 = visconfs8 + d[:, 2:4].float()
        return flows8, visconfs8, self.c(self.c(flowfeat, self.u1, self.relu), self.u2)


class Kernels(Portable):
    """The fp16 pass with the ConvNeXt blocks, the update block and the heads on the fused-conv / GEMM kernels."""

    replays = False  # no CUDA graphs

    def __init__(self, ctx: Context) -> None:
        """The portable network with kernel forwards (fp16 weights repacked once)."""
        super().__init__(ctx)
        # Fold LayerScale and the attention and upsampling scales before rounding. Packed forwards own
        # their tensors, so the source layers can go before casting the remaining encoder convolutions.
        net = self.net
        update = _Update(net)
        net.window = functools.partial(update.window, weakref.proxy(net))  # ty: ignore[invalid-assignment, invalid-argument-type]  # per-instance override
        del net.update_block, net.flow_head, net.visconf_head, net.upsample_weight
        for m in net.modules():
            if isinstance(m, CNBlock2d):
                m.forward = _cnblock2d(m)  # ty: ignore[invalid-assignment]  # per-instance override
                del m.block, m.layer_scale
            elif isinstance(m, LayerNorm2d):
                override(m, _norm2d)
        half_weights(net, channels_last=False)
        cudnn_hacc.load(ctx.device)
        cudnn_hacc.route_convs(net.modules(), exact=True)
        if net.tiny:
            net.fnet.forward = _resnet.stages(net.fnet, 8)  # ty: ignore[invalid-assignment]  # per-instance override

    def module(self) -> torch.nn.Module:
        """No exportable module: the blocks run kernel launches."""
        return Runner.module(self)


class _Graph(Portable):
    """The offline pass per query frame as one exported graph (the grouping by start frame stays eager)."""

    def _run(self, video: torch.Tensor, queries: torch.Tensor, group: int) -> dict[str, torch.Tensor]:
        size = (video.shape[-2], video.shape[-1])
        return track(
            self.net, lambda t: video[t : t + 1], video.shape[0], size, queries, self.ctx.params, self.amp, group
        )

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        del size
        video = torch.cat([frames(t) for t in range(n)])
        starts = queries[:, 0].long()
        tracks, vis = queries.new_zeros(n, queries.shape[0], 2), queries.new_zeros(n, queries.shape[0])
        for t0 in starts.unique().tolist():
            sel = (starts == t0).nonzero()[:, 0]
            out = self._run(video, queries[sel], t0)
            tracks[:, sel], vis[:, sel] = out["tracks"], out["visibility"]
        return {"tracks": tracks, "visibility": vis}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced.
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_Graph, attrs=(), methods=("_run",), half_wino_f32=True)}
