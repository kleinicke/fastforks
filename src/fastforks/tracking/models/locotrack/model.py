"""LocoTrack runners: weights -> network and the offline forward pass.

LocoTrack sees the whole video at once. Frames are resized to 256 x 256 (bilinear, antialiased; the TAP-Vid protocol
resizes before, so the eval feeds 256 x 256 frames), scaled to `[-1, 1]` and encoded `FRAME_CHUNK` at a time; the
queries run `QUERY_CHUNK` at a time (as upstream's inference; each query is computed on its own). A query `(t, x, y)`
in input pixels becomes the point `(t, y, x)` in the continuous 256 x 256 frame; the tracks come back the same way.
The visibility is upstream's `(1 - sigmoid(occlusion)) * (1 - sigmoid(expected_dist))` (visible where it is > 0.5).
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import fp16_accumulate, fp32_accumulate, half_weights
from fastforks._core.mlx_cast import to_float32
from fastforks._core.patch import override
from fastforks._core.tracing import exporting_for_mlx
from fastforks.kernels.locotrack_sample import (
    add_layer_norm,
    group_norm_relu,
    has_add_layer_norm,
    initial_heat,
    instance_norm_relu,
    neighborhood,
)
from fastforks.tracking._mlx import port as mlx_port
from fastforks.tracking._mlx import scale_xy
from fastforks.tracking._runner import Forward, NoParams, Runner

from .net.locotrack import (
    PIPS_ITERS,
    SIZE,
    SUPPORT,
    BlockV2,
    CMDTop,
    Conv2dSamePadding,
    Features,
    LocoTrack,
    MultiHeadAttention,
    PIPSTransformer,
    alibi_bias,
    posenc,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.tracking._runner import Context

    class _Packed(LocoTrack):
        cmdtop_dense: list[Callable[[torch.Tensor], torch.Tensor]]
        heat_weight: torch.Tensor


FRAME_CHUNK = 16  # fixed: memory chunking of the feature pass, not an architecture value
MPS_FRAME_CHUNK = 4  # fixed: the same on MPS, where smaller chunks cost no time but save memory
QUERY_CHUNK = 64  # fixed: upstream's inference chunk
# the MLX export unrolls every chunk (256 bench queries: 4 x 64); 128 halves the refinement's trace, export 5.4 -> 3.4 s
# at 4 % more warm time (256: 2.3 s, 8 %). Each query is computed on its own, so the chunk does not change the tracks.
MLX_QUERY_CHUNK = 128  # fixed: export trace size of the MLX graph port (the hand network runs QUERY_CHUNK)
CORR_PAD = 56  # fixed: the 49 support columns of the local correlation padded to a multiple of 8 (aligned fp16 rows)
GELU = 5  # fixed: fused-epilogue activation code of exact GELU (fastforks._optimize.conv_ops)


def _join(chunks: list[torch.Tensor]) -> torch.Tensor:
    """The chunks as one tensor, without keeping the chunks alive next to it (the per-frame features: peak memory)."""
    out = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
    chunks.clear()
    return out


def build(ctx: Context) -> LocoTrack:
    """The variant's network (base or small, from the mixer width of the weights)."""
    sd = ctx.state_dict(key="state_dict", strip="model.")
    size = "base" if sd["torch_pips_mixer.input_proj.weight"].shape[0] == 384 else "small"  # noqa: PLR2004
    net = LocoTrack(size)
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net


def track(  # noqa: PLR0913, PLR0917 - the runner call's arguments plus the autocast dtype
    net: LocoTrack,
    frames: Callable[[int], torch.Tensor],
    n: int,
    size: tuple[int, int],
    queries: torch.Tensor,
    amp: torch.dtype | None,
) -> dict[str, torch.Tensor]:
    """`{"tracks": [T, Q, 2], "visibility": [T, Q]}` of frames `frames(t)` `[1, 3, H, W]` in `[0, 1]`."""
    h, w = size
    sx, sy = SIZE / w, SIZE / h
    queries = to_float32(queries)  # the coordinates stay float32 in a float16 MLX replay (Python-float factors)
    region = torch.autocast(queries.device.type, amp) if amp is not None else contextlib.nullcontext()
    grids: list[list[torch.Tensor]] = [[], [], []]
    with region:
        step = MPS_FRAME_CHUNK if queries.device.type == "mps" else FRAME_CHUNK
        for s in range(0, n, step):
            video = torch.cat([frames(t) for t in range(s, min(n, s + step))])
            if video.shape[-2:] != (SIZE, SIZE):
                video = F.interpolate(video, (SIZE, SIZE), mode="bilinear", align_corners=False, antialias=True)
            for g, f in zip(grids, net.frame_features(video * 2 - 1), strict=True):
                g.append(f)
            del video
        q = torch.cat([queries[:, :1], scale_xy(queries[:, 1:] + 0.5, sx, sy).flip(-1)], 1)[None]  # (t, y, x)
        f = net.features(tuple(_join(g) for g in grids), q)
        points, vis = [], []
        chunk = MLX_QUERY_CHUNK if exporting_for_mlx() else QUERY_CHUNK
        for s in range(0, q.shape[1], chunk):
            p, occ, expd = net.track(f, q, slice(s, s + chunk))
            points.append(p[0])
            vis.append(((1 - to_float32(occ).sigmoid()) * (1 - to_float32(expd).sigmoid()))[0])
    tracks = scale_xy(to_float32(torch.cat(points)).transpose(0, 1), 1 / sx, 1 / sy) - 0.5
    return {"tracks": tracks, "visibility": torch.cat(vis).T}


class Portable(Runner):
    """Plain PyTorch."""

    dtypes = ("float32", "float16")
    Params = NoParams

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = build(ctx).eval().requires_grad_(requires_grad=False).to(ctx.device)
        self.amp = torch.float16 if ctx.dtype == "float16" else None
        if self.amp is not None and ctx.device.type == "cuda" and ctx.mode == "portable":
            # Autocast would recast these frozen weights for every query chunk and refinement.
            # Kernels packs the original weights before converting the remaining convolutions.
            half_weights(self.net, channels_last=False)

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        return track(self.net, frames, n, size, queries, self.amp)

    def module(self) -> torch.nn.Module:
        """The network with the resizing; `forward(video [T, 3, H, W], queries [Q, 3])`."""
        amp = self.amp

        def fn(net: LocoTrack, video: torch.Tensor, queries: torch.Tensor) -> dict[str, torch.Tensor]:
            size = (video.shape[-2], video.shape[-1])
            return track(net, lambda t: video[t : t + 1], video.shape[0], size, queries, amp)

        return Forward(self.net, fn)


def _w4(w: torch.Tensor) -> torch.Tensor:
    """A Linear weight `[out, in]` as the fused GEMM's fp16 `[out, in, 1, 1]` channels-last filter."""
    return w.detach().half().reshape(*w.shape, 1, 1).contiguous(memory_format=torch.channels_last)


def _b(*layers: torch.nn.Linear) -> torch.Tensor:
    """The layers' biases, concatenated, in fp16."""
    return torch.cat([cast("torch.Tensor", m.bias).detach() for m in layers]).half()


def _mixer(m: PIPSTransformer) -> Callable[[torch.Tensor], torch.Tensor]:
    """`PIPSTransformer.forward` on fused GEMMs in fp16.

    One q/k/v GEMM, the MLP with an exact-GELU epilogue, the ALiBi bias cached per length; the residual stream stays
    float32. The input projection (854 features, which the fused GEMM does not take) stays on cuBLAS.
    """
    from fastforks._optimize.conv_ops import lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

    wi, bi = m.input_proj.weight.detach().half(), _b(m.input_proj)  # 854 inputs: not a multiple of 8, cuBLAS
    wo, bo = m.output_proj.weight.detach()[:4].half(), m.output_proj.bias.detach()[:4].half()
    layers = []
    for layer in cast("list[torch.nn.ModuleDict]", list(m.transformer.layers)):
        a = cast("MultiHeadAttention", layer["attn"])
        up, down = (cast("torch.nn.Linear", layer["dense"][i]) for i in (0, 2))  # ty: ignore[not-subscriptable]
        qkv = (a.query_proj, a.key_proj, a.value_proj)
        w = (_w4(torch.cat([p.weight for p in qkv])), _b(*qkv), _w4(a.final_proj.weight), _b(a.final_proj))
        norm1 = cast("torch.nn.LayerNorm", layer["layer_norm1"])
        norm2 = cast("torch.nn.LayerNorm", layer["layer_norm2"])
        layers.append((norm1, *w, norm2, _w4(up.weight), _b(up), _w4(down.weight), _b(down)))
    heads, ln_out = m.heads, m.transformer.ln_out
    cached_bias: torch.Tensor | None = None
    norms = [ln for layer in layers for ln in (layer[0], layer[5])] + [ln_out]
    fused = (
        wi.device.type == "cuda"
        and has_add_layer_norm(wi.device)
        and all(
            ln.weight is not None and ln.weight.dtype == torch.float32 and ln.normalized_shape[0] % 128 == 0
            for ln in norms
        )
    )

    def forward(x: torch.Tensor) -> torch.Tensor:
        nonlocal cached_bias
        n, t, _ = x.shape
        # The bias is quadratic in clip length. All the chunks of a clip share it.
        bias = cached_bias
        if bias is None or bias.shape[-1] != t:
            cached_bias = bias = alibi_bias(heads, t, x.device).half()
        h = F.linear(x.half(), wi, bi).float()
        if fused:  # h += y and the next LayerNorm in fp16 as one pass over the float32 stream
            y = None
            for ln1, wqkv, bqkv, wf, bf, ln2, w1, b1, w2, b2 in layers:
                q, k, v = lin(add_layer_norm(h, y, ln1), wqkv, bqkv).view(n, t, 3, heads, -1).permute(2, 0, 3, 1, 4)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
                a = add_layer_norm(h, lin(a.transpose(1, 2).reshape(n, t, -1), wf, bf), ln2)
                y = lin(lin(a, w1, b1, act=GELU), w2, b2)
            return F.linear(add_layer_norm(h, y, ln_out), wo, bo)
        for ln1, wqkv, bqkv, wf, bf, ln2, w1, b1, w2, b2 in layers:
            q, k, v = lin(ln1(h).half(), wqkv, bqkv).view(n, t, 3, heads, -1).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            h = h + lin(y.transpose(1, 2).reshape(n, t, -1), wf, bf)
            h = h + lin(lin(ln2(h).half(), w1, b1, act=GELU), w2, b2)
        return F.linear(ln_out(h).half(), wo, bo)

    return forward


def _dense(conv: torch.nn.Conv2d, shape: tuple[int, int, int]) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """The "SAME" convolution (without bias) of a `[C, H, W]` map as a float32 `[C * H * W, C' * H' * W']` matrix."""
    n = shape[0] * shape[1] * shape[2]
    weight = torch.nn.Parameter(conv.weight.detach().float(), requires_grad=False)
    kh, kw = conv.kernel_size
    sh, sw = conv.stride
    probe = Conv2dSamePadding(shape[0], conv.out_channels, (kh, kw), (sh, sw), padding=0, bias=False)
    probe.weight = weight
    out = Conv2dSamePadding.forward(probe, torch.eye(n, device=weight.device).view(n, *shape))
    return out.reshape(n, -1), cast("tuple[int, int, int]", tuple(out.shape[1:]))


_Rows = list[tuple[int, int, torch.Tensor, torch.Tensor]]  # per output row: input columns k0:k1, weight, bias


def _first_rows(m: torch.Tensor, bias: torch.Tensor) -> list[_Rows] | None:
    """The first CMDTop conv per direction and output row as GEMMs over only the input rows that row reads.

    `m` `[49 target, CORR_PAD support, 2, C, h, w]` (the dense map) and `bias` `[2, C, h, w]`. The first direction
    reads the correlation as it is (rows target-major), the second its transpose (support-major, target padded to
    CORR_PAD): in both the conv's spatial axis is the major one, so an output row reads one contiguous column range.
    None where that does not halve the dense GEMM's work (base: 2744 x 2048 -> ~1.9 M MACs per track point; small,
    a 5 x 5 conv with stride 4, reads 4 of 7 rows per output row).
    """
    s2 = SUPPORT**2
    second = F.pad(m[:, :s2, 1].transpose(0, 1), (0, 0, 0, 0, 0, 0, 0, CORR_PAD - s2))  # [support, target, C, h, w]
    out = []
    for d, md in enumerate((m[:, :, 0], second)):
        rows: _Rows = []
        for oy in range(md.shape[-2]):
            w = md[..., oy, :]  # [49 spatial, CORR_PAD, C, w]
            used = w.reshape(SUPPORT, -1).abs().amax(1).nonzero().flatten().tolist()  # spatial rows this row reads
            k0, k1 = used[0] * SUPPORT * CORR_PAD, (used[-1] + 1) * SUPPORT * CORR_PAD
            dense = w.reshape(s2 * CORR_PAD, -1)[k0:k1].t().half().contiguous()
            rows.append((k0, k1, dense, bias[d, :, oy, :].reshape(-1).half()))
        out.append(rows)
    work = sum(w.numel() for rows in out for _, _, w, _ in rows)
    return out if 2 * work < m.numel() else None


def _first_stage(corr: torch.Tensor, rows: list[_Rows], shape: tuple[int, int, int]) -> torch.Tensor:
    """`[B, 49 * CORR_PAD]` correlation -> first-conv outputs `[B * 2, h * C * w]` (direction-major, then row-major).

    Every GEMM writes its output row in place (strided `out`); the second direction reads the transposed correlation.
    """
    b, s2 = corr.shape[0], SUPPORT**2
    c, h, w = shape
    y = corr.new_empty(b, 2, h, c * w)
    swapped = F.pad(corr.view(b, s2, CORR_PAD)[..., :s2].transpose(1, 2), (0, CORR_PAD - s2)).view(b, -1)
    for d, (x, rws) in enumerate(zip((corr, swapped), rows, strict=True)):
        for oy, (k0, k1, weight, bias) in enumerate(rws):
            torch.addmm(bias, x[:, k0:k1], weight.t(), out=y[:, d, oy])
    return y.view(2 * b, -1)


def _cmdtop(cmd: CMDTop) -> Callable[[torch.Tensor], torch.Tensor]:
    """`CMDTop` on the correlation `[B, 49 * CORR_PAD]` (target x zero-padded support) as fp16 GEMMs.

    On a 7 x 7 map every "SAME" conv is a small linear map: the first one, for both directions at once (the support
    or the target as channels), reads the correlation in its bmm layout (no permute, no cat), split per output row
    where that skips most zeros (`_first_rows`); the later ones take both directions as one batch, the next dense
    map's rows reordered to the first one's (row, channel, column) output. GroupNorm + ReLU run in one kernel
    (float32 statistics, fp16 out); the GEMMs accumulate in fp32 like the convs (cuDNN).
    """
    seqs = [cast("torch.nn.Sequential", s) for s in cmd.conv]
    first = cast("torch.nn.Conv2d", seqs[0][0])
    m, shape = _dense(first, (SUPPORT**2, SUPPORT, SUPPORT))  # rows (target, support): the second direction
    s2 = SUPPORT**2
    swapped = m.view(s2, s2, -1).transpose(0, 1)  # rows (target, support) of the first direction (support channels)
    m = torch.cat([swapped, m.view(s2, s2, -1)], -1)  # [target, support, 2 * C1 * h * w]
    m = F.pad(m, (0, 0, 0, CORR_PAD - s2)).reshape(s2 * CORR_PAD, -1)
    hw = shape[1] * shape[2]
    bias = cast("torch.Tensor", first.bias).detach().float().repeat_interleave(hw).repeat(2)
    rows1 = _first_rows(m.view(s2, CORR_PAD, 2, *shape), bias.view(2, *shape))
    stage1 = (m.t().half().contiguous(), bias.half()) if rows1 is None else None
    stages, last = [], shape
    for seq in seqs[1:]:
        conv = cast("torch.nn.Conv2d", seq[0])
        m, out = _dense(conv, last)
        if rows1 is not None and not stages:  # input rows (c, y, x) -> the split first stage's (y, c, x)
            m = m.view(*last, -1).transpose(0, 1).reshape(m.shape)
        b = cast("torch.Tensor", conv.bias).detach().float().repeat_interleave(out[1] * out[2])
        stages.append((m.t().half().contiguous(), b.half()))
        last = out
    norms = []
    for seq in seqs:
        gn = cast("torch.nn.GroupNorm", seq[1])
        norms.append((gn.num_groups, gn.weight.detach().half(), gn.bias.detach().half(), gn.eps))

    def forward(corr: torch.Tensor) -> torch.Tensor:
        b = corr.shape[0]
        with torch.autocast("cuda", enabled=False), fp32_accumulate():
            if stage1 is None:
                y = group_norm_relu(_first_stage(corr, cast("list[_Rows]", rows1), shape), norms[0], a=shape[1])
            else:
                y = group_norm_relu(F.linear(corr, *stage1).view(2 * b, -1), norms[0])
            for (w, bias), norm in zip(stages, norms[1:], strict=True):
                y = group_norm_relu(F.linear(y.view(-1, w.shape[1]), w, bias), norm)
            c, h, w_ = last
            return y.view(b, 2 * c, h * w_).mean(-1) if h * w_ > 1 else y.view(b, 2 * c)

    return forward


def _refine(  # noqa: PLR0913, PLR0917 - same signature as LocoTrack.refine
    net: _Packed,
    supports: list[torch.Tensor],
    points: torch.Tensor,
    occ: torch.Tensor,
    expd: torch.Tensor,
    f: Features,
    *,
    correlate: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample the local grids directly into the fp16 layouts consumed by the three batched GEMMs.

    `supports` are the `[B, Q, 7, 7, C]` query supports or, from `_track`, their `_query` layouts.
    """
    b, n, t, _ = points.shape
    bmm = torch.bmm if correlate is None else correlate
    corrs = []
    for support, grid, cmdtop in zip(supports, f.grids, net.cmdtop_dense, strict=True):
        samples = neighborhood(grid, points, round_xy=False).view(b * n, t * SUPPORT**2, -1)
        query = support if support.dim() == 3 else _query(support)  # noqa: PLR2004 - prepared [B * Q, CORR_PAD, C]
        corr = bmm(samples, query.transpose(1, 2))  # [bn, t * 49, CORR_PAD]: aligned rows, zero padding columns
        corrs.append(cmdtop(corr.view(b * n * t, -1)).view(b, n, t, -1))
    delta = points[..., :-1, :] - points[..., 1:, :]
    rel = torch.cat([F.pad(delta, (0, 0, 0, 1)), F.pad(-delta, (0, 0, 1, 0))], -1) / SIZE
    x = torch.cat([occ[..., None], expd[..., None], *corrs, posenc(rel)], -1)
    update = net.torch_pips_mixer(x.reshape(b * n, t, -1)).reshape(b, n, t, -1).float()
    return points + update[..., :2], occ + update[..., 2], expd + update[..., 3]


def _query(support: torch.Tensor) -> torch.Tensor:
    """A `[B, Q, 7, 7, C]` query support as the fp16 `[B * Q, CORR_PAD, C]` operand of the local correlation."""
    rows = support.reshape(-1, SUPPORT**2, support.shape[-1])
    return F.pad(rows, (0, 0, 0, CORR_PAD - SUPPORT**2)).to(torch.float16)


def _track(
    net: LocoTrack, f: Features, queries: torch.Tensor, chunk: slice
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`LocoTrack.track` with the correlation operands of the chunk's supports built once, not per refinement."""
    supports = [s[:, chunk] for s in f.supports]
    centre = [s[:, :, SUPPORT // 2, SUPPORT // 2] for s in supports]
    points, occ, expd = net.initial(f, (centre[0], centre[1]), queries[:, chunk])
    prepared = [_query(s) for s in supports]
    for _ in range(PIPS_ITERS):
        points, occ, expd = net.refine(prepared, points, occ, expd, f)
    return points, occ, expd


def _correlate_fp32(samples: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Accumulate the local dot products in FP32 while keeping the autocast output dtype."""
    with fp32_accumulate():
        return torch.bmm(samples, query)


def _refine_small(  # noqa: PLR0913, PLR0917 - same signature as LocoTrack.refine
    net: _Packed,
    supports: list[torch.Tensor],
    points: torch.Tensor,
    occ: torch.Tensor,
    expd: torch.Tensor,
    f: Features,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce correlation rounding error before each LocoTrack-S position update."""
    return _refine(net, supports, points, occ, expd, f, correlate=_correlate_fp32)


def _same_conv(conv: Conv2dSamePadding, x: torch.Tensor) -> torch.Tensor:
    """Use the convolution's implicit symmetric halo and explicitly pad only a trailing odd pixel."""
    h, w = x.shape[-2:]
    sh, sw = conv.stride
    kh, kw = conv.kernel_size
    ph, pw = max(kh - (h - 1) % sh - 1, 0), max(kw - (w - 1) % sw - 1, 0)
    if ph % 2 or pw % 2:
        x = F.pad(x, (0, pw % 2, 0, ph % 2))
    return F.conv2d(x, conv.weight, conv.bias, conv.stride, (ph // 2, pw // 2))


def _norm_relu(norm: torch.nn.InstanceNorm2d, x: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """`relu(norm(x))`: the channels-last fp16 kernel (float32 statistics) where it applies.

    `F.instance_norm` copies a channels-last map to NCHW and back (516 copies, 12.9 ms of 72 ms at 480 x 854).
    """
    c = x.shape[1]
    if x.dtype == torch.float16 and c % 8 == 0 and c <= 256 and 256 % (c // 8) == 0:  # noqa: PLR2004
        return instance_norm_relu(
            x, cast("torch.Tensor", norm.weight), cast("torch.Tensor", norm.bias), norm.eps, inplace=inplace
        )
    return torch.relu(norm(x))


def _block(block: BlockV2, x: torch.Tensor) -> torch.Tensor:
    """`BlockV2.forward` on channels-last fp16 maps (the shortcut and the group outputs are never overwritten)."""
    shortcut = x
    x = _norm_relu(block.bn_0, x)
    if block.proj_conv is not None:
        shortcut = block.proj_conv(x)
    x = _norm_relu(block.bn_1, block.conv_0(x), inplace=True)
    return block.conv_1(x) + shortcut


def _frame_features(net: LocoTrack, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`LocoTrack.frame_features` stored in fp16: the unit features are normalised in fp32 and rounded once.

    Every consumer reads them in fp16 (the cost einsums and the local correlations under autocast); fp32 grids were
    cast again per query chunk and held 176 MiB at 24 frames (fp16: 88 MiB).
    """
    out = []
    for f in net.resnet_torch(frames.contiguous(memory_format=torch.channels_last)):
        x = f.permute(0, 2, 3, 1)
        norm = torch.sqrt(torch.clamp(torch.sum(torch.square(x), -1, keepdim=True), min=1e-12))
        out.append(torch.div(x, norm, out=torch.empty_like(x, dtype=torch.float16)))
    highest, hires, lowres = out
    return hires, lowres, highest


def _initial(
    net: _Packed, f: Features, query: tuple[torch.Tensor, torch.Tensor], queries: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`LocoTrack.initial` under fp16 autocast with one fused kernel from the two cost volumes to points and statistics.

    The torch path spent 15.9 ms of locotrack-s's 480 x 854 bench call in ~30 small kernels per query chunk (upsample,
    cat, conv, reductions, softmax, soft argmax); the kernel keeps its precision (fp32 upsample, statistics and softmax,
    fp16 conv operands and output).
    """
    hires_q, lowres_q = query
    cost = torch.einsum("bnc,bthwc->tbnhw", lowres_q, f.grids[1])
    cost_hires = torch.einsum("bnc,bthwc->tbnhw", hires_q, f.grids[0])
    t, b, n, h, w = cost_hires.shape
    points, stats = initial_heat(cost_hires.reshape(-1, h, w), cost.reshape(-1, *cost.shape[3:]), net.heat_weight, t)
    occ = to_float32(net.occ_linear(stats)).reshape(t, b, n, 2).permute(1, 2, 0, 3)
    points = points.view(b, n, t, 2)
    is_query = torch.round(queries[..., :1]) == torch.arange(t, device=queries.device)  # [B, N, T]
    points = torch.where(is_query[..., None], queries[:, :, None, 1:].flip(-1), points)
    return points, occ[..., 0], occ[..., 1]


class Kernels(Portable):
    """The fp16 portable pass with the refinement transformer on fused-GEMM kernels and fp16 accumulation."""

    def __init__(self, ctx: Context) -> None:
        """The portable network with the kernel forward of the mixer (fp16 weights captured in a closure)."""
        super().__init__(ctx)
        for layer in self.net.modules():
            if isinstance(layer, Conv2dSamePadding):
                override(layer, _same_conv)
        packed = cast("_Packed", self.net)
        packed.cmdtop_dense = [_cmdtop(cast("CMDTop", cmd)) for cmd in self.net.cmdtop]
        small = ctx.variant.ref == "locotrack-s@1" and ctx.user_weights is None and ctx.user_state is None
        override(self.net, _refine_small if small else _refine, "refine")
        override(self.net, _track, "track")
        mixer = self.net.torch_pips_mixer
        mixer.forward = _mixer(mixer)  # ty: ignore[invalid-assignment]  # per-instance override
        # Both packed forwards retain the weights and norms they need. Release the original
        # projections and CMDTop convolutions before casting the remaining network.
        del self.net.cmdtop[:]
        del mixer.input_proj, mixer.output_proj, mixer.transformer
        if self.amp == torch.float16:
            # requires_grad=False weights miss autocast's weight cache: every conv cast its fp32 weight to fp16 per
            # frame chunk and per refinement; stored in fp16 the outputs are bit-identical (480 x 854: 118 -> 116 ms,
            # 80 MiB less reserved)
            half_weights(self.net, channels_last=False)
            self.net.resnet_torch.to(memory_format=torch.channels_last)
            for layer in self.net.resnet_torch.modules():
                if isinstance(layer, BlockV2):
                    override(layer, _block)
            conv = self.net.cost_conv
            heat = [conv.weight.detach().float().flatten(), cast("torch.Tensor", conv.bias).detach().float()]
            packed.heat_weight = torch.cat(heat)  # the fp16 weights as the kernel reads them
            override(self.net, _initial, "initial")
            override(self.net, _frame_features, "frame_features")

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        with fp16_accumulate():
            return super().__call__(frames, n, size, queries)

    def module(self) -> torch.nn.Module:
        """No exportable module: the mixer runs kernel launches."""
        return Runner.module(self)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced.
GRAPH_RUNNERS = {"portable_mlx": mlx_port(Portable)}
