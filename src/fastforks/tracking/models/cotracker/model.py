"""CoTracker3 runners: weights -> network and the offline / online tracking loops of upstream's predictors.

Frames are resized to 384 x 512 (bilinear, align_corners=True, as `CoTrackerPredictor`) and scaled to `[-1, 1]`; a
query `(t, x, y)` in input pixels is scaled by `(511 / (W - 1), 383 / (H - 1))` and the tracks come back the same way.

- offline (`CoTrackerPredictor` with queries, except for the visibility): a 6 x 6 support grid of frame-0 queries is
  added (dropped from the output), the whole video is one window, 6 iterations; a track is set to its query on the
  query frame and visible there.
- online (`CoTrackerOnlinePredictor`, as upstream's TAP-Vid evaluation): windows of 16 frames, 8 new frames per step;
  a query's support features come from the window that first contains its frame, and a window starts from the
  previous window's tracks on the 8 shared frames.

A point is visible where visibility x confidence > 0.6, upstream's evaluation rule for both models (its offline demo
predictor uses visibility > 0.9 alone and hides many visible points). The returned visibility is that score `p`,
rescaled piecewise linearly so that the API's 0.5 is the threshold (`[0, thr] -> [0, 0.5]`, `[thr, 1] -> [0.5, 1]`).

Same network maths as upstream, different evaluation order (all runners, also float32):
- correlation: the 7 x 7 window of a track point shares one fractional offset, so instead of bilinearly sampling the
  128-d features at 49 sub-pixel points, the enclosing 8 x 8 integer window is gathered (border = index clamp, as
  upstream's border padding), correlated with the query's 49 support features in one batched GEMM and the
  correlations are interpolated (bilinear interpolation is linear in the features). The support features are the
  same gather at the query frame. Queries are processed in chunks (memory), the feature pyramid is kept flattened
  `[T * h * w, 128]` in the compute dtype.
- attention through `scaled_dot_product_attention`; the feature CNN in chunks of `FRAME_CHUNK` frames; online, the 8
  frames two windows share are encoded once.
- float16 (CUDA): the feature CNN (channels-last; InstanceNorm as one `var_mean` + `addcmul`), the feature pyramid,
  the correlation and its MLP and the update transformer run in float16; feature normalisation and pooling, positions,
  visibility and confidence in float32.

MLX (`mlx_net`): a hand-written network, not a translated graph (the old wiring stays as `GRAPH_RUNNERS`, selected by
`FASTFORKS_MLX_GRAPH=1`). The feature CNN runs one frame at a time with the instance norm as a layer norm over the
spatial axis; the correlation MLP's second layer is composed with the transformer's input projection; the track state
(positions, visibility and confidence logits) and the projected time embedding stay float32 in every dtype.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.checkpoint import check_fits
from fastforks._core.patch import override, weak_method
from fastforks.kernels import cotracker_corr, cotracker_window
from fastforks.kernels.cudnn_hacc import route_convs
from fastforks.shared import mlx_wrap
from fastforks.tracking import _resnet
from fastforks.tracking._clip import read_frames
from fastforks.tracking._mlx import port as mlx_port
from fastforks.tracking._runner import Forward, Runner

from .net.blocks import Attention
from .net.cotracker3_offline import CoTrackerThreeOffline
from .net.cotracker3_online import CoTrackerThreeBase, CoTrackerThreeOnline, posenc
from .net.model_utils import get_points_on_a_grid
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.tracking._runner import Context

    from .net.blocks import AttnBlock
    from .net.cotracker import CrossAttnBlock, EfficientUpdateFormer

SIZE = (384, 512)  # fixed: upstream model_resolution (H, W), the predictor's interp_shape
ITERS = 6  # fixed: upstream predictors' iterations
SUPPORT_GRID = 6  # fixed: the offline predictor's support grid (6 x 6 frame-0 queries)
THRESHOLD = 0.6  # fixed: upstream's evaluation threshold on visibility x confidence
FRAME_CHUNK = 16  # fixed: memory chunking of the feature CNN, not an architecture value
FAST_WINDOW = True  # fixed: implementation switch, not an architecture constant
"""Kernels: the correlation windows from `cotracker_window` (16-byte loads, same values)."""
FUSED_CORRELATION = True  # fixed: implementation switch, not an architecture constant
"""Kernels: window, support GEMM and interpolation in one `cotracker_window.correlate` pass (not bit-equal: the fp32
tensor-core sums round to fp16 in another order; within the goldens). Orin Nano offline 480x640: 920 -> 740 ms."""


def load_weights(ctx: Context) -> dict[str, torch.Tensor]:
    """The variant's checkpoint tensors."""
    return ctx.state_dict(strip="")


def build(ctx: Context) -> CoTrackerThreeBase:
    """The variant's network (upstream `build_cotracker(stride=4, corr_radius=3, window_len)`)."""
    p = cast("Params", ctx.params)
    cls = CoTrackerThreeOnline if p.online else CoTrackerThreeOffline
    net = cls(stride=4, corr_radius=3, window_len=p.window_len)
    sd = load_weights(ctx)
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net


def _sdpa(
    self: Attention, x: torch.Tensor, context: torch.Tensor | None = None, attn_bias: None = None
) -> torch.Tensor:
    """`Attention.forward` through `scaled_dot_product_attention` (no mask: upstream's inference passes none)."""
    del attn_bias
    b, n1, c = x.shape
    h = self.heads
    q = self.to_q(x).view(b, n1, h, c // h).transpose(1, 2)
    context = x if context is None else context
    k, v = self.to_kv(context).view(b, context.shape[1], 2, h, c // h).permute(2, 0, 3, 1, 4)
    y = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
    return self.to_out(y.transpose(1, 2).reshape(b, n1, c))


def _inorm(x: torch.Tensor) -> torch.Tensor:
    """InstanceNorm2d (no affine, eps 1e-5) of a float16 channels-last map: float32 statistics, one `addcmul`."""
    v, m = torch.var_mean(x, dim=(2, 3), keepdim=True, unbiased=False)
    a = (v.float() + 1e-5).rsqrt()
    return torch.addcmul((-m.float() * a).to(x.dtype), x, a.to(x.dtype))


def _calibrate(p: torch.Tensor, thr: float) -> torch.Tensor:
    """Upstream's score rescaled so that `thr` -> 0.5 (piecewise linear, monotone, [0, 1] -> [0, 1])."""
    return torch.where(p < thr, p * (0.5 / thr), 0.5 + (p - thr) * (0.5 / (1 - thr)))


class Core:
    """The network's tracking maths on one video (batch 1) in the compute dtype; see the module docstring."""

    correlation_rows = 16384  # (query, frame) pairs per correlation chunk

    def __init__(self, net: CoTrackerThreeBase, *, half: bool) -> None:
        """Cast / patch the network for `half` (float16) or float32."""
        self.net, self.dt = net, torch.float16 if half else torch.float32
        self.r = net.corr_radius
        if half:
            net.fnet.half().to(memory_format=torch.channels_last)
            for m in net.fnet.modules():
                if isinstance(m, nn.InstanceNorm2d):
                    m.forward = _inorm  # ty: ignore[invalid-assignment]  # per-instance override
            net.updateformer.half()
        for m in net.updateformer.modules():
            if isinstance(m, Attention):
                override(m, _sdpa)
        fc1, fc2 = net.corr_mlp.fc1, net.corr_mlp.fc2
        self.k_pad = (-fc1.in_features) % 8 if half else 0  # 2401 -> 2408 (aligned fp16 rows)
        self.c1w = F.pad(fc1.weight.detach(), (0, self.k_pad)).to(self.dt)
        self.c1b, self.c2w, self.c2b = (t.detach().to(self.dt) for t in (fc1.bias, fc2.weight, fc2.bias))
        self.updateformer: Callable[[torch.Tensor], torch.Tensor] = net.updateformer
        self.temb: dict[int, torch.Tensor] = {}

    def mlp(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """The correlation MLP (kernels: replaced per instance, and written into `out`)."""
        del out
        return F.linear(F.gelu(F.linear(x, self.c1w, self.c1b)), self.c2w, self.c2b)

    def time_embed(self, s: int) -> torch.Tensor:
        """Upstream `interpolate_time_embed` for `s` frames, `[s, 1110]` in the compute dtype (cached)."""
        found = self.temb.get(s)
        if found is None:
            te = cast("torch.Tensor", self.net.time_emb).float()
            if te.shape[1] != s:
                te = F.interpolate(te.permute(0, 2, 1), size=s, mode="linear").permute(0, 2, 1)
            found = te[0].to(self.dt)
            if type(found) is torch.Tensor:  # not a traced one (an MLX export's fake tensor)
                self.temb[s] = found
        return found

    def _scaled(self, video: torch.Tensor) -> torch.Tensor:
        """`2 * video - 1`, the feature CNN's input."""
        x = (video * 2 - 1).to(self.dt)
        return x.contiguous(memory_format=torch.channels_last) if self.dt == torch.float16 else x

    def encode(self, video: torch.Tensor) -> list[torch.Tensor]:
        """Feature pyramid of `video` `[t, 3, 384, 512]` in `[0, 1]`: per level `[t, h, w, 128]` (compute dtype)."""
        return self._pyramid(self.net.fnet(self._scaled(video)))

    def _pyramid(self, fm: torch.Tensor) -> list[torch.Tensor]:
        """The normalized features `fm` `[t, 128, h, w]` and their halvings, `[t, h, w, 128]` (compute dtype)."""
        fm = fm / torch.linalg.vector_norm(fm, dim=1, keepdim=True, dtype=torch.float32).clamp_min(1e-6)  # float32
        levels = [fm]
        for _ in range(self.net.corr_levels - 1):
            levels.append(F.avg_pool2d(levels[-1], 2, stride=2))
        return [f.permute(0, 2, 3, 1).to(self.dt).contiguous() for f in levels]

    def _window(self, feat: torch.Tensor, frame: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The `8 x 8` integer window around `c` `[..., 2]` (x, y) at frames `frame` of `feat` `[t, h, w, D]`.

        Returns the window `[..., 8 (x), 8 (y), D]` (border: index clamp) and the fractional offset `[..., 2]`.
        """
        _, h, w, _ = feat.shape
        c0 = c.floor()
        k = torch.arange(-self.r, self.r + 2, device=c.device)
        xs = (c0[..., 0:1].long() + k).clamp_(0, w - 1)
        ys = (c0[..., 1:2].long() + k).clamp_(0, h - 1)
        idx = (frame * (h * w))[..., None, None] + ys[..., None, :] * w + xs[..., :, None]
        return feat.view(-1, feat.shape[-1])[idx], c - c0

    def _lerp(self, g: torch.Tensor, fr: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """Bilinear interpolation of `g` `[..., 8 (x), 8 (y), C]` at offset `fr` `[..., 2]` -> `[..., 7, 7, C]`."""
        n = 2 * self.r + 1
        fr = fr.to(g.dtype)
        gy = torch.lerp(g[..., :, :n, :], g[..., :, 1:, :], fr[..., 1, None, None, None])
        if out is None:
            return torch.lerp(gy[..., :n, :, :], gy[..., 1:, :, :], fr[..., 0, None, None, None])
        return torch.lerp(gy[..., :n, :, :], gy[..., 1:, :, :], fr[..., 0, None, None, None], out=out)

    def support(self, levels: list[torch.Tensor], qf: torch.Tensor, qxy: torch.Tensor) -> list[torch.Tensor]:
        """Per level the queries' 7 x 7 support features `[N, D, 49]` at frames `qf` `[N]`, level-0 points `qxy`."""
        out = []
        for i, f in enumerate(levels):
            g, fr = self._window(f, qf, qxy / 2**i)
            s = self._lerp(g.float(), fr)  # [N, 7 (x), 7 (y), D]
            out.append(s.flatten(1, 2).transpose(1, 2).to(self.dt).contiguous())
        return out

    def _correlation(self, levels: list[torch.Tensor], sup: list[torch.Tensor], cn: torch.Tensor) -> torch.Tensor:
        """Correlation embeddings `[N, S, 4 * 256]` of the track points `cn` `[N, S, 2]` (level 0)."""
        n, s, _ = cn.shape
        rr = (2 * self.r + 1) ** 2
        frame = torch.arange(s, device=cn.device).expand(n, s)
        embs = torch.empty(n, s, len(levels) * self.c2w.shape[0], device=cn.device, dtype=self.dt)
        step = max(1, self.correlation_rows // s)
        for a in range(0, n, step):
            b = min(n, a + step)
            buf = torch.zeros((b - a) * s, rr * rr + self.k_pad, device=cn.device, dtype=self.dt)
            for i, f in enumerate(levels):
                self._correlate(f, frame[a:b], cn[a:b] / 2**i, sup[i][a:b], buf)
                e = self.mlp(buf)
                embs[a:b, :, i * e.shape[-1] : (i + 1) * e.shape[-1]] = e.view(b - a, s, -1)
                del e
        return embs

    def _correlate(
        self, f: torch.Tensor, frame: torch.Tensor, c: torch.Tensor, sup: torch.Tensor, buf: torch.Tensor
    ) -> None:
        """Write the windows' correlations with the support `sup` `[n, D, 49]`, interpolated, into the rows `buf`."""
        (n, s), rr = frame.shape, sup.shape[-1]
        g, fr = self._window(f, frame, c)  # [n, S, 8, 8, D]
        cw = torch.matmul(g.view(n, s * 64, -1), sup).view(n, s, 8, 8, rr)
        self._lerp(cw, fr, out=buf[:, : rr * rr].view(n, s, 7, 7, rr))

    def _time_term(self, s: int, n: int) -> torch.Tensor:  # noqa: ARG002 - the kernels' is per point
        """What `_update` adds for `s` frames of `n` points."""
        return self.time_embed(s)

    def _update(
        self,
        levels: list[torch.Tensor],
        sup: list[torch.Tensor],
        cn: torch.Tensor,
        state: tuple[torch.Tensor, ...],
        temb: torch.Tensor,
    ) -> torch.Tensor:
        """The transformer's update `[N, S, 4]` of the points `cn`; `state`: visibility, confidence, encoded motion."""
        vis, conf, pe = (t.to(self.dt) for t in state)
        x = torch.cat([vis, conf, self._correlation(levels, sup, cn), pe], -1) + temb
        return self.updateformer(x[None])[0]

    def refine(  # noqa: PLR0913 - the window state (levels, support, coords, vis, conf)
        self,
        levels: list[torch.Tensor],
        sup: list[torch.Tensor],
        coords: torch.Tensor,
        vis: torch.Tensor,
        conf: torch.Tensor,
        *,
        iters: int = ITERS,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Upstream's iterations on one window: level-0 `coords` `[S, N, 2]`, logits `vis` / `conf` `[S, N]`."""
        s = coords.shape[0]
        net = self.net
        scale = _pair(net.model_resolution[1], net.model_resolution[0], coords.device) / net.stride
        temb = self._time_term(s, coords.shape[1])
        for _ in range(iters):
            cn = coords.transpose(0, 1)  # [N, S, 2]
            rel_f = F.pad(cn[:, :-1] - cn[:, 1:], (0, 0, 0, 1))
            rel_b = F.pad(cn[:, 1:] - cn[:, :-1], (0, 0, 1, 0))
            pe = posenc(torch.cat([rel_f, rel_b], -1) / scale.repeat(2), min_deg=0, max_deg=10)
            delta = self._update(levels, sup, cn, (vis.T[..., None], conf.T[..., None], pe), temb).float()  # [N, S, 4]
            coords = coords + delta[..., :2].transpose(0, 1)
            vis = vis + delta[..., 2].T
            conf = conf + delta[..., 3].T
        return coords, vis, conf


def _frames(frames: Callable[[int], torch.Tensor], a: int, b: int) -> torch.Tensor:
    """Frames `a..b-1` resized to 384 x 512 as upstream's predictor, `[b - a, 3, 384, 512]` in `[0, 1]`."""
    return read_frames(frames, range(a, b), SIZE, align_corners=True)


def _scale(size: tuple[int, int], device: torch.device) -> torch.Tensor:
    """Input pixels -> network pixels `(x, y)` (upstream: `(interp - 1) / (W - 1)`)."""
    h, w = size
    return _pair((SIZE[1] - 1) / (w - 1), (SIZE[0] - 1) / (h - 1), device)


def _pair(a: float, b: float, device: torch.device) -> torch.Tensor:
    """float32 `[a, b]` filled on `device` (`torch.tensor` uploads from pageable memory, which waits for the device)."""
    t = torch.full((2,), a, dtype=torch.float32, device=device)
    t[1:].fill_(b)  # not t[1] = b: that uploads the scalar
    return t


def track_offline(
    core: Core, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
) -> dict[str, torch.Tensor]:
    """`CoTrackerPredictor._compute_sparse_tracks` with the support grid (module docstring)."""
    sc = _scale(size, queries.device)
    q = torch.cat([queries[:, :1], queries[:, 1:] * sc], 1)
    grid = get_points_on_a_grid(SUPPORT_GRID, SIZE, device=queries.device)[0]
    q = torch.cat([q, torch.cat([grid.new_zeros(len(grid), 1), grid], 1)])
    chunks = [core.encode(_frames(frames, a, min(n, a + FRAME_CHUNK))) for a in range(0, n, FRAME_CHUNK)]
    levels = [torch.cat(c) for c in zip(*chunks, strict=True)]
    del chunks
    qf, qxy = q[:, 0].long(), q[:, 1:] / core.net.stride
    sup = core.support(levels, qf, qxy)
    coords = qxy[None].expand(n, -1, -1).float()
    zeros = coords.new_zeros(n, len(q))
    coords, vis, conf = core.refine(levels, sup, coords, zeros, zeros)
    nq = len(queries)
    tracks = coords[:, :nq] * core.net.stride / sc
    visibility = _calibrate(vis[:, :nq].sigmoid() * conf[:, :nq].sigmoid(), THRESHOLD)
    i = torch.arange(nq, device=queries.device)
    tracks[qf[:nq], i] = queries[:, 1:]
    visibility[qf[:nq], i] = 1.0
    return {"tracks": tracks, "visibility": visibility}


def track_online(
    core: Core, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
) -> dict[str, torch.Tensor]:
    """`CoTrackerOnlinePredictor` over the whole video, steps of `window_len // 2` frames (module docstring)."""
    net = core.net
    win, step = net.window_len, net.window_len // 2
    sc = _scale(size, queries.device)
    qf, qxy = queries[:, 0].long(), queries[:, 1:] * sc / net.stride
    nq = len(queries)
    coords_p = qxy.new_zeros(n, nq, 2)
    vis_p, conf_p = qxy.new_zeros(n, nq), qxy.new_zeros(n, nq)
    sup: list[torch.Tensor] = []  # per level [Q, D, 49]; zero until the query's frame was reached
    cache: list[torch.Tensor] = []  # the previous window's levels (its last `step` frames are reused)
    for ind in range(0, max(n - step, 1), step):
        end = min(n, ind + win)
        start = ind + step if ind else ind  # frames before `start` are in the previous window
        new = core.encode(_frames(frames, start, end))
        levels = [torch.cat([c[step:], f]) if ind else f for c, f in zip(cache or new, new, strict=True)]
        cache = levels
        pad = win - (end - ind)
        if pad:  # upstream repeats the last frame
            levels = [torch.cat([f, f[-1:].expand(pad, *f.shape[1:])]) for f in levels]
        # upstream: a query's support features come from the first window that contains its frame
        enter = (qf >= (ind + step if ind else 0)) & (qf < ind + win)
        # The first window always initializes support. In a graph compute candidates for every
        # window and let the mask select them, so prompt times remain runtime inputs.
        if not sup or torch.compiler.is_compiling() or enter.any():
            new = core.support(levels, (qf - ind).clamp(0, win - 1), qxy)
            old = sup or [torch.zeros_like(s) for s in new]
            sup = [torch.where(enter[:, None, None], s, a) for s, a in zip(new, old, strict=True)]
        coords = qxy[None].expand(win, -1, -1).float()
        vis = coords.new_zeros(win, nq)
        conf = coords.new_zeros(win, nq)
        if ind:  # the previous window's tracks on the shared frames, for queries that started there
            ov = win - step
            prev = coords_p[ind : ind + ov] / net.stride
            copy = (qf < ind + ov)[None]

            def ext(t: torch.Tensor, ov: int = ov) -> torch.Tensor:
                return torch.cat([t, t[-1:].expand(win - ov, *t.shape[1:])])

            coords = torch.where(copy[..., None], ext(prev), coords)
            vis = torch.where(copy, ext(vis_p[ind : ind + ov]), vis)
            conf = torch.where(copy, ext(conf_p[ind : ind + ov]), conf)
        coords, vis, conf = core.refine(levels, sup, coords, vis, conf)
        m = end - ind
        coords_p[ind:end], vis_p[ind:end], conf_p[ind:end] = coords[:m] * net.stride, vis[:m], conf[:m]
    visibility = _calibrate(vis_p.sigmoid() * conf_p.sigmoid(), THRESHOLD)
    return {"tracks": coords_p / sc, "visibility": visibility}


def track(
    core: Core, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
) -> dict[str, torch.Tensor]:
    """`{"tracks": [T, Q, 2], "visibility": [T, Q]}` of frames `frames(t)` `[1, 3, H, W]` in `[0, 1]`."""
    fn = track_online if isinstance(core.net, CoTrackerThreeOnline) else track_offline
    return fn(core, frames, n, size, queries)


class _KernelCore(Core):
    """Gather only source windows and write interpolation results in the consuming layout."""

    correlation_rows = 8192  # bound the gathered windows and correlation MLP buffers on long clips
    transformer: _Transformer

    def _scaled(self, video: torch.Tensor) -> torch.Tensor:
        """`2 * video - 1` in one pass; planar, as the first conv packs an image in one."""
        return torch.add(video.new_full((1, 1, 1, 1), -1.0), video, alpha=2).half()

    def _pyramid(self, fm: torch.Tensor) -> list[torch.Tensor]:
        """`Core._pyramid` in fp16 (float32 norms and means): no float32 maps."""
        levels = [fm / torch.linalg.vector_norm(fm, dim=1, keepdim=True, dtype=torch.float32).clamp_min(1e-6).half()]
        for _ in range(self.net.corr_levels - 1):
            levels.append(F.avg_pool2d(levels[-1], 2, stride=2))
        return [f.permute(0, 2, 3, 1).contiguous() for f in levels]

    def _time_term(self, s: int, n: int) -> torch.Tensor:
        """The time embedding after the transformer's input projection, for every token."""
        return self.transformer.project(self.time_embed(s)).expand(n, -1, -1).contiguous()

    def _update(
        self,
        levels: list[torch.Tensor],
        sup: list[torch.Tensor],
        cn: torch.Tensor,
        state: tuple[torch.Tensor, ...],
        temb: torch.Tensor,
    ) -> torch.Tensor:
        """`Core._update` with every part written where the transformer reads it: `[correlations, state, zeros]`."""
        n, s, _ = cn.shape
        x = torch.empty(n, s, self.transformer.inputs, device=cn.device, dtype=self.dt)
        at = self._correlations_into(x, levels, sup, cn)
        for t in state:
            x[..., at : at + t.shape[-1]] = t
            at += t.shape[-1]
        x[..., at:] = 0
        return self.transformer(x, temb)

    def _correlations_into(
        self, x: torch.Tensor, levels: list[torch.Tensor], sup: list[torch.Tensor], cn: torch.Tensor
    ) -> int:
        """Write the levels' `_correlation` embeddings into the first columns of `x`; their number."""
        n, s, _ = cn.shape
        rr, c = (2 * self.r + 1) ** 4, self.c2w.shape[0]
        frame = torch.arange(s, device=cn.device).expand(n, s)
        step = max(1, self.correlation_rows // s)
        for a in range(0, n, step):
            b = min(n, a + step)
            buf = torch.empty((b - a) * s, rr + self.k_pad, device=cn.device, dtype=self.dt)
            buf[:, rr:] = 0
            for i, f in enumerate(levels):
                self._correlate(f, frame[a:b], cn[a:b] / 2**i, sup[i][a:b], buf)
                self.mlp(buf, x[a:b, :, i * c : (i + 1) * c].view(len(buf), c))
        return len(levels) * c

    def _window(self, feat: torch.Tensor, frame: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fast = cotracker_window.window(feat, frame, c) if FAST_WINDOW else None
        return cotracker_corr.window(feat, frame, c) if fast is None else fast

    def _lerp(self, g: torch.Tensor, fr: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        return cotracker_corr.interpolate(g, fr, out)

    def _correlate(
        self, f: torch.Tensor, frame: torch.Tensor, c: torch.Tensor, sup: torch.Tensor, buf: torch.Tensor
    ) -> None:
        if not (FUSED_CORRELATION and cotracker_window.correlate(f, frame, c, sup, buf)):
            super()._correlate(f, frame, c, sup, buf)

    def support(self, levels: list[torch.Tensor], qf: torch.Tensor, qxy: torch.Tensor) -> list[torch.Tensor]:
        return [cotracker_corr.support(f, qf, qxy / 2**i) for i, f in enumerate(levels)]


class Portable(Runner):
    """Plain PyTorch."""

    dtypes = ("float32", "float16")
    Params = Params

    core_type = Core

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        net = build(ctx).eval().requires_grad_(requires_grad=False).to(ctx.device)
        self.core = self.core_type(net, half=ctx.dtype == "float16")
        if torch.device(ctx.device).type == "mps":  # the same time, half the memory (`_chunk_encode`)
            _chunk_encode(self.core)

    def __call__(
        self, frames: Callable[[int], torch.Tensor], n: int, size: tuple[int, int], queries: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Tracks and visibility of the queries."""
        return track(self.core, frames, n, size, queries)

    def module(self) -> torch.nn.Module:
        """The network with the resizing; `forward(video [T, 3, H, W], queries [Q, 3])`."""
        core = self.core

        def fn(_: nn.Module, video: torch.Tensor, queries: torch.Tensor) -> dict[str, torch.Tensor]:
            size = (video.shape[-2], video.shape[-1])
            return track(core, lambda t: video[t : t + 1], video.shape[0], size, queries)

        return Forward(core.net, fn)


def _w4(w: torch.Tensor, pad: int = 0) -> torch.Tensor:
    """A Linear weight `[out, in]` (K zero-padded by `pad`) as the fused GEMM's fp16 `[out, in, 1, 1]` filter."""
    w = F.pad(w.detach(), (0, pad)).half()
    return w.reshape(*w.shape, 1, 1).contiguous(memory_format=torch.channels_last)


def _b(*layers: nn.Linear) -> torch.Tensor:
    """The layers' biases, concatenated, in fp16."""
    return torch.cat([cast("torch.Tensor", m.bias).detach() for m in layers]).half()


class _Transformer:
    """`EfficientUpdateFormer.forward` (inference: space attention on, no mask) on fused GEMMs in fp16.

    One q/k/v GEMM per self-attention block, the residual adds and the GELU (tanh) in the GEMM epilogues. The tokens
    stay `[N, T, C]`, point tracks before virtual ones: the attentions over the frames and over the tracks read and
    write them through views (`flash_hacc.attention_into`), and each branch ends in its part of the tokens.
    """

    def __init__(self, uf: EfficientUpdateFormer, correlations: int) -> None:
        """Repacked weights of `uf`, whose input has `correlations` columns after the visibility and confidence."""
        from fastforks._optimize.conv_ops import GELU_TANH, lin  # noqa: PLC0415 - loads the fvm_conv kernels (kernels mode only)

        self.lin, self.gelu = lin, GELU_TANH
        w, at = uf.input_transform.weight.detach(), 2 + correlations
        w = torch.cat([w[:, 2:at], w[:, :2], w[:, at:]], 1)  # as `_KernelCore._update` writes them
        self.order = correlations
        self.wi, self.bi = _w4(w, -w.shape[1] % 8), _b(uf.input_transform)
        self.inputs = self.wi.shape[1]
        self.time = [self._block(cast("AttnBlock", b)) for b in uf.time_blocks]
        self.v2p = [self._block(cast("CrossAttnBlock", b)) for b in uf.space_virtual2point_blocks]
        self.virt = [self._block(cast("AttnBlock", b)) for b in uf.space_virtual_blocks]
        self.p2v = [self._block(cast("CrossAttnBlock", b)) for b in uf.space_point2virtual_blocks]
        self.virtual = uf.virual_tracks.detach().half()[0]  # [64, 1, C]
        self.wh = torch.cat([uf.flow_head.weight, uf.vis_conf_head.weight]).detach().half()
        self.bh = _b(uf.flow_head, uf.vis_conf_head)

    def _block(self, blk: AttnBlock | CrossAttnBlock) -> Callable[..., torch.Tensor]:
        """`fwd(x, ctx, out, space=)`: the block on tokens `x` `[N, T, C]`, over the tracks if `space`, else the frames.

        `ctx`: the tokens a cross-attention reads; `out`: where the result goes.
        """
        from fastforks.kernels.flash_hacc import attention_into  # noqa: PLC0415 - kernels mode only
        from fastforks.kernels.torch_ln import norm_rows  # noqa: PLC0415 - kernels mode only

        lin, gelu, cross = self.lin, self.gelu, hasattr(blk, "cross_attn")
        a = cast("Attention", blk.cross_attn if cross else blk.attn)
        if cross:
            qkv = [(_w4(a.to_q.weight), _b(a.to_q)), (_w4(a.to_kv.weight), _b(a.to_kv))]
        else:
            qkv = [(_w4(torch.cat([a.to_q.weight, a.to_kv.weight])), _b(a.to_q, a.to_kv))]
        wo, bo = _w4(a.to_out.weight), _b(a.to_out)
        fc1, fc2 = cast("nn.Linear", blk.mlp.fc1), cast("nn.Linear", blk.mlp.fc2)
        w1, b1, w2, b2 = _w4(fc1.weight), _b(fc1), _w4(fc2.weight), _b(fc2)
        heads, scale = int(a.heads), float(a.scale)
        norms = [(m.weight, m.bias, m.eps) for m in (blk.norm1, getattr(blk, "norm_context", None)) if m is not None]
        eps = blk.norm2.eps

        def fwd(
            x: torch.Tensor, ctx: torch.Tensor | None = None, out: torch.Tensor | None = None, *, space: bool = False
        ) -> torch.Tensor:
            order = (1, 2, 0, 3) if space else (0, 2, 1, 3)
            views = []
            for t, norm, (w, b) in zip((x,) if ctx is None else (x, ctx), norms, qkv, strict=True):
                y = lin(norm_rows(t, *norm), w, b)
                views += [v.permute(order) for v in y.view(*t.shape[:2], -1, heads, a_dim).unbind(2)]
            y = torch.empty_like(x)
            attention_into(y.view(*x.shape[:2], heads, a_dim).permute(order), *views, scale)
            del views
            x = lin(y, wo, bo, res=x)
            y = lin(norm_rows(x, None, None, eps), w1, b1, act=gelu)
            return lin(y, w2, b2, res=x, out=None if out is None else out.flatten(0, 1)).view(x.shape)

        a_dim = a.to_q.out_features // heads
        return fwd

    def project(self, temb: torch.Tensor) -> torch.Tensor:
        """The input projection (no bias) of time embeddings `[T, C]` in upstream's column order."""
        at = 2 + self.order
        x = torch.cat([temb[:, 2:at], temb[:, :2], temb[:, at:]], 1).float()
        return (x @ self.wi.view(self.wi.shape[:2])[:, : x.shape[1]].float().T).half()

    def __call__(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        """The update `[N, T, 4]` of the points with input `x` `[N, T, inputs]`; `temb`: their projected time terms."""
        n, t, _ = x.shape
        tokens = torch.empty(n + len(self.virtual), t, self.wi.shape[0], device=x.device, dtype=x.dtype)
        self.lin(x, self.wi, self.bi, res=temb, out=tokens[:n].flatten(0, 1))
        tokens[n:] = self.virtual
        every = len(self.time) // len(self.virt)
        for i, blk in enumerate(self.time):
            tokens = blk(tokens)
            if i % every == 0:
                pt, vt, j = tokens[:n], tokens[n:], i // every
                self.virt[j](self.v2p[j](vt, pt, space=True), out=vt, space=True)
                self.p2v[j](pt, vt, pt, space=True)
        return F.linear(tokens[:n], self.wh, self.bh)


class Kernels(Portable):
    """The fp16 portable pass with the correlation MLP and the update transformer on fused-GEMM kernels."""

    replays = False  # no CUDA graphs
    core_type = _KernelCore

    def __init__(self, ctx: Context) -> None:
        """The portable network with kernel forwards (fp16 weights captured in closures)."""
        super().__init__(ctx)
        from fastforks._optimize.conv_ops import GELU, lin  # noqa: PLC0415 - loads the fvm_conv kernels

        core = self.core
        route_convs(core.net.fnet.modules(), exact=True)  # the features are matched
        core.net.fnet.forward = _resnet.stages(core.net.fnet, core.net.fnet.stride)  # ty: ignore[invalid-assignment]  # per-instance override
        core = cast("_KernelCore", core)
        core.transformer = _Transformer(core.net.updateformer, core.net.corr_levels * core.c2w.shape[0])
        for p in core.net.updateformer.parameters():  # the closures hold the fp16 filters: no 2nd copy
            if p.ndim > 1:  # the LayerNorms (1-D) are still read from the module at call time
                p.data = p.data.new_empty(0)
        w1, w2, b1, b2 = _w4(core.c1w), _w4(core.c2w), core.c1b, core.c2b

        def mlp(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
            return lin(lin(x, w1, b1, act=GELU), w2, b2, out=out)

        core.mlp = mlp  # ty: ignore[invalid-assignment]  # per-instance override

    def module(self) -> torch.nn.Module:
        """No exportable module: the transformer runs kernel launches."""
        return Runner.module(self)


FNET_FRAMES = 2  # fixed: memory chunking of the feature CNN on MLX and MPS (see `_chunk_encode`)


def _chunk_encode(core: Core) -> None:
    """Make `core.encode` run the feature CNN `FNET_FRAMES` frames at a time (one CNN graph to export online).

    MLX: see `_OnlineSteps`. MPS, 24 frames at 480 x 854, float32: online 1693 ms / 4762 MB -> 1698 / 2770, offline
    1414 / 5811 -> 1429 / 2758 (the 8- and 16-frame CNN activations are the peak).
    """
    encode = weak_method(core.encode)

    def chunked(video: torch.Tensor) -> list[torch.Tensor]:
        parts = [encode(video[a : a + FNET_FRAMES]) for a in range(0, len(video), FNET_FRAMES)]
        return [torch.cat(level) for level in zip(*parts, strict=True)]

    core.encode = chunked  # ty: ignore[invalid-assignment]  # per-instance override


class _OnlineSteps(Portable):
    """The online loop is data-dependent (`torch.export` guards on it): it stays eager, its steps run on MLX.

    The feature CNN is one graph of `FNET_FRAMES` frames, run over each window's new frames. One refinement
    iteration (correlation, its MLP and the update transformer) is a step graph, exported once and run `ITERS` times
    per window: every window has the same shapes (levels padded to `window_len`). The window's levels and support
    features go to MLX once per window and the track state stays on MLX between iterations (`MlxModule.raw`). Before,
    only the CNN and the update transformer ran on MLX and the correlation ran in PyTorch on the CPU (cotracker3-online
    24 frames: 3150 -> 2460 ms at the same cache; the whole window as one graph was as fast, but 3.7 s more first call).

    Two frames per CNN call instead of eight keep its transients (`[8, 64, 192, 256]` float32: 100 MB each) small enough
    for the buffer cache to recycle; with the 1 GB cache the iterations reuse theirs too (24 frames: 1926 ms / 2538 MB
    at 8 frames and 256 MB, 1588 ms / 2649 MB now; 8 frames at 1 GB: 1720 ms / 3307 MB).
    """

    def __init__(self, ctx: Context) -> None:
        """The portable runner; `net` names the network the step graph computes with."""
        super().__init__(ctx)
        self.net = self.core.net
        self.core.refine = weak_method(self._steps)  # ty: ignore[invalid-assignment]  # per-instance override
        _chunk_encode(self.core)

    def _iteration(
        self,
        levels: list[torch.Tensor],
        sup: list[torch.Tensor],
        coords: torch.Tensor,
        vis: torch.Tensor,
        conf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return Core.refine(self.core, levels, sup, coords, vis, conf, iters=1)

    def _steps(
        self,
        levels: list[torch.Tensor],
        sup: list[torch.Tensor],
        coords: torch.Tensor,
        vis: torch.Tensor,
        conf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from fastforks._core.mlx import to_mx, to_torch  # noqa: PLC0415 - MLX only

        step = cast("Any", self._iteration).raw  # the `MlxModule` of `mlx_wrap.port(methods=("_iteration",))`
        lv, sp = [to_mx(f) for f in levels], [to_mx(s) for s in sup]
        state: tuple[Any, ...] = (coords, vis, conf)
        for _ in range(ITERS):
            state = step(lv, sp, *state)
        c, v, f = (to_torch(s) for s in state)
        return c, v, f


class _OfflineChunks(Portable):
    """The offline pass as one graph, its feature CNN `FNET_FRAMES` frames at a time (`_OnlineSteps`).

    cotracker3-offline 24 frames: 2417 ms / 3355 MB at 16-frame chunks and the default cache, 1455 ms / 3201 MB now
    (2-frame chunks at the default cache: 2411 ms / 1763 MB; at 1 GB: 1541 ms / 2709 MB).
    """

    def __init__(self, ctx: Context) -> None:
        """The portable runner with the chunked feature CNN."""
        super().__init__(ctx)
        _chunk_encode(self.core)


_MlxOnline = mlx_wrap.port(
    _OnlineSteps,
    attrs=("core.net.fnet",),
    methods=("_iteration",),
    prune=True,
    cache_mb=1024,
    fp32_inputs=("coords", "vis", "conf"),  # the track state stays float32 in a float16 replay
)
_MlxOffline = mlx_port(_OfflineChunks, cache_mb=1536)


class _MlxGraph(Portable):
    """The graph port: cotracker3-offline as one graph; cotracker3-online with its window loop eager."""

    def __new__(cls, ctx: Context) -> Runner:
        return cast("Runner", (_MlxOnline if cast("Params", ctx.params).online else _MlxOffline)(ctx))


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced.
GRAPH_RUNNERS = {"portable_mlx": _MlxGraph}
