"""Cellpose-SAM runner: upstream `CellposeModel.eval` for one 2D image, default settings, post-processing in torch.

Pre-processing as `transforms.normalize_img`: each channel to its 1st / 99th percentile (`normalize99`; on a channel
subsampled to ~224 x 224 steps when it has more than 224^3 pixels), constant channels to 0. An image whose three
channels are equal (a gray image given as RGB) keeps only the first, as upstream's single-channel input. Padding
(`get_pad_yx`: 8 px + to a multiple of 16, at least 256) and 256 x 256 tiles with 10 % overlap (`make_tiles`), 8
tiles per network call, blended with the sigmoid taper (`average_tiles`), as `core.run_net`.

Masks as `dynamics.compute_masks` + `utils.fill_holes_and_remove_small_masks`: 200 Euler steps of the foreground
pixels (cell-probability logit > `cellprob_threshold`) along the flows (bilinear `grid_sample`), a histogram of the end
points, seeds at its 5 x 5 maxima with more than 10 points, each grown 5 times in an 11 x 11 window over bins with
more than 2 points; masks larger than 40 % of the image are dropped. Flow QC (`remove_bad_flow_masks`): the flows of
each mask from the heat diffusion of `masks_to_flows_gpu` (centre: the mask pixel nearest its mean) against the
network's; masks with a mean squared error above `flow_threshold` are dropped. Then masks smaller than `min_size`
pixels are dropped, holes filled (`fill_voids`: background not 4-connected to the box border), small masks dropped
again. Labels are numbered in raster order of first appearance (`fastremap.renumber`), so the order-dependent
hole filling of nested masks and the stable seed order match upstream.

Each mask is one instance: `scores` the mean cell probability over the mask, `labels` 0 (`cell`), `boxes` its pixel
extent. Not ported: the diameter rescale, test-time augmentation, 3D and stitching.

`portable`: plain PyTorch (the shared SAM attention), float32, float16 or bfloat16 network; flows float32.
`kernels` (CUDA, float16): the same blocks with the relative-position attention operands built by `cellpose_ops`
(head dim 128, cuDNN attention without a dense bias mask) and the projection / MLP GEMMs with fused GELU and residual
epilogues (`dpt_fused`); post-processing as `portable`, its two long loops in kernels, bit for bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from fastforks._core.checkpoint import load_strict
from fastforks._core.patch import weak_method
from fastforks.detection._runner import Forward, Runner
from fastforks.kernels import cellpose_ops
from fastforks.kernels.dpt_fused import DptFused
from fastforks.shared import sam_attention
from fastforks.shared.percentile import percentiles

from .net import CellposeSAM
from .params import (
    BATCH,
    FILL_CHUNK,
    GROW_MIN,
    HEADS,
    MAX_SIZE_FRACTION,
    NITER,
    QC_FLOAT64_MAX,
    SEED_MIN,
    TILE,
    Params,
    pads,
    starts,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks._core.kernels import CubinModule
    from fastforks.detection._runner import Context


def normalize(image: torch.Tensor) -> torch.Tensor:
    """`[3, H, W]` in `[0, 1]` -> each channel to its 1st / 99th percentile (upstream `normalize_img`), float32."""
    x = image.float()
    gray = (x[0] == x[1]).all() & (x[0] == x[2]).all()  # gray: upstream's 1-channel input (a tensor: no graph break)
    x = torch.where(gray, torch.cat([x[:1], torch.zeros_like(x[1:])]), x)
    h, w = x.shape[-2:]
    s = x[:, :: max(1, h // 224), :: max(1, w // 224)] if h * w > 224**3 else x
    q = torch.tensor([0.01, 0.99], device=x.device)
    lo, hi = torch.stack([percentiles(c.flatten(), q) for c in s]).T[..., None, None]
    return torch.where(hi - lo > 1e-3 / 255, (x - lo) / (hi - lo), 0.0)  # upstream: > 1e-3 in 0..255 units


def taper(device: torch.device) -> torch.Tensor:
    """Upstream `_taper_mask(256, 256)`: `[256, 256]` float32."""
    xm = (torch.arange(TILE, dtype=torch.float64) - (TILE - 1) / 2).abs()
    m = 1 / (1 + torch.exp((xm - (TILE / 2 - 20)) / 7.5))
    return (m[:, None] * m[None]).float().to(device)


def renumber(m: torch.Tensor) -> torch.Tensor:
    """Labels `1 .. K` for the nonzero labels of `m` in raster order of first appearance (`fastremap.renumber`)."""
    n = m.numel()
    first = _extent(m.view(-1), torch.arange(n, device=m.device), int(m.max()), "amin")
    first[0] = -1  # background stays 0
    return first.argsort().argsort()[m]


def drop(m: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
    """`m` without the labels where `bad` `[K + 1]` is true, renumbered."""
    bad[0] = False
    return renumber(torch.where(bad[m], 0, m))


def follow(v: torch.Tensor, yx: torch.Tensor, ops: CubinModule | None = None) -> torch.Tensor:
    """Upstream `steps_interp`: `v` `[2, H, W]` (`dy, dx` / 5, masked), start pixels `yx` `[N, 2]` -> ends `[2, N]`.

    `ops`: `kernels.cellpose_ops`, for its loop.
    """
    h, w = v.shape[-2:]
    im = torch.stack([v[1] * (2.0 / (w - 1)), v[0] * (2.0 / (h - 1))])[None]
    pt = torch.stack([yx[:, 1].float() / (w - 1), yx[:, 0].float() / (h - 1)], -1)[None, None] * 2 - 1
    if ops is not None:
        cellpose_ops.follow(ops, im[0], pt[0, 0], NITER)
    for _ in range(NITER if ops is None else 0):
        pt = (pt + F.grid_sample(im, pt, align_corners=False).permute(0, 2, 3, 1)).clamp_(-1, 1)
    pt = (pt[0, 0] + 1) * 0.5
    return torch.stack([pt[:, 1] * (h - 1), pt[:, 0] * (w - 1)]).int()


def cluster(end: torch.Tensor, yx: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Upstream `get_masks_torch`: end points `[2, N]` of the pixels `yx` -> label map `[H, W]` int64."""
    h, w = shape
    r = 20  # fixed: upstream rpad
    big_h, big_w = h + 2 * r, w + 2 * r
    py = (end[0].long() + r).clamp(0, h + r - 1)
    px = (end[1].long() + r).clamp(0, w + r - 1)
    flat = py * big_w + px
    hist = torch.bincount(flat, minlength=big_h * big_w).view(big_h, big_w)
    hf = hist.to(torch.float32 if flat.numel() < 1 << 24 else torch.float64)
    seeds = ((hf == F.max_pool2d(hf[None], 5, 1, 2)[0]) & (hist > SEED_MIN)).nonzero()
    m = torch.zeros(h * w, dtype=torch.long, device=end.device)
    if seeds.shape[0] == 0:
        return m.view(h, w)
    seeds = seeds[hist[seeds[:, 0], seeds[:, 1]].argsort(stable=True)]
    off = torch.arange(-5, 6, device=end.device)
    win = (seeds[:, 0, None, None] + off[:, None]) * big_w + seeds[:, 1, None, None] + off
    grow = hist.view(-1)[win] > GROW_MIN
    sm = torch.zeros(grow.shape, device=end.device)
    sm[:, 5, 5] = 1
    for _ in range(5):
        sm = F.max_pool2d(sm[:, None], 3, 1, 1)[:, 0] * grow
    i, iy, ix = sm.nonzero().unbind(1)
    pos = (seeds[i, 0] + iy - 5) * big_w + seeds[i, 1] + ix - 5
    lut = torch.zeros(big_h * big_w, dtype=torch.long, device=end.device)
    lut.scatter_reduce_(0, pos, i + 1, "amax", include_self=False)
    m[yx[:, 0] * w + yx[:, 1]] = lut[flat]
    m = m.view(h, w)
    counts = torch.bincount(m.view(-1))
    return drop(m, counts > h * w * MAX_SIZE_FRACTION)


def _extent(lab: torch.Tensor, v: torch.Tensor, k: int, reduce: str) -> torch.Tensor:
    init = torch.iinfo(torch.long).max if reduce == "amin" else -1
    return torch.full((k + 1,), init, dtype=torch.long, device=v.device).scatter_reduce_(0, lab, v, reduce)


def flow_qc(m: torch.Tensor, dp: torch.Tensor, threshold: float, ops: CubinModule | None = None) -> torch.Tensor:
    """Upstream `remove_bad_flow_masks`: drop the masks of `m` (labels `1 .. K`) whose flows disagree with `dp`.

    `ops`: `kernels.cellpose_ops`, for its diffusion.
    """
    w = m.shape[1]
    k = int(m.max())
    mp = F.pad(m, (1, 1, 1, 1))
    wp = w + 2
    y, x = mp.nonzero().unbind(1)
    lab = mp[y, x]
    centre = y * wp + x
    oy = torch.tensor([0, -1, 1, 0, 0, -1, -1, 1, 1], device=m.device)
    ox = torch.tensor([0, 0, 0, -1, 1, -1, 1, -1, 1], device=m.device)
    nb = (y + oy[:, None]) * wp + x + ox[:, None]  # [9, P]
    same = mp.view(-1)[nb] == lab
    y0, x0 = _extent(lab, y, k, "amin"), _extent(lab, x, k, "amin")
    y1, x1 = _extent(lab, y, k, "amax"), _extent(lab, x, k, "amax")
    cnt = torch.bincount(lab, minlength=k + 1).clamp_(min=1)
    ly, lx = y - y0[lab], x - x0[lab]
    my = torch.round(torch.zeros(k + 1, device=m.device, dtype=torch.long).index_add_(0, lab, ly).double() / cnt)
    mx = torch.round(torch.zeros(k + 1, device=m.device, dtype=torch.long).index_add_(0, lab, lx).double() / cnt)
    d = (ly - my.long()[lab]) ** 2 + (lx - mx.long()[lab]) ** 2  # the mean pixel, else the first nearest one
    meds = _extent(lab, d * mp.numel() + centre, k, "amin")[1:] % mp.numel()
    niter = 2 * int(((y1 - y0 + 1) + (x1 - x0 + 1) + 2)[1:].max())
    dtype = torch.float32 if mp.numel() > QC_FLOAT64_MAX else torch.float64
    t = torch.zeros(mp.numel(), dtype=dtype, device=m.device)
    if ops is not None:
        near = torch.zeros(len(centre), dtype=torch.int32, device=m.device)
        for i in range(8):
            near |= same[i + 1].int() << i
        near |= (centre == meds[lab - 1]).int() << 8
        t = cellpose_ops.diffuse(ops, centre, near, t, wp, niter)
    else:
        wn = same.to(dtype)
        for _ in range(niter):
            t[meds] += 1
            t[centre] = (t[nb] * wn).sum(0) / 9
    g = t[nb[1:5]] * same[1:5]  # a touching cell counts as background (upstream v4.3)
    mu = torch.stack([g[1] - g[0], g[3] - g[2]]).double()
    mu = mu / (1e-60 + mu.pow(2).sum(0).sqrt())
    err = (mu - (dp[:, y - 1, x - 1] / 5.0).double()).pow(2).sum(0)
    merr = torch.zeros(k + 1, dtype=torch.float64, device=m.device).index_add_(0, lab, err) / cnt
    return drop(m, merr > threshold)


def _small(m: torch.Tensor, min_size: int) -> torch.Tensor:
    return drop(m, torch.bincount(m.view(-1)) < min_size)


def _last(x: torch.Tensor, dim: int) -> torch.Tensor:
    """For each entry of the bool `x` the place (1, 2, ...) of the last true one up to it along `dim`, else 0."""
    place = torch.arange(1, x.shape[dim] + 1, dtype=torch.int16, device=x.device)
    return torch.cummax(x * (place if dim == x.ndim - 1 else place[:, None]), dim).values


def _holes(
    mp: torch.Tensor, labels: torch.Tensor, top: torch.Tensor, left: torch.Tensor, size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Holes of `labels` in crops of `mp` at `top`, `left` of `size` (each its box + 1 px): label, row, column each."""
    rows = top[:, None] + torch.arange(size[0], device=mp.device)
    cols = left[:, None] + torch.arange(size[1], device=mp.device)
    free = mp[rows[:, :, None], cols[:, None, :]] != labels[:, None, None]
    reach = torch.zeros_like(free)
    reach[:, [0, -1]] = True
    reach[:, :, [0, -1]] = True
    n = -1
    # 4-connected flood fill of the non-mask pixels from the crop border: whole runs of a row, then of a column, at a
    # time. A pixel is reached if the last (first) reached pixel of its line is after (before) the last (first) wall.
    walls = [_last(~free, d) for d in (2, 1)], [_last(~free.flip(d), d) for d in (2, 1)]
    while (now := int(reach.sum())) != n:
        n = now
        for d, ahead, back in zip((2, 1), *walls, strict=True):
            reach = (_last(reach, d) > ahead) | (_last(reach.flip(d), d) > back).flip(d)
    del walls
    b, iy, ix = (free & ~reach).nonzero().unbind(1)
    return labels[b], rows[b, iy], cols[b, ix]


def fill_holes(m: torch.Tensor) -> torch.Tensor:
    """Upstream's `fill_voids.fill` pass over the masks of `m` (labels `1 .. K`), in label order.

    The non-mask pixels of each mask's box that are not 4-connected to the box border become that mask; a later
    mask overwrites an earlier one.
    """
    h, w = m.shape
    k = int(m.max())
    y, x = m.nonzero().unbind(1)
    lab = m[y, x]
    top, left = _extent(lab, y, k, "amin")[1:], _extent(lab, x, k, "amin")[1:]
    bh = _extent(lab, y, k, "amax")[1:] - top + 3  # the box + 1 px on each side
    bw = _extent(lab, x, k, "amax")[1:] - left + 3
    pad = int(torch.maximum(bh, bw).max())
    mp = F.pad(m, (pad, pad, pad, pad))
    top, left = top - 1 + pad, left - 1 + pad
    area = bh * bw
    order = area.argsort().tolist()
    sizes = area.tolist()
    parts = []
    i = 0
    while i < k:  # chunks of similar boxes, each at most FILL_CHUNK crop pixels
        j = i + max(1, FILL_CHUNK // sizes[order[i]])
        c = torch.tensor(order[i:j], device=m.device)
        hc, wc = int(bh[c].max()), int(bw[c].max())
        if len(c) * hc * wc > FILL_CHUNK and len(c) > 1:  # later boxes are larger: fewer per chunk
            j = i + max(1, FILL_CHUNK // (hc * wc))
            c = c[: j - i]
            hc, wc = int(bh[c].max()), int(bw[c].max())
        parts.append(_holes(mp, c + 1, top[c], left[c], (hc, wc)))
        i = j
    hl, hy, hx = (torch.cat(t) for t in zip(*parts, strict=True))
    flat = (hy - pad) * w + hx - pad
    owner = m.view(-1)[flat]
    hit = owner > hl  # a hole holds pixels of a later mask: that mask's own fill sees the overwritten map
    first = int(owner[hit].min()) if bool(hit.any()) else k + 1
    keep = hl < first  # the holes until then are disjoint or nested: the later mask wins
    win = torch.full((h * w,), 0, dtype=torch.long, device=m.device)
    win.scatter_reduce_(0, flat[keep], hl[keep], "amax")
    out = torch.where(win.view(h, w) > 0, win.view(h, w), m)
    if first <= k:  # rare (nested masks): the remaining masks one by one, as upstream
        mp = F.pad(out, (pad, pad, pad, pad))
        for i in range(first, k + 1):
            _, ry, rx = _holes(
                mp,
                torch.tensor([i], device=m.device),
                top[i - 1 : i],
                left[i - 1 : i],
                (int(bh[i - 1]), int(bw[i - 1])),
            )
            mp[ry, rx] = i
        out = mp[pad : pad + h, pad : pad + w]
    return out


def masks(flows: torch.Tensor, p: Params, ops: CubinModule | None = None) -> torch.Tensor:
    """Label map `[H, W]` int64 (`1 .. K`) of the flows `[3, H, W]` (`dy, dx`, cell-probability logit).

    `ops`: `kernels.cellpose_ops` for the steps along the flows and the flow check, else torch.
    Apple MPS follows the flows and then labels on the CPU (the M1's GPU has no 64-bit atomics): the map is there.
    """
    dp, prob = flows[:2], flows[2]
    sel = prob > p.cellprob_threshold
    yx = sel.nonzero()
    if yx.shape[0] == 0:
        return torch.zeros(sel.shape, dtype=torch.long, device=sel.device)
    end = follow(dp * sel / 5.0, yx, ops)
    if end.device.type == "mps":
        end, yx, dp = end.cpu(), yx.cpu(), dp.cpu()
    m = cluster(end, yx, sel.shape)  # ty: ignore[invalid-argument-type]
    if p.flow_threshold > 0 and int(m.max()) > 0:
        m = flow_qc(m, dp, p.flow_threshold, ops)
    if p.min_size > 0:
        m = _small(m, p.min_size)
    if int(m.max()) > 0:
        m = fill_holes(m)
    if p.min_size > 0:
        m = _small(m, p.min_size)
    return m


def instances(m: torch.Tensor, prob: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
    """The masks of the label map `m` as instances, best mean cell probability first; `label_map` in that order."""
    k = int(m.max())
    dev = m.device
    if k == 0:
        return {
            "boxes": torch.zeros(0, 4, device=dev),
            "scores": torch.zeros(0, device=dev),
            "labels": torch.zeros(0, dtype=torch.long, device=dev),
            "label_map": m.int(),
        }
    y, x = m.nonzero().unbind(1)
    lab = m[y, x]
    cnt = torch.bincount(lab, minlength=k + 1)[1:]
    # per-label sums in a fixed order (sort + float64 cumsum): `index_add_` adds with atomics in a varying order
    srt = lab.argsort(stable=True)
    csum = torch.sigmoid(prob[y, x])[srt].double().cumsum(0)
    ends = (cnt.cumsum(0) - 1).clamp(min=0)
    part = (csum[ends] - torch.cat([csum.new_zeros(1), csum[ends[:-1]]])).where(cnt > 0, float("nan"))
    score = (part / cnt).float()
    boxes = torch.stack(
        [
            _extent(lab, x, k, "amin")[1:],
            _extent(lab, y, k, "amin")[1:],
            _extent(lab, x, k, "amax")[1:] + 1,
            _extent(lab, y, k, "amax")[1:] + 1,
        ],
        1,
    ).float()
    order = score.argsort(descending=True, stable=True)
    order = order[score[order] >= score_threshold]
    rank = torch.zeros(k + 1, dtype=torch.int32, device=dev)
    rank[order + 1] = torch.arange(1, len(order) + 1, dtype=torch.int32, device=dev)
    return {
        "boxes": boxes[order],
        "scores": score[order],
        "labels": torch.zeros(order.shape[0], dtype=torch.long, device=dev),
        "label_map": rank[m],
    }


class _Tiled(Runner):
    """Tiling, flows and instances around a tile network `self.net` (`[B, 3, 256, 256]` -> `[B, 3, 256, 256]`)."""

    Params = Params
    net: Callable[[torch.Tensor], torch.Tensor]
    taper: torch.Tensor
    qc_ops: CubinModule | None = None

    def flows(self, image: torch.Tensor, *, normalized: bool = False) -> torch.Tensor:
        """`[1, 3, H, W]` in `[0, 1]` -> flows `[3, H, W]` float32 (`dy, dx`, cell-probability logit): `run_net`.

        `normalized`: the image is already percentile-normalised (`normalize`).
        """
        x = image[0].float() if normalized else normalize(image[0])
        h, w = x.shape[-2:]
        (t, b), (left, right) = pads(h), pads(w)
        x = F.pad(x, (left, right, t, b))
        hp, wp = x.shape[-2:]
        tiles = [(a, c) for a in starts(hp) for c in starts(wp)]
        out = x.new_zeros(3, hp, wp)
        norm = x.new_zeros(hp, wp)
        for i in range(0, len(tiles), BATCH):
            chunk = tiles[i : i + BATCH]
            y = self.net(torch.stack([x[:, a : a + TILE, c : c + TILE] for a, c in chunk]))
            for (a, c), yi in zip(chunk, y, strict=True):
                out[:, a : a + TILE, c : c + TILE] += yi * self.taper
                norm[a : a + TILE, c : c + TILE] += self.taper
        return (out / norm)[:, t : hp - b, left : wp - right]

    def __call__(self, image: torch.Tensor, score_threshold: float) -> dict[str, torch.Tensor]:
        """Cell instances of `[1, 3, H, W]` RGB in `[0, 1]`."""
        f = self.flows(image)
        m = masks(f, self.ctx.params, self.qc_ops)
        out = instances(m, f[2].to(m.device), score_threshold)
        return {k: v.to(f.device) for k, v in out.items()}


class Portable(_Tiled):
    """Plain PyTorch network (float32, float16 or bfloat16); tiling and mask post-processing in float32 / int64."""

    dtypes = ("float32", "float16", "bfloat16")

    def __init__(self, ctx: Context) -> None:
        """Build the network on the meta device and assign the checkpoint strictly."""
        super().__init__(ctx)
        dtype = getattr(torch, ctx.dtype)
        with torch.device("meta"):
            net = CellposeSAM()
        state = dict(ctx.state_dict())
        state["encoder.pos_embed"] = state["encoder.pos_embed"].contiguous()  # a strided slice of SAM's 64 x 64
        what = f"{ctx.variant.ref} checkpoint"
        load_strict(net, state, what, unused=("W2", "diam_labels", "diam_mean"), assign=True, dtype=torch.float32)
        self.net = net.eval().to(ctx.device, dtype)
        self.net.prepare()
        self.taper = taper(ctx.device)

    def module(self) -> torch.nn.Module:
        """Tiling and the network: percentile-normalised `[1, 3, H, W]` (`normalize`) -> flows `[1, 3, H, W]`.

        The normalisation (a sort of the image) is not part of the module: it does not export to TensorRT (TopK).
        """
        return Forward(self.net, lambda _net, image: self.flows(image, normalized=True)[None], output_names=("flows",))


class Kernels(Portable):
    """fp16 network: the relative-position attention without a dense bias mask, fused GEMM epilogues.

    Each block's global attention runs on `shared.sam_attention.attend_rp` (`flash_hacc.attention_rp`: the
    decomposed bias added inside the flash kernel, fp32 scores; 16 tiles 256.5 -> 220.0 ms, peak -160 MiB); without
    it the operands are built in one kernel from the packed qkv (`kernels.cellpose_ops.aug_prep`: the bias folded
    into a head dim of 128, the `augmented` form) and attended by cuDNN. q | k | v + bias, projection + bias +
    residual, fc1 + bias + erf GELU and fc2 + bias + residual are `dpt_fused` GEMMs with their epilogues fused.
    Normalisation, tiling and the mask post-processing are portable's, but for two loops (`cellpose_ops.follow`,
    `diffuse`).
    """

    replays = False  # no CUDA graphs

    def __init__(self, ctx: Context) -> None:
        """Portable's fp16 network, the kernel libraries and the blocks' relative-position tables in kernel order."""
        super().__init__(ctx)
        model = self.net
        if not isinstance(model, CellposeSAM):  # pragma: no cover - Portable builds it
            raise TypeError(type(model).__name__)
        self.model = model
        self.ops = self.qc_ops = cellpose_ops.load(ctx.device)
        self.gemm = DptFused(ctx.device)
        self.tables = [cellpose_ops.rel_tables(rh, rw) for rh, rw, _ in model.rel]
        self.net = weak_method(self._forward)

    def _block(
        self,
        blk: Any,  # noqa: ANN401 - a `net._Block`
        x: torch.Tensor,
        tables: tuple[torch.Tensor, torch.Tensor],
        rel: sam_attention.Rel,
    ) -> torch.Tensor:
        """`_Block.forward` with the kernels (`x` `[B, 32, 32, C]` is not modified)."""
        b, h, w, c = x.shape
        a, m, k = blk.attn, blk.mlp, self.gemm
        t = x.reshape(b, h * w, c)
        y = F.layer_norm(t, (c,), blk.norm1.weight, blk.norm1.bias, 1e-6)
        qkv = k.gemm(y, a.qkv.weight, a.qkv.bias)
        o = sam_attention.attend_rp(qkv, HEADS, rel, (h, w))
        if o is None:
            qa, ka, v = cellpose_ops.aug_prep(self.ops, qkv, HEADS, *tables)
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):  # head dim 128 without a mask; no other backend is tried
                o = F.scaled_dot_product_attention(qa, ka, v, scale=1.0).transpose(1, 2).reshape(b, h * w, c)
            del qa, ka, v
        del qkv
        t = k.gemm(o, a.proj.weight, a.proj.bias, res=t)
        y = F.layer_norm(t, (c,), blk.norm2.weight, blk.norm2.bias, 1e-6)
        hid = k.gemm(y, m.lin1.weight, m.lin1.bias, act="gelu")
        return k.gemm(hid, m.lin2.weight, m.lin2.bias, res=t, out=t).view(b, h, w, c)

    def _forward(self, tiles: torch.Tensor) -> torch.Tensor:
        x = self.model.embed(tiles).contiguous()  # the conv's channel-strided layout -> rows of channels
        for blk, tables, rel in zip(self.model.encoder.blocks, self.tables, self.model.rel, strict=True):
            x = self._block(blk, x, tables, rel)
        return self.model.head(x)

    def module(self) -> torch.nn.Module:
        """No exportable module: the kernels are not PyTorch operations.

        Raises:
            NotImplementedError: Always (export `mode="portable"`).
        """
        msg = f"{type(self).__name__} has no exportable module"
        raise NotImplementedError(msg)


RUNNERS = {"portable": Portable, "kernels": Kernels}


def __getattr__(name: str) -> object:
    """`GRAPH_RUNNERS` (FASTFORKS_MLX_GRAPH=1, tools/mlx_core_ab.py): the exported-graph port the hand net replaced."""
    if name != "GRAPH_RUNNERS":
        raise AttributeError(name)
    from fastforks.shared import mlx_wrap  # noqa: PLC0415 - imports torch

    return {"portable_mlx": mlx_wrap.port(Portable)}
