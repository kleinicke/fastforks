"""Point-cloud registration: global (FPFH features + second-order spatial compatibility) and ICP refinement.

Plain PyTorch on any device (fastest on a GPU). `register` aligns two scans of one scene without an initial guess:
voxel grid, normals, FPFH descriptors (Rusu 2009, the Open3D variant), mutual feature matches, SC2-PCR consensus
(Chen et al. 2022: second-order compatibility of the matches' pairwise distances, one rigid fit per seed match) and
point-to-plane ICP. Neighbour searches use a hashed voxel grid (exact within the radius), no k-d tree.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks._core.small_linalg import linalg
from fastforks.stereo.geometry.fit import _points, _work_dtype

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

__all__ = ["Registration", "icp", "register"]

_NORMAL_NN = 30  # normals: nearest neighbours within 2 voxels (Open3D's tutorial setting)
_FPFH_NN = 100  # FPFH: nearest neighbours within 5 voxels
_BINS = 11
_MATCHES = 5000  # feature matches fed to the consensus step
_SEED_SHARE = 0.1  # seeds: this share of the matches, by spectral score
_K1, _K2 = 30, 20  # consensus set per seed, and the share of it that fits the seed's transform
_GATHER = {"cpu": 1 << 18, "gpu": 1 << 24}  # neighbour candidates per chunk of a grid search
_DESCRIPTORS = {"cpu": 1 << 20, "gpu": 1 << 26}  # descriptor distances per chunk of the matching
_ICP_ITERS = 8
_HYPOTHESES = 64  # best consensus hypotheses checked on the clouds
_VERIFY = 2000  # source points the check uses


@dataclass(frozen=True)
class Registration:
    """A rigid transform `target ~ R @ source + t` and how well it fits.

    Attributes:
        R: Rotation `[3, 3]` float32 (determinant +1).
        t: Translation `[3]` float32, in the points' units.
        fitness: `[]` share of the (voxelized) source points with a target point within `voxel` after alignment.
        rmse: `[]` root mean square distance of those points to their target points.
        matches: `[]` int64: feature matches consistent with the transform (0 for `icp`); below about 10 the global
            result is unreliable.
    """

    R: torch.Tensor
    t: torch.Tensor
    fitness: torch.Tensor
    rmse: torch.Tensor
    matches: torch.Tensor

    __repr__ = short_repr

    @property
    def matrix(self) -> torch.Tensor:
        """The `[4, 4]` homogeneous matrix `[[R, t], [0, 1]]`."""
        m = torch.eye(4, dtype=self.R.dtype, device=self.R.device)
        m[:3, :3], m[:3, 3] = self.R, self.t
        return m

    def apply(self, points: torch.Tensor) -> torch.Tensor:
        """`R @ x + t` of `points` `[..., 3]`.

        Args:
            points: Points in the source frame.
        """
        p = _points(points, "points").to(self.R)
        return p @ self.R.T + self.t


def _cloud(x: object, name: str) -> torch.Tensor:
    p = _points(x, name)
    if p.dim() != 2:  # noqa: PLR2004
        msg = f"{name} must be [N, 3], got {tuple(p.shape)}"
        raise InputError(msg)
    p = p[torch.isfinite(p).all(1)].float()
    if p.shape[0] < 3:  # noqa: PLR2004
        msg = f"{name} needs at least 3 finite points, got {p.shape[0]}"
        raise InputError(msg)
    return p


def _voxel_down(p: torch.Tensor, voxel: float) -> torch.Tensor:
    """The centroids of the occupied voxels (cells `floor(p / voxel)`, the cells `_Grid` uses)."""
    cell = torch.floor(p / voxel).long()
    cell = cell - cell.min(0).values
    dims = cell.max(0).values + 1
    key = (cell[:, 0] * dims[1] + cell[:, 1]) * dims[2] + cell[:, 2]
    _, inv, counts = torch.unique(key, return_inverse=True, return_counts=True)
    out = torch.zeros(len(counts), 3, dtype=p.dtype, device=p.device).index_add_(0, inv, p)
    return out / counts[:, None].to(p.dtype)


def _kind(x: torch.Tensor) -> str:
    """The chunk-size key: "cpu" (sized for the cache) or "gpu" (sized for the memory)."""
    return "cpu" if x.device.type == "cpu" else "gpu"


class _Grid:
    """A hashed voxel grid of `points`: the neighbours of a query are in the cells up to `reach` cells around its own.

    With `cell` the voxel size of a `_voxel_down` cloud, every cell holds about one point.
    """

    def __init__(self, points: torch.Tensor, cell: float, reach: int = 1) -> None:
        self.points, self.cell, self.reach = points, cell, reach
        c = torch.floor(points / cell).long()
        self.lo = c.min(0).values - reach  # empty margin cells on each side: neighbour keys never wrap
        c = c - self.lo
        self.dims = c.max(0).values + reach + 1
        key = self._key(c)
        self.order = torch.argsort(key)
        self.keys, counts = torch.unique_consecutive(key[self.order], return_counts=True)
        self.start = torch.cumsum(counts, 0) - counts
        self.counts = counts
        self.cap = int(counts.max())
        r = torch.arange(-reach, reach + 1, device=points.device)
        self.offsets = self._key(torch.cartesian_prod(r, r, r))  # key steps of the (2 reach + 1)^3 cells around

    def _key(self, cell: torch.Tensor) -> torch.Tensor:
        return (cell[..., 0] * self.dims[1] + cell[..., 1]) * self.dims[2] + cell[..., 2]

    def neighbours(self, query: torch.Tensor, k: int, radius: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The `k` nearest points `[Q, k]` (indices, -1 when fewer) within `radius`, and their squared distances.

        Exact when `radius <= reach * cell`.
        """
        idx_out, d2_out = [], []
        width = len(self.offsets) * self.cap
        for q in query.split(max(1, _GATHER[_kind(query)] // width)):
            # queries outside the grid move to its border cells: the cells searched then still cover their neighbours
            cell = torch.floor(q / self.cell).long() - self.lo
            cell = torch.minimum(cell.clamp_min(self.reach), self.dims - 1 - self.reach)
            key = self._key(cell)[:, None] + self.offsets  # [Q, O]
            pos = torch.searchsorted(self.keys, key).clamp_max_(len(self.keys) - 1)
            hit = self.keys[pos] == key
            if self.cap == 1:
                cand, valid = self.order[self.start[pos]], hit
            else:
                slot = torch.arange(self.cap, device=q.device)
                valid = (slot < torch.where(hit, self.counts[pos], 0)[..., None]).flatten(1)  # [Q, O * cap]
                cand = self.order[(self.start[pos][..., None] + slot).clamp_max_(len(self.order) - 1)].flatten(1)
            d2 = (self.points[cand] - q[:, None, :]).square().sum(-1)
            d2 = torch.where(valid & (d2 <= radius**2), d2, torch.inf)
            if k == 1:
                d2k, j = d2.min(1, keepdim=True)
            else:
                d2k, j = d2.topk(min(k, width), dim=1, largest=False)
            idx_out.append(torch.where(torch.isfinite(d2k), cand.gather(1, j), -1))
            d2_out.append(d2k)
        return torch.cat(idx_out), torch.cat(d2_out)


def _normals(p: torch.Tensor, radius: float) -> torch.Tensor:
    """Unit normals `[N, 3]` by PCA of the neighbours within `radius`, oriented towards the origin."""
    idx, _ = _Grid(p, radius).neighbours(p, _NORMAL_NN, radius)
    ok = idx >= 0
    nb = p[idx.clamp_min(0)]
    w = ok.to(p.dtype)[..., None]
    n = w.sum(1).clamp_min(1)
    mu = (nb * w).sum(1) / n
    d = (nb - mu[:, None]) * w
    cov = d.transpose(1, 2) @ d / n[..., None]
    normal = linalg.eigh(cov.double() if p.device.type == "cpu" else cov)[1][..., 0].to(p.dtype)
    flip = (normal * p).sum(1) > 0  # towards the origin: (0 - p) . n > 0
    return torch.where(flip[:, None], -normal, normal)


def _pair_features(
    p1: torch.Tensor, n1: torch.Tensor, p2: torch.Tensor, n2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The FPFH angle features (Open3D `ComputePairFeatures`) of point pairs: (f1 in [-pi, pi], f2, f3 in [-1, 1])."""
    dp = p2 - p1
    dist = dp.norm(dim=-1).clamp_min(1e-30)
    a1 = (n1 * dp).sum(-1) / dist
    a2 = (n2 * dp).sum(-1) / dist
    swap = torch.acos(a1.abs().clamp(max=1)) > torch.acos(a2.abs().clamp(max=1))
    s = swap[..., None]
    m1, m2 = torch.where(s, n2, n1), torch.where(s, n1, n2)
    dp = torch.where(s, -dp, dp)
    f3 = torch.where(swap, -a2, a1)
    v = torch.linalg.cross(dp, m1, dim=-1)
    vn = v.norm(dim=-1, keepdim=True)
    v = torch.where(vn > 0, v / vn.clamp_min(1e-30), 0.0)
    w = torch.linalg.cross(m1, v, dim=-1)
    f2 = (v * m2).sum(-1)
    f1 = torch.atan2((w * m2).sum(-1), (m1 * m2).sum(-1))
    return f1, f2, f3


def _fpfh(p: torch.Tensor, normals: torch.Tensor, radius: float) -> torch.Tensor:
    """FPFH descriptors `[N, 33]` (Open3D's definition: 100-normalised sub-histograms, inverse squared distances)."""
    idx, d2 = _Grid(p, radius).neighbours(p, _FPFH_NN, radius)
    me = torch.arange(len(p), device=p.device)[:, None]
    ok = (idx >= 0) & (idx != me)
    j = idx.clamp_min(0)
    f1, f2, f3 = _pair_features(p[:, None], normals[:, None], p[j], normals[j])
    bins = torch.stack(
        [
            ((f1 + math.pi) / (2 * math.pi) * _BINS).floor(),
            ((f2 + 1) / 2 * _BINS).floor() + _BINS,
            ((f3 + 1) / 2 * _BINS).floor() + 2 * _BINS,
        ],
        -1,
    )
    lo = torch.tensor([0, _BINS, 2 * _BINS], device=p.device)
    bins = torch.minimum(torch.maximum(bins.long(), lo), lo + _BINS - 1)
    count = ok.sum(1, keepdim=True)
    inc = torch.where(ok, 100.0 / count.clamp_min(1), 0.0).to(p.dtype)
    spfh = torch.zeros(len(p), 3 * _BINS, dtype=p.dtype, device=p.device)
    spfh.scatter_add_(1, bins.flatten(1), inc[..., None].expand(-1, -1, 3).flatten(1))
    wgt = torch.where(ok & (d2 > 0), 1 / d2.clamp_min(1e-30), 0.0).to(p.dtype)  # [N, K]
    acc = torch.einsum("nk,nkf->nf", wgt, spfh[j])
    sums = acc.view(-1, 3, _BINS).sum(-1, keepdim=True)
    acc = (acc.view(-1, 3, _BINS) * torch.where(sums > 0, 100 / sums.clamp_min(1e-30), 0.0)).flatten(1)
    return acc + spfh


def _matches(fs: torch.Tensor, ft: torch.Tensor, limit: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Feature matches (source, target indices): mutual nearest neighbours first, then one-way ones, by ratio.

    One pass over the descriptor distances (row chunks): the two nearest targets of each source, and the nearest
    source of each target.
    """
    ff = (ft * ft).sum(1)
    col_d = torch.full((len(ft),), torch.inf, device=fs.device)
    col_i = torch.zeros(len(ft), dtype=torch.int64, device=fs.device)
    fwd, ratio = [], []
    rows = max(1, _DESCRIPTORS[_kind(fs)] // max(len(ft), 1))
    for start in range(0, len(fs), rows):
        chunk = fs[start : start + rows]
        d2 = torch.addmm(ff, chunk, ft.T, alpha=-2).add_((chunk * chunk).sum(1, keepdim=True)).clamp_min_(0)
        cd, ci = d2.min(0)
        better = cd < col_d
        col_d, col_i = torch.where(better, cd, col_d), torch.where(better, ci + start, col_i)
        d1, i1 = d2.min(1)
        if len(ft) > 1:
            d2.scatter_(1, i1[:, None], torch.inf)
            ratio.append((d1 / d2.min(1).values.clamp_min(1e-30)).sqrt())
        else:
            ratio.append(torch.zeros_like(d1))
        fwd.append(i1)
    fwd_i, r = torch.cat(fwd), torch.cat(ratio)
    mutual = col_i[fwd_i] == torch.arange(len(fs), device=fs.device)
    order = torch.argsort(r + 2 * (~mutual).to(r.dtype))[:limit]  # ratios <= 1: mutual ones sort first
    return order, fwd_i[order]


def _kabsch(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted rigid fits `b ~ R a + t` of batches `[S, K, 3]` (weights `[S, K]`), in the work dtype."""
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-30)
    ma, mb = (w[..., None] * a).sum(-2), (w[..., None] * b).sum(-2)
    cov = torch.einsum("sk,ski,skj->sij", w, b - mb[:, None], a - ma[:, None])
    u, _, vh = linalg.svd(cov)
    d = torch.ones(cov.shape[:-1], dtype=cov.dtype, device=cov.device)
    d[:, 2] = torch.sign(linalg.det(u) * linalg.det(vh))
    r = u @ (d[..., None] * vh)
    return r, mb - (r @ ma[..., None])[..., 0]


def _consensus(src: torch.Tensor, tgt: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SC2-PCR: the rigid transform most matches agree with, from matched points `[M, 3]` each; and its inliers."""
    dtype = _work_dtype(src.device)
    cs, ct = src.mean(0), tgt.mean(0)
    s, t = src - cs, tgt - ct  # centred float32: the pairwise distances stay exact enough for any coordinates
    m = len(s)
    diff = torch.cdist(s, s) - torch.cdist(t, t)
    hard = (diff.abs() < tau).float()
    hard.fill_diagonal_(0)
    # seeds: the matches the leading eigenvector of the compatibility weights most (power iteration)
    soft = (1 - diff.square_() / tau**2).clamp_min_(0)
    soft.fill_diagonal_(0)
    del diff
    v = torch.ones(m, device=s.device)
    for _ in range(20):
        v = soft @ v
        v = v / v.norm().clamp_min(1e-30)
    del soft
    seeds = v.topk(max(1, min(m, round(_SEED_SHARE * m)))).indices
    hs = hard[seeds]
    sc2 = hs * (hs @ hard)  # second-order compatibility of the seeds: the compatible matches each pair shares
    k1 = min(_K1, m)
    nb = sc2.topk(k1, dim=1).indices  # [S, k1] the seed's most compatible matches
    nb[:, 0] = seeds
    local_h = hard[nb[:, :, None], nb[:, None, :]]  # [S, k1, k1]
    local = local_h * (local_h @ local_h)
    k2 = min(_K2, k1)
    keep = local[:, 0].topk(k2, dim=1).indices  # the members most compatible with the seed in its local set
    keep[:, 0] = 0
    sel = nb.gather(1, keep)
    w = local.gather(1, keep[:, :, None].expand(-1, -1, k1)).sum(-1) + 1  # vote of each member
    r, tr = _kabsch(s[sel].to(dtype), t[sel].to(dtype), w.to(dtype))
    rf, tf = r.float(), tr.float()
    res = (torch.baddbmm(tf[:, None], s.expand(len(r), -1, -1), rf.transpose(1, 2)) - t).norm(dim=-1)  # [S, M]
    score = (1 - (res / tau).square()).clamp_min(0).sum(1)  # truncated quadratic: inlier count, closer counts more
    top = score.topk(min(_HYPOTHESES, len(score))).indices
    rb, tb = r[top], tr[top]  # [H, 3, 3], [H, 3]
    sd, td = s.to(dtype), t.to(dtype)
    for scale in (1.0, 1.0, 0.75, 0.5):  # refit each on its inliers, tightening the threshold
        res = (torch.baddbmm(tb[:, None], sd.expand(len(rb), -1, -1), rb.transpose(1, 2)) - td).norm(dim=-1)
        w = (res < scale * tau).to(dtype)
        r2, t2 = _kabsch(sd.expand(len(rb), -1, -1), td.expand(len(rb), -1, -1), w)
        good = w.sum(1) >= 3  # noqa: PLR2004
        rb, tb = torch.where(good[:, None, None], r2, rb), torch.where(good[:, None], t2, tb)
    res = (torch.baddbmm(tb[:, None], sd.expand(len(rb), -1, -1), rb.transpose(1, 2)) - td).norm(dim=-1)
    return rb, tb + ct.to(dtype) - rb @ cs.to(dtype), res < tau


def _verify(src: torch.Tensor, tgt: torch.Tensor, r: torch.Tensor, t: torch.Tensor, radius: float) -> torch.Tensor:
    """The index of the hypothesis `[H]` that puts the most of `src` close to `tgt` (truncated quadratic score)."""
    sub = src[:: max(1, len(src) // _VERIFY)]
    p = torch.baddbmm(t[:, None].float(), sub.expand(len(r), -1, -1), r.transpose(1, 2).float())  # [H, n, 3]
    _, d2 = _Grid(tgt, radius / 2, 2).neighbours(p.reshape(-1, 3), 1, radius)
    score = (1 - d2.view(len(r), -1) / radius**2).clamp_min(0).sum(1)
    return score.argmax()


def _so3_exp(w: torch.Tensor) -> torch.Tensor:
    """The rotation matrix of the rotation vector `w` (Rodrigues; no host sync)."""
    theta = w.norm().clamp_min(1e-30)
    z = torch.zeros((), dtype=w.dtype, device=w.device)
    k = torch.stack([z, -w[2], w[1], w[2], z, -w[0], -w[1], w[0], z]).view(3, 3)
    eye = torch.eye(3, dtype=w.dtype, device=w.device)
    return eye + (torch.sin(theta) / theta) * k + ((1 - torch.cos(theta)) / theta**2) * (k @ k)


def _icp(
    stages: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, float]],
    r: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Point-to-plane ICP (Gauss-Newton, Tukey weights), stages of (source, target, target normals, cell, threshold).

    A fixed number of iterations per stage, without host syncs.
    """
    dtype = _work_dtype(r.device)
    for src, tgt, normals, cell, thr in stages:
        grid = _Grid(tgt, cell, math.ceil(thr / cell - 1e-6))
        centre = src.mean(0).to(dtype)
        for _ in range(_ICP_ITERS):
            p = src @ r.T.to(src.dtype) + t.to(src.dtype)
            j, _ = grid.neighbours(p, 1, thr)
            j = j[:, 0]
            jj = j.clamp_min(0)
            pp, q, n = p.to(dtype), tgt[jj].to(dtype), normals[jj].to(dtype)
            res = ((pp - q) * n).sum(1)
            w = torch.where(j >= 0, (1 - (res / thr).square()).clamp_min(0).square(), 0)  # Tukey, c = threshold
            jac = torch.cat([torch.linalg.cross(pp - centre, n, dim=1), n], 1)  # d res / d (omega, dt) about centre
            jw = jac * w[:, None]
            h = jw.T @ jac
            h = h + torch.eye(6, dtype=dtype, device=r.device) * (1e-9 * h.diagonal().mean() + 1e-30)
            x = -linalg.solve_ex(h, jw.T @ res)[0]
            dr = _so3_exp(x[:3])
            r, t = dr @ r, dr @ (t - centre) + centre + x[3:]
    return r, t


def _fit(src: torch.Tensor, tgt: torch.Tensor, r: torch.Tensor, t: torch.Tensor, radius: float) -> tuple:
    p = src @ r.T.to(src.dtype) + t.to(src.dtype)
    j, d2 = _Grid(tgt, radius / 2, 2).neighbours(p, 1, radius)
    ok = j[:, 0] >= 0
    fitness = ok.float().mean()
    rmse = torch.where(ok, d2[:, 0], 0).sum().div(ok.sum().clamp_min(1)).sqrt()
    return fitness, rmse.float()


def _voxel_size(source: torch.Tensor, voxel: float | None) -> float:
    if voxel is None:
        extent = source.max(0).values - source.min(0).values
        return float(extent.norm()) / 100
    if not voxel > 0:
        msg = f"voxel must be positive, got {voxel}"
        raise InputError(msg)
    return float(voxel)


def register(source: torch.Tensor, target: torch.Tensor, *, voxel: float | None = None) -> Registration:
    """Align two point clouds of one scene without an initial guess (global registration + ICP).

    Use it for scans or depth-map clouds that overlap by about 30 % or more, in the same units, in any relative
    rotation. Normals are oriented towards each cloud's origin (the sensor, for clouds in their camera frame).

    Args:
        source: Points `[N, 3]` (tensor, numpy array or list; non-finite rows are dropped).
        target: Points `[M, 3]`; the result runs on `source`'s device.
        voxel: Grid size the clouds are thinned to, in the points' units: about 1 % of the scene's extent (5 cm for
            rooms, as 3DMatch); `None` takes 1 % of the source's bounding-box diagonal. Features use 5 voxels,
            inliers 2 voxels, ICP refines on a grid of half a voxel.

    Returns:
        The `Registration` (`target ~ R @ source + t`).

    Raises:
        InputError: Bad shapes, fewer than 3 points, a non-positive voxel.
    """
    src = _cloud(source, "source")
    tgt = _cloud(target, "target").to(src.device)
    v = _voxel_size(src, voxel)
    dtype = _work_dtype(src.device)
    ds, dt = _voxel_down(src, v), _voxel_down(tgt, v)
    ns, nt = _normals(ds, 2 * v), _normals(dt, 2 * v)
    fs, ft = _fpfh(ds, ns, 5 * v), _fpfh(dt, nt, 5 * v)
    i, j = _matches(fs, ft, _MATCHES)
    if len(i) < 3:  # noqa: PLR2004
        r, t, inl = torch.eye(3, dtype=dtype, device=src.device), torch.zeros(3, dtype=dtype, device=src.device), i
    else:
        rh, th, inl_h = _consensus(ds[i], dt[j], 2 * v)
        best = _verify(ds, dt, rh, th, 2 * v)
        r, t, inl = rh[best], th[best], inl_h[best]
    fs2, ft2 = _voxel_down(src, v / 2), _voxel_down(tgt, v / 2)
    n2 = _normals(ft2, v)
    r, t = _icp([(ds, dt, nt, v, 2 * v), (fs2, ft2, n2, v / 2, v), (fs2, ft2, n2, v / 2, v / 2)], r, t)
    fitness, rmse = _fit(fs2, ft2, r, t, v)
    return Registration(r.float(), t.float(), fitness, rmse, inl.sum())


def icp(
    source: torch.Tensor,
    target: torch.Tensor,
    *,
    threshold: float,
    init: torch.Tensor | None = None,
    voxel: float | None = None,
) -> Registration:
    """Refine a rough alignment by point-to-plane ICP (robust Tukey weights, coarse to fine).

    Args:
        source: Points `[N, 3]`.
        target: Points `[M, 3]`.
        threshold: Largest distance of a point to its match at the start, in the points' units (about the error of
            `init`); the search halves it twice.
        init: Optional `[4, 4]` start (`target ~ init @ source`); identity by default.
        voxel: Optional grid the clouds are thinned to first (default: none).

    Returns:
        The `Registration`; `fitness` and `rmse` within the final threshold.

    Raises:
        InputError: Bad shapes or a non-positive threshold.
    """
    if not threshold > 0:
        msg = f"threshold must be positive, got {threshold}"
        raise InputError(msg)
    src = _cloud(source, "source")
    tgt = _cloud(target, "target").to(src.device)
    if voxel is not None:
        src, tgt = _voxel_down(src, _voxel_size(src, voxel)), _voxel_down(tgt, _voxel_size(src, voxel))
    dtype = _work_dtype(src.device)
    m = torch.eye(4, dtype=dtype, device=src.device) if init is None else torch.as_tensor(init).to(src.device, dtype)
    if m.shape != (4, 4):
        msg = f"init must be [4, 4], got {tuple(m.shape)}"
        raise InputError(msg)
    n = _normals(tgt, threshold / 2)
    stages = [(src, tgt, n, threshold / 2, threshold / k) for k in (1, 2, 4)]
    r, t = _icp(stages, m[:3, :3], m[:3, 3])
    fitness, rmse = _fit(src, tgt, r, t, threshold / 4)
    return Registration(r.float(), t.float(), fitness, rmse, torch.zeros((), dtype=torch.int64, device=src.device))
