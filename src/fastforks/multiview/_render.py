# ruff: noqa: PLR0913, PLR0917 - gsplat's rasterization arguments
"""Gaussian rasterizer in plain PyTorch: upstream's `gsplat.rasterization` call, forward only.

`Gaussians.render` (`draw`) shows a scene with it. ReSplat renders its input views to refine the Gaussians
(`rasterize_mode="antialiased"`, `eps2d=0.1`, covariances given, SH colours, no background). This follows gsplat's CUDA
kernels: EWA projection with the Jacobian clamped to 1.3 x the field of view, a blur with or without opacity
compensation (`ANTIALIASED`, `CLASSIC`), the opacity-aware 3.33 sigma bounding box, depth order inside tiles (16 x 16,
subdivided on CUDA), and per pixel `alpha = min(0.99, o exp(-sigma))` (skipped below 1 / 255) composited front to back
until the transmittance would fall to 1e-4. Each step handles up to `CHUNK` Gaussians per tile.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from bisect import bisect_right
from typing import TYPE_CHECKING

import numpy as np
import torch

from fastforks._core import cameras
from fastforks._core.errors import InputError
from fastforks._core.kernels import auto_kernels
from fastforks._core.upload import device_tensor
from fastforks.kernels import gsraster
from fastforks.multiview._runner import invert

from ._gaussians import FIELDS
from ._harmonics import basis
from ._splat import normalized_intrinsics

if TYPE_CHECKING:
    from ._gaussians import ArrayLike, Gaussians

log = logging.getLogger(__name__)

TILE = 16  # fixed: gsplat's tile size
CHUNK = 64  # Gaussians per tile composited per step (memory: tiles x pixels x CHUNK floats)
ALPHA_MIN = 1 / 255  # fixed: gsplat ALPHA_THRESHOLD
ALPHA_MAX = 0.99  # fixed: gsplat MAX_ALPHA
T_MIN = 1e-4  # fixed: gsplat TRANSMITTANCE_THRESHOLD
EXTEND = 3.33  # fixed: gsplat GAUSSIAN_EXTEND
CLASSIC = 0.3, 1.0  # fixed: `blur, floor` of the 3DGS paper's renderer, which viewers follow: no compensation
ANTIALIASED = 0.1, 0.005  # fixed: ReSplat's (gsplat's "antialiased" mode with eps2d 0.1 and MIN_COMPENSATION)
SH = 16  # fixed: coefficients of the degree-3 basis
NEAR, FAR = 0.01, 1e10  # fixed: gsplat's default near and far planes (`draw`)


def quaternion_matrix(q: torch.Tensor) -> torch.Tensor:
    """Upstream `quaternion_to_matrix`: `(x, y, z, w)` quaternions `[..., 4]` -> rotations `[..., 3, 3]`."""
    i, j, k, r = q.unbind(-1)
    two_s = 2 / ((q * q).sum(-1) + 1e-8)
    m = (
        1 - two_s * (j * j + k * k), two_s * (i * j - k * r), two_s * (i * k + j * r),
        two_s * (i * j + k * r), 1 - two_s * (i * i + k * k), two_s * (j * k - i * r),
        two_s * (i * k - j * r), two_s * (j * k + i * r), 1 - two_s * (i * i + j * j),
    )  # fmt: skip
    return torch.stack(m, -1).unflatten(-1, (3, 3))


def sh_basis(d: torch.Tensor) -> torch.Tensor:
    """The degree-3 real SH basis of gsplat (`_eval_sh_bases_fast`) of unit directions `[..., 3]` -> `[..., 16]`."""
    return basis(*d.unbind(-1), torch)


def _project(
    means: torch.Tensor, cov: torch.Tensor, opac: torch.Tensor, w2c: torch.Tensor, k: torch.Tensor, h: int, w: int,
    near: float, far: float, blur: float, floor: float,
) -> tuple[torch.Tensor, ...]:  # fmt: skip
    """One view through gsplat `fully_fused_projection` (pinhole).

    Returns visible ids, means2d, conics, compensated opacities, depths, radii.
    """
    r, t = w2c[:3, :3], w2c[:3, 3]
    mc = means @ r.T + t
    x, y, z = mc.unbind(-1)
    cc = r @ cov @ r.T
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    tfx, tfy = 0.5 * w / fx, 0.5 * h / fy
    tx = z * (x / z).clamp(-(cx / fx + 0.3 * tfx), (w - cx) / fx + 0.3 * tfx)
    ty = z * (y / z).clamp(-(cy / fy + 0.3 * tfy), (h - cy) / fy + 0.3 * tfy)
    zero = torch.zeros_like(z)
    jac = torch.stack((fx / z, zero, -fx * tx / (z * z), zero, fy / z, -fy * ty / (z * z)), -1).view(-1, 2, 3)
    c2 = jac @ cc @ jac.transpose(1, 2)
    a, b, c = c2[:, 0, 0], c2[:, 0, 1], c2[:, 1, 1]
    det0 = a * c - b * c2[:, 1, 0]
    a, c = a + blur, c + blur
    det = a * c - b * c2[:, 1, 0]
    comp = (det0 / det).clamp_min(floor**2).sqrt()
    o = opac * comp
    m2 = torch.stack((fx * x / z + cx, fy * y / z + cy), -1)
    extend = (2 * torch.log(o.clamp_min(ALPHA_MIN) / ALPHA_MIN)).sqrt().clamp_max(EXTEND)
    rx, ry = (extend * a.clamp_min(0).sqrt()).ceil(), (extend * c.clamp_min(0).sqrt()).ceil()
    ok = (z >= near) & (z <= far) & (det > 0) & (o >= ALPHA_MIN) & ((rx > 0) | (ry > 0))
    ok &= (m2[:, 0] + rx > 0) & (m2[:, 0] - rx < w) & (m2[:, 1] + ry > 0) & (m2[:, 1] - ry < h)
    ids = ok.nonzero()[:, 0]
    ids = ids[z[ids].argsort(stable=True)]  # front to back
    conic = torch.stack((c / det, -(b + c2[:, 1, 0]) / 2 / det, a / det), -1)
    return ids, m2[ids], conic[ids], o[ids], torch.stack((rx, ry), -1)[ids]


def _composite_into(
    pixels: torch.Tensor,
    centres: torch.Tensor,
    conic: torch.Tensor,
    opacity: torch.Tensor,
    colour: torch.Tensor,
    current: torch.Tensor,
    image: torch.Tensor,
) -> None:
    """Composite one tile chunk, reusing owned scratch tensors on CUDA inference."""
    dx = pixels[:, :, None, 0] - centres[:, None, :, 0]
    dy = pixels[:, :, None, 1] - centres[:, None, :, 1]
    sigma = (conic[:, None, :, 1] * dx).mul_(dy)
    dx.square_().mul_(conic[:, None, :, 0])
    dy.square_().mul_(conic[:, None, :, 2])
    sigma.add_(dx.add_(dy).mul_(0.5))
    del dx, dy
    rejected = sigma < 0
    alpha = sigma.neg_().exp_().mul_(opacity).clamp_max_(ALPHA_MAX)
    alpha.masked_fill_(rejected.logical_or_(alpha < ALPHA_MIN), 0.0)
    del rejected
    # Scan over Gaussians with consecutive pixels on consecutive threads. Include the incoming
    # transmittance so the same scan supplies the exclusive weights and the next chunk's state.
    factors = torch.cat((current[None], (1 - alpha).movedim(-1, 0)), 0)
    trans = factors.cumprod(0)
    del factors
    current.copy_(trans[-1])
    # Each factor is in [0, 1]. A pixel past the threshold stays there across later chunks.
    weights = alpha.mul_(trans[:-1].movedim(0, -1))
    weights.masked_fill_(trans[1:].movedim(0, -1) <= T_MIN, 0.0)
    image += weights @ colour


def render(  # noqa: PLR0915 - one tile pass per view
    means: torch.Tensor, covariances: torch.Tensor, opacities: torch.Tensor, harmonics: torch.Tensor,
    c2w: torch.Tensor, k_norm: torch.Tensor, h: int, w: int, near: float, far: float,
    blur: float, floor: float,
) -> torch.Tensor:  # fmt: skip
    """Render the views `[V, 3, h, w]` (fp32) of the Gaussians.

    Gaussians: `means [N, 3]`, `covariances [N, 3, 3]`, `opacities [N]`, `harmonics [N, 3, 16]`; cameras
    `c2w [V, 4, 4]` with intrinsics `k_norm [V, 3, 3]` normalised by the image size.
    `blur` px^2 are added to the projected variances; `floor`: least opacity compensation for that (1: none).
    """
    means, opacities = means.float(), opacities.float()
    cov = covariances.float().triu()
    cov = cov + cov.transpose(1, 2) - torch.diag_embed(cov.diagonal(dim1=1, dim2=2))  # gsplat reads the upper triangle
    sh = harmonics.float()
    w2c = invert(c2w.float())
    dev = means.device
    reuse = means.is_cuda and not (torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled())
    # Smaller bins reduce wasted pixel evaluations on narrow projected Gaussians.
    tile_size = 4 if reuse else TILE
    tw, th = (w + tile_size - 1) // tile_size, (h + tile_size - 1) // tile_size
    py, px = torch.meshgrid(torch.arange(tile_size, device=dev), torch.arange(tile_size, device=dev), indexing="ij")
    local = torch.stack((px, py), -1).view(1, tile_size * tile_size, 2).float()
    origin = torch.stack(torch.meshgrid(torch.arange(th, device=dev), torch.arange(tw, device=dev), indexing="ij"), -1)
    pix = origin.view(-1, 1, 2).flip(-1).float() * tile_size + local + 0.5  # [tiles, pixels, 2] pixel centres (x, y)
    out = []
    for v in range(c2w.shape[0]):
        k = k_norm[v].float() * device_tensor((w, h, 1.0), device=dev)[:, None]
        ids, m2, conic, o, rad = _project(means, cov, opacities, w2c[v], k, h, w, near, far, blur, floor)
        d = means[ids] - c2w[v, :3, 3].float()
        col = (sh[ids] @ sh_basis(d / d.norm(dim=-1, keepdim=True))[..., None])[..., 0].add(0.5).clamp_min(0)
        # tiles touched by every Gaussian (gsplat isect_tiles), in front-to-back order, then grouped by tile
        lo = ((m2 - rad) / tile_size).floor().clamp(min=0)
        hi = ((m2 + rad) / tile_size).ceil()
        lo, hi = lo.long(), torch.stack((hi[:, 0].clamp(max=tw), hi[:, 1].clamp(max=th)), -1).long()
        n = (hi - lo).clamp_min(0)
        cnt = n[:, 0] * n[:, 1]
        # one host sync for the pair count; every repeat_interleave without output_size (and bincount) syncs again
        total = int(cnt.sum())
        g = torch.repeat_interleave(torch.arange(len(ids), device=dev), cnt, output_size=total)
        j = torch.arange(total, device=dev) - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt, output_size=total)
        tile = (lo[g, 1] + j // n[g, 0]) * tw + lo[g, 0] + j % n[g, 0]
        tile, perm = tile.sort(stable=True)
        g = g[perm]
        per = torch.zeros(tw * th, dtype=torch.long, device=dev).index_add_(0, tile, torch.ones_like(tile))  # bincount
        rank = per.argsort(descending=True, stable=True)
        active = per[rank]
        counts = active.tolist() if reuse else None
        packed = None
        if counts is None:
            length = int(per.max()) if len(g) else 0
            pos = torch.arange(total, device=dev) - torch.repeat_interleave(per.cumsum(0) - per, per, output_size=total)
            slot = torch.empty_like(rank)
            slot[rank] = torch.arange(len(rank), device=dev)
            table = torch.full((tw * th, max(length, 1)), len(ids), dtype=torch.long, device=dev)
            table[slot[tile], pos] = g
        else:
            # Keep the sorted pairs packed. Dense tables would allocate the most crowded tile's
            # entire list for every tile in the image. One transfer gives all active counts.
            counts.reverse()
            length = counts[-1] if counts else 0
            offsets = (per.cumsum(0) - per)[rank, None]
            cols = torch.arange(CHUNK, device=dev)
            table = torch.cat((g, g.new_full((1,), len(ids))))
            packed = counts, offsets, cols
        m2p, conp = torch.cat((m2, m2.new_zeros(1, 2))), torch.cat((conic, conic.new_zeros(1, 3)))
        op, colp = torch.cat((o, o.new_zeros(1))), torch.cat((col, col.new_zeros(1, 3)))  # padding: opacity 0
        p = pix[rank]
        t_cur = p.new_ones(p.shape[:2])
        done = torch.zeros_like(t_cur, dtype=torch.bool)
        img = p.new_zeros(*p.shape[:2], 3)
        for s in range(0, length, CHUNK):
            if packed is None:
                nt = int((active > s).sum())
                gi = table[:nt, s : s + CHUNK]
            else:
                counts, offsets, cols = packed
                nt = len(counts) - bisect_right(counts, s)
                j = cols[: length - s] + s
                gi = table[(offsets[:nt] + j).masked_fill_(j >= active[:nt, None], total)]
            if reuse:
                _composite_into(p[:nt], m2p[gi], conp[gi], op[gi][:, None], colp[gi], t_cur[:nt], img[:nt])
                continue
            dx = p[:nt, :, None] - m2p[gi][:, None]  # [nt, pixels, chunk, 2]
            cn = conp[gi][:, None]
            sigma = (
                0.5 * (cn[..., 0] * dx[..., 0] ** 2 + cn[..., 2] * dx[..., 1] ** 2)
                + cn[..., 1] * dx[..., 0] * dx[..., 1]
            )
            alpha = (op[gi][:, None] * torch.exp(-sigma)).clamp_max(ALPHA_MAX)
            alpha = torch.where((sigma < 0) | (alpha < ALPHA_MIN), 0.0, alpha)
            trans = t_cur[:nt, :, None] * torch.cumprod(1 - alpha, -1)
            inc = (trans > T_MIN) & ~done[:nt, :, None]
            before = torch.cat((t_cur[:nt, :, None], trans[..., :-1]), -1)
            wgt = torch.where(inc, alpha * before, 0.0)
            img[:nt] += wgt @ colp[gi]
            t_cur[:nt] = torch.where(inc, 1 - alpha, 1.0).prod(-1) * t_cur[:nt]
            done[:nt] |= trans[..., -1] <= T_MIN
        tiles = torch.empty_like(img)
        tiles[rank] = img
        out.append(
            tiles.view(th, tw, tile_size, tile_size, 3)
            .permute(4, 0, 2, 1, 3)
            .reshape(3, th * tile_size, tw * tile_size)[:, :h, :w]
        )
    return torch.stack(out)


def draw(g: Gaussians, cam_to_world: ArrayLike, intrinsics: ArrayLike, height: int, width: int) -> torch.Tensor:
    """`Gaussians.render`."""
    if isinstance(g.means, np.ndarray):
        host = dataclasses.replace(g, **{k: torch.from_numpy(getattr(g, k)) for k in FIELDS})
        return draw(host, cam_to_world, intrinsics, height, width).numpy()
    if height < 1 or width < 1:
        msg = f"the image must be at least 1 x 1, got {height} x {width}"
        raise InputError(msg)
    poses = torch.as_tensor(cam_to_world).float()
    if poses.ndim not in {2, 3} or poses.shape[-2:] != (4, 4):
        msg = f"cam_to_world must be a [4, 4] or [V, 4, 4] array, got shape {tuple(poses.shape)}"
        raise InputError(msg)
    host_poses = poses.cpu()
    if not bool(cameras.valid(host_poses, "cam_to_world")):
        msg = f"cam_to_world: {cameras.problem(host_poses, 'cam_to_world')}"
        raise InputError(msg)
    dev = g.means.device
    c2w = host_poses.reshape(-1, 4, 4).to(dev)
    pixels = cameras.intrinsics_input(intrinsics, len(c2w), "cpu").numpy()
    k = torch.from_numpy(normalized_intrinsics(pixels, height, width)).to(dev)
    r = quaternion_matrix(g.rotations.float().roll(-1, -1)) * g.scales.float()[:, None]
    sh = g.harmonics.new_zeros(len(g), 3, SH, dtype=torch.float32)
    kept = min(SH, g.harmonics.shape[-1])
    sh[..., :kept] = g.harmonics[..., :kept]
    mod = auto_kernels(gsraster.load, dev, log) if dev.type == "cuda" else None
    fn = render if mod is None else functools.partial(gsraster.render, mod)
    mode = ANTIALIASED if g.antialiased else CLASSIC
    out = [  # one view at a time: the tile lists of all views together take many times the memory
        fn(g.means, r @ r.mT, g.opacities, sh, c2w[i : i + 1], k[i : i + 1], height, width, NEAR, FAR, *mode)
        for i in range(len(c2w))
    ]
    images = torch.cat(out).clamp_(0, 1)
    return images if poses.ndim == 3 else images[0]  # noqa: PLR2004 - [V, 4, 4]
