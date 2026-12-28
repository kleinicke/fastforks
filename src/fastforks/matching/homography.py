"""Homography, affine and similarity RANSAC of pixel matches, batched over pairs on the GPU (or CPU).

```python
from fastforks.matching import estimate_homography

h = estimate_homography(points1, points2)  # pixels [N, 2] x 2 (or [P, N, 2] for P pairs)
h.H, h.inliers  # [3, 3] with x2 ~ H x1 (H[2, 2] = 1), [N] bool
h = estimate_homography(points1, points2, model="similarity")  # rotation, scale, shift (4 dof); "affine": 6 dof
```

The protocol is OpenCV's `findHomography` / `estimateAffine2D` / `estimateAffinePartial2D` (RANSAC on the forward
transfer error `|x2 - H x1|` below `threshold` px, confidence 0.99999, at most 1000 iterations) on Hartley-normalised
pixels, with the RANSAC rounds of `estimate_pose` (all pairs and a few hundred hypotheses per round at once, MSAC
scores), then inlier refits and, for homographies, Gauss-Newton on the transfer error of the inliers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks._core.small_linalg import linalg
from fastforks.matching.relative_pose import _ROUND, _SCORE_ELEMENTS, _SEED, _TOP, _check, _key, _ransac

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

__all__ = ["Homography", "estimate_homography"]

HomographyModel = Literal["homography", "affine", "similarity"]
_SAMPLE = {"homography": 4, "affine": 3, "similarity": 2}  # matches per minimal sample
_REFITS = 3  # inlier refits of the final model
_GAUSS_NEWTON = 5  # transfer-error iterations of a final homography
_EPS = 1e-8


@dataclass(frozen=True)
class Homography:
    """Planar transform from image 1 to image 2 (`x2 ~ H x1` in pixels), per pair for a batch.

    Attributes:
        H: `[3, 3]` (`[P, 3, 3]` for a batch) with `H[2, 2] = 1`; for `"affine"` / `"similarity"` the last row is
            `(0, 0, 1)`, a similarity's upper-left block is `s R`.
        inliers: `[N]` bool (`[P, N]`): matches whose transfer error is below `threshold` (false where `mask` was).
        ok: `[]` bool (`[P]`): a model with at least the minimal sample of inliers was found; `H` is the identity
            otherwise.
    """

    H: torch.Tensor
    inliers: torch.Tensor
    ok: torch.Tensor

    __repr__ = short_repr


def estimate_homography(
    points1: torch.Tensor,
    points2: torch.Tensor,
    *,
    model: HomographyModel = "homography",
    threshold: float = 3.0,
    mask: torch.Tensor | None = None,
) -> Homography:
    """RANSAC of a homography, affine map or similarity from pixel matches, one pair or a batch of pairs at once.

    Args:
        points1: Pixel keypoints in image 1, `[N, 2]` or `[P, N, 2]` (float tensor, numpy array or list; any device).
        points2: The matching keypoints in image 2, same shape.
        model: `"homography"` (8 dof, 4-point samples), `"affine"` (6 dof, 3 points) or `"similarity"` (rotation,
            uniform scale and shift, 4 dof, 2 points).
        threshold: Inlier threshold in pixels of image 2 (transfer error; OpenCV's default 3).
        mask: `[N]` / `[P, N]` bool, the matches to use (pairs of a batch with fewer matches pad with false).

    Returns:
        The `Homography`, unbatched if the inputs were.

    Raises:
        InputError: Shapes do not match, fewer matches than the minimal sample, a non-positive threshold or an
            unknown `model`.
    """
    if model not in _SAMPLE:
        msg = f"model must be 'homography', 'affine' or 'similarity', got {model!r}"
        raise InputError(msg)
    sample = _SAMPLE[model]
    batched, p1, p2, valid = _check(points1, points2, threshold, mask, sample)
    dev = p1.device
    P, N = p1.shape[:2]
    gen = torch.Generator(dev).manual_seed(_SEED)
    order = torch.argsort(torch.rand(P, N, device=dev, generator=gen) + (~valid).float(), dim=1)
    p1, p2 = (torch.gather(p, 1, order[..., None].expand(P, N, 2)) for p in (p1, p2))
    counts = valid.sum(1)
    valid = torch.arange(N, device=dev)[None] < counts[:, None]
    t1, t2 = _normaliser(p1, valid), _normaliser(p2, valid)
    x1, x2 = _apply(t1, p1), _apply(t2, p2)
    thr2 = (threshold * t2[:, 0, 0]) ** 2  # image-2 pixels -> its normalised units
    scorer = _Scorer(model, x1, x2, valid, thr2)
    best, score, count = _ransac(scorer, counts, sample, _ROUND, _TOP, gen)
    best, count = scorer.finish(best, score, count)
    ok = (count >= sample) & torch.isfinite(best).all(1)
    inliers = torch.zeros(P, N, dtype=torch.bool, device=dev).scatter_(1, order, scorer.inliers(best) & ok[:, None])
    h = linalg.solve(t2, best.view(P, 3, 3) @ t1)
    h = h / h[:, 2:, 2:]
    h = torch.where(ok[:, None, None], h, torch.eye(3, device=dev).expand(P, 3, 3))
    return Homography(h, inliers, ok) if batched else Homography(h[0], inliers[0], ok[0])


def _normaliser(p: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Hartley normalisation `[P, 3, 3]` of the valid points `[P, N, 2]`: centroid to 0, mean distance to 1."""
    w = valid.float()[..., None]
    c = (p * w).sum(1) / w.sum(1)
    s = 1 / (((p - c[:, None]).norm(dim=-1) * valid).sum(1) / valid.sum(1)).clamp_min(1e-6)
    t = torch.zeros(p.shape[0], 3, 3, device=p.device)
    t[:, 0, 0] = t[:, 1, 1] = s
    t[:, :2, 2] = -s[:, None] * c
    t[:, 2, 2] = 1.0
    return t


def _apply(t: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Points `[P, N, 2]` through the scale-and-shift `t` `[P, 3, 3]`."""
    return p * t[:, None, 0, :1] + t[:, None, :2, 2]


def _design(model: str, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Rows `[..., 2, D]` of the linear system `M p = u` of `u ~ H(p) x` for points `x`, `u` `[..., 2]`.

    `D` is 8 (homography with `h33 = 1`; the rows are also the transfer-error Jacobian times `w`), 6 or 4.
    """
    X, Y = x[..., 0], x[..., 1]
    one, zero = torch.ones_like(X), torch.zeros_like(X)
    if model == "similarity":  # u = a x - b y + tx, v = b x + a y + ty
        rows = ((X, -Y, one, zero), (Y, X, zero, one))
    elif model == "affine":
        rows = ((X, Y, one, zero, zero, zero), (zero, zero, zero, X, Y, one))
    else:
        U, V = u[..., 0], u[..., 1]
        rows = ((X, Y, one, zero, zero, zero, -U * X, -U * Y), (zero, zero, zero, X, Y, one, -V * X, -V * Y))
    return torch.stack([torch.stack(r, -1) for r in rows], -2)


def _matrix(model: str, p: torch.Tensor) -> torch.Tensor:
    """Row-major `H` `[..., 9]` of the parameters `p` `[..., D]`."""
    one, zero = torch.ones_like(p[..., :1]), torch.zeros_like(p[..., :1])
    if model == "similarity":
        a, b, tx, ty = p.unbind(-1)
        return torch.cat((torch.stack((a, -b, tx, b, a, ty), -1), zero, zero, one), -1)
    if model == "affine":
        return torch.cat((p, zero, zero, one), -1)
    return torch.cat((p, one), -1)


def _params(model: str, h: torch.Tensor) -> torch.Tensor:
    """Parameters `[..., D]` of `H` `[..., 9]` (`h33 = 1`)."""
    if model == "similarity":
        return torch.stack((h[..., 0], h[..., 3], h[..., 2], h[..., 5]), -1)
    return h[..., :6] if model == "affine" else h[..., :8]


def _transfer(h: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`H x1` `[..., C, n, 2]` and its `w` `[..., C, n]` for models `h` `[..., C, 9]` and points `x1` `[..., n, 2]`."""
    m = h.unflatten(-1, (3, 3))
    p = torch.einsum("...cij,...nj->...cni", m[..., :2, :2], x1) + m[..., None, :2, 2]
    w = torch.einsum("...cj,...nj->...cn", m[..., 2, :2], x1) + m[..., 2, 2, None]
    return p / torch.where(w.abs() > _EPS, w, _EPS)[..., None], w


class _Scorer:
    """Minimal-sample hypotheses and MSAC transfer-error scores of normalised matches (`relative_pose._Scorer`)."""

    width = 9

    def __init__(self, model: str, x1: torch.Tensor, x2: torch.Tensor, valid: torch.Tensor, thr2: torch.Tensor) -> None:
        self.model, self.x1, self.x2, self.valid, self.thr2 = model, x1, x2, valid, thr2

    def hypotheses(self, pairs: torch.Tensor, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Models `[A, H, 9]` of the samples `idx` `[A, H, S]` of `pairs` (one per sample), and which are real."""
        x1, x2 = self.x1[pairs[:, None, None], idx], self.x2[pairs[:, None, None], idx]  # [A, H, S, 2]
        m = _design(self.model, x1, x2).flatten(-3, -2)  # [A, H, 2S, D], square
        p, info = linalg.solve_ex(m, x2.flatten(-2))
        h = _matrix(self.model, p)
        return h, (info == 0) & torch.isfinite(h).all(-1)

    def score(self, pairs: torch.Tensor, h: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """MSAC scores and inlier counts `[A, C]` of the models `h` `[A, C, 9]` on the first `n` matches of `pairs`."""
        C = h.shape[1]
        n = min(n, self.valid.shape[1])
        step = max(1, _SCORE_ELEMENTS // (C * 3 * n))
        scores, counts = [], []
        for a in range(0, len(pairs), step):
            sl = pairs[a : a + step]
            proj, w = _transfer(h[a : a + step], self.x1[sl, :n])
            err = ((proj - self.x2[sl, None, :n]) ** 2).sum(-1)
            gain = (1 - err / self.thr2[sl, None, None]).clamp_min(0) * (self.valid[sl, None, :n] & (w > _EPS))
            scores.append(gain.sum(2))
            counts.append((gain > 0).sum(2, dtype=torch.int32))
        return torch.cat(scores), torch.cat(counts)

    def inliers(self, h: torch.Tensor) -> torch.Tensor:
        """Inlier mask `[P, N]` of one model per pair `[P, 9]`."""
        proj, w = _transfer(h[:, None], self.x1)
        err = ((proj[:, 0] - self.x2) ** 2).sum(-1)
        return (err < self.thr2[:, None]) & (w[:, 0] > _EPS) & self.valid

    def finish(self, h: torch.Tensor, score: torch.Tensor, count: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The final models `[P, 9]` and inlier counts `[P]`: refits of the RANSAC models, kept where the score rises.

        Least squares on the inliers, then (homographies) Gauss-Newton steps on their transfer error.
        """
        pairs = torch.arange(h.shape[0], device=h.device)
        steps = [self._refit] * _REFITS + ([self._gauss_newton] * _GAUSS_NEWTON if self.model == "homography" else [])
        for step in steps:
            new = step(h)
            new_score, new_count = (v[:, 0] for v in self.score(pairs, new[:, None], self.valid.shape[1]))
            better = (_key(new_score, new_count) > _key(score, count)) & torch.isfinite(new).all(1)
            h = torch.where(better[:, None], new, h)
            score, count = torch.where(better, new_score, score), torch.where(better, new_count, count)
        return h, count

    def _solve(self, m: torch.Tensor, r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Weighted least squares `argmin sum w |m p - r|^2` `[P, D]` of rows `m` `[P, N, 2, D]`, `r` `[P, N, 2]`."""
        ata = torch.einsum("pnkd,pn,pnke->pde", m, w, m)
        atb = torch.einsum("pnkd,pn,pnk->pd", m, w, r)
        ata = ata + 1e-9 * torch.eye(ata.shape[-1], device=ata.device)
        return linalg.solve_ex(ata, atb)[0]

    def _refit(self, h: torch.Tensor) -> torch.Tensor:
        """Least-squares refit `[P, 9]` on the inliers of `h` (algebraic error for homographies)."""
        w = self.inliers(h).float()
        return _matrix(self.model, self._solve(_design(self.model, self.x1, self.x2), self.x2, w))

    def _gauss_newton(self, h: torch.Tensor) -> torch.Tensor:
        """One Gauss-Newton step `[P, 9]` of a homography on the transfer error of the inliers of `h`."""
        proj, w = (v[:, 0] for v in _transfer(h[:, None], self.x1))
        jac = _design(self.model, self.x1, proj) / torch.where(w.abs() > _EPS, w, _EPS)[..., None, None]
        delta = self._solve(jac, self.x2 - proj, self.inliers(h).float())
        return _matrix(self.model, _params(self.model, h) + delta)
