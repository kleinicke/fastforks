"""Global attention over many views: every query reads about 1 % of the patch keys, chosen for its cluster.

The sampled attention of LoopMap's authors (after ASAP3R), used as they do from `DENSE_TOKENS` tokens on: the queries of
a head are clustered, each cluster draws keys with a probability that follows its centre's softmax weights, and a drawn
key's weight is divided by its probability. All camera and register keys are read. Their correction by the realised
sums over the keys not certain to be drawn is one number and one vector per cluster, which the kernel adds by the share
of the softmax that these keys have. Scores are formed in fp16 without a check for overflow: the q / k norms of the
released checkpoint allow at most 837.
"""

from __future__ import annotations

import math

import torch

from fastforks.kernels import key_sampling

DENSE_TOKENS = 53_248  # up to here every query reads every key
_BUDGET, _MIN_KEYS = 0.01, 2560  # sampled keys per cluster: a share of all keys, at least
_CLUSTER, _MAX_CLUSTERS = 164, 800  # mean queries per cluster, clusters per head
_SEEDS, _SEED_POOL = 4, 64  # rounds of the k-means++ start, queries looked at per cluster
_STEPS = (4, 2, 1)  # k-means steps of the first, second and later refinement passes (from the last pass's centres)
_SUBSAMPLE = 4096  # keys of the first estimate of a cluster's threshold
_SCORES = 1 << 26  # scores formed at once
_TINY = 1e-30


def _nearest(q: torch.Tensor, centres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Best score `q.c - |c|^2 / 2` and cluster of each row of `q`."""
    c = centres.to(q.dtype)
    half = 0.5 * c.float().square().sum(-1)
    best = [key_sampling.nearest(c @ part.T, half) for part in q.split(max(1, _SCORES // len(c)))]
    return torch.cat([b[0] for b in best]), torch.cat([b[1] for b in best])


def _seed(q: torch.Tensor, clusters: int, rng: torch.Generator) -> torch.Tensor:
    """Start centres: queries drawn in a few rounds by their squared distance to the ones drawn before."""
    pool = q[torch.randperm(len(q), device=q.device, generator=rng)[: _SEED_POOL * clusters]]
    norm = pool.float().square().sum(-1)
    seeds = pool[: clusters // _SEEDS + (clusters % _SEEDS > 0)]
    while len(seeds) < clusters:
        dist = (norm - 2 * _nearest(pool, seeds)[0]).clamp_min(_TINY)
        noise = torch.rand(len(pool), device=q.device, generator=rng).clamp_(_TINY, 1 - 1e-6)
        n = min(-(-clusters // _SEEDS), clusters - len(seeds))
        seeds = torch.cat((seeds, pool[(dist.log() - (-noise.log()).log()).topk(n).indices]))
    return seeds.float()


def _cluster(q: torch.Tensor, centres: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """k-means steps: each query's cluster in the last one, the new centres and the cluster sizes."""
    index = sizes = q
    for _ in range(steps):
        index = _nearest(q, centres)[1]
        sizes = torch.bincount(index, minlength=len(centres))
        sums = torch.zeros_like(centres).index_add_(0, index, q.float())
        centres = torch.where(sizes[:, None] > 0, sums / sizes.clamp_min(1)[:, None], centres)
    return index, centres, sizes


def _threshold(scores: torch.Tensor, budget: float) -> torch.Tensor:
    """`t` with `sum(min(1, exp(score - t))) = budget` in each row."""
    sure = torch.arange(math.ceil(budget), device=scores.device)
    top, at = scores.topk(len(sure), -1)
    rest = torch.logsumexp(scores.scatter(1, at, -math.inf), -1, keepdim=True)
    tail = torch.logaddexp(rest, top.flip(-1).logcumsumexp(-1).flip(-1))
    t = tail - torch.log(budget - sure)
    fits = top < t
    fits[:, -1] = True
    return t.gather(1, fits.float().argmax(-1, keepdim=True))


class Sampler:
    """The sampled attention of one scene; keeps each layer's centres from one refinement pass to the next."""

    def __init__(self, count: int, tokens: int, special: int, layers: int) -> None:
        """`count` views of `tokens`, the first `special` read by every query; `layers` calls make a pass."""
        self.count, self.views, self.layers, self.calls = count, key_sampling.Views(tokens, special), layers, 0
        self.centres: dict[int, list[torch.Tensor]] = {}

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """`softmax(q k^T) v` of `[N, heads, D]` tensors for the next layer, `[1, N, heads * D]`."""
        n, heads, d = q.shape
        done, layer = divmod(self.calls, self.layers)
        self.calls += 1
        rng = torch.Generator(q.device).manual_seed(31 + layer)
        old, new = self.centres.get(layer), []
        out = q.new_empty((n, heads, d))
        for h in range(heads):
            qh = q[:, h].contiguous()
            centres = _seed(qh, min(_MAX_CLUSTERS, max(1, round(n / _CLUSTER))), rng) if old is None else old[h]
            index, centres, sizes = _cluster(qh, centres, _STEPS[min(done, len(_STEPS) - 1)])
            new.append(centres)
            self._head(out[:, h], qh, k[:, h], v[:, h], index, centres, sizes, rng)
        self.centres[layer] = new
        return out.view(1, n, heads * d)

    def _head(  # noqa: PLR0913, PLR0917 - one head's tokens and clusters
        self,
        out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        index: torch.Tensor,
        centres: torch.Tensor,
        sizes: torch.Tensor,
        rng: torch.Generator,
    ) -> None:
        """Draw each cluster's keys and attend."""
        n, dev = len(q), q.device
        tokens, special = self.views
        patches, specials = n - self.count * special, self.count * special
        budget = min(patches, max(_MIN_KEYS, round(_BUDGET * n)))
        keys, values = k.contiguous(), v.contiguous()
        pick = torch.randperm(patches, device=dev, generator=rng)[:_SUBSAMPLE]
        some = keys[pick + (pick // (tokens - special) + 1) * special].T  # patch -> token
        order, first = index.argsort(stable=True).int(), (sizes.cumsum(0) - sizes).int()
        for rows in torch.arange(len(centres), device=dev).split(max(1, _SCORES // n)):
            c = centres[rows].to(q.dtype)
            t = _threshold((c @ some).float(), budget * len(pick) / patches)[:, 0]
            scores = c @ keys.T
            sure, tail = key_sampling.measure(scores, t, self.views)
            step = ((budget - sure).clamp_min(1) / tail.clamp_min(_TINY)).clamp_max(2.0**60)
            slots, largest = torch.stack(((sure + step * tail).max(), sizes[rows].max())).tolist()
            start = torch.randint(1, 2**22, (len(c),), device=dev, generator=rng, dtype=torch.int32)
            slots = int(slots) + 2 + specials
            read, weights, gap, stats = key_sampling.draw(scores, t - step.log(), start, self.views, slots)
            open_ = stats[:, 1].clamp_min(1)
            mass, shift = stats[:, 2] / open_, (gap @ values).float() / open_[:, None]
            del scores, gap
            drawn, size = (read, weights, stats), sizes[rows].int()
            key_sampling.attend(q, k, v, out, order, first[rows], size, int(largest), drawn, mass, shift)
