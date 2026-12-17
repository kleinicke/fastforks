"""LightGlue's assignment head + `filter_matches` without the `(M + 1) x (N + 1)` log-assignment matrix (CUDA).

`fused` is `LightGlue.assignment` for kernels runners: the similarity GEMM, then two passes over it (`dual_softmax`
`lse_parts`, `assign_maxima`) instead of upstream's two log-softmaxes, a transposed copy, the matrix and its maxima
(Jetson Orin Nano, xfeat-lighterglue 768 x 1024, 3727 x 3727 after pruning: 23.5 + 2.2 ms for upstream's head
and `filter_matches`; the pair 123.2 -> 102.8 ms).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from fastforks.kernels import dual_softmax


def fused(
    head: Any,  # noqa: ANN401 - upstream's `MatchAssignment`
    desc0: torch.Tensor,
    desc1: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`filter_matches(head(desc0, desc1)[0], threshold)` of `[B, M, D]` / `[B, N, D]` descriptors, per pair."""
    mdesc0, mdesc1 = head.final_proj(desc0), head.final_proj(desc1)
    d = mdesc0.shape[-1]
    sim = torch.einsum("bmd,bnd->bmn", mdesc0 / d**0.25, mdesc1 / d**0.25).float()
    lz0 = F.logsigmoid(head.matchability(desc0)).squeeze(-1)
    lz1 = F.logsigmoid(head.matchability(desc1)).squeeze(-1)
    outs = [dual_softmax.assignment_matches(sim[k], lz0[k], lz1[k], threshold) for k in range(sim.shape[0])]
    m0, m1, mscores0, mscores1 = (torch.stack(t) for t in zip(*outs, strict=True))
    return m0, m1, mscores0, mscores1
