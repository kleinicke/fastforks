"""LightGlue's assignment head + `filter_matches` on CUDA.

`buffered` preserves both log-softmaxes and the upstream filter, using two dense buffers.

`fused` is `LightGlue.assignment` for kernels runners: the similarity GEMM, then two passes over it (`dual_softmax`
`lse_parts`, `assign_maxima`) instead of upstream's two log-softmaxes, a transposed copy, the matrix and its maxima
(Jetson Orin Nano, xfeat-lighterglue 768 x 1024, 3727 x 3727 after pruning: 23.5 + 2.2 ms for upstream's head
and `filter_matches`; the pair 123.2 -> 102.8 ms).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from fastforks._core.tracing import in_onnx_export
from fastforks.kernels import dual_softmax

from .net.lightglue import MatchAssignment, filter_matches


def buffered(
    head: MatchAssignment,
    desc0: torch.Tensor,
    desc1: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute just the score rectangle read by `filter_matches`, preserving its FP32 arithmetic and ties."""
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or in_onnx_export()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled()
        or desc0.dtype != torch.float32
        or not desc0.is_cuda
    ):
        return filter_matches(head(desc0, desc1)[0], threshold)

    a, b = head.final_proj(desc0), head.final_proj(desc1)
    scale = a.shape[-1] ** 0.25
    rows = torch.bmm(a.div_(scale), b.div_(scale).transpose(1, 2))
    del a, b
    z0 = F.logsigmoid(head.matchability(desc0))
    z1 = F.logsigmoid(head.matchability(desc1)).transpose(1, 2)

    # Pack the transpose contiguously in the future output, including when one side has a single point.
    batch, m, n = rows.shape
    scores = rows.new_empty((batch, m + 1, n + 1))
    cols = scores.view(-1)[: rows.numel()].view(batch, n, m)
    cols.copy_(rows.transpose(1, 2))
    torch.log_softmax(cols, 2, out=cols)
    torch.log_softmax(rows, 2, out=rows)
    rows.add_(cols.transpose(1, 2))

    # The transposed scores are now dead. Sum the certainties separately to keep the original rounding order.
    active = scores[:, :-1, :-1]
    torch.add(z0, z1, out=active)
    active.add_(rows)
    del rows
    return filter_matches(scores, threshold)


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
