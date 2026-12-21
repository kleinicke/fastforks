"""Select a few linear quantiles from large image and point arrays on the CPU."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.lazy import lazy
from fastforks._core.tracing import in_onnx_export

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

_MIN_ROW = 8192
_MAX_ROW = 1 << 24  # torch.quantile limit


@lru_cache(maxsize=1)
def _double_ranks() -> bool:
    """PyTorch releases differ in the precision of q * (n - 1) for float32 on CPU.

    The last interval of this step function exposes the interpolation weight directly.
    """
    step = torch.tensor([0.0] * 7 + [1.0], device="cpu", dtype=torch.float32)
    q = step.new_tensor(0.99)
    return bool(torch.quantile(step, q) == (q.double() * 7).frac().float())


def percentiles(values: torch.Tensor, q: torch.Tensor | float) -> torch.Tensor:
    """Like torch.quantile along the last axis for fixed fractions in [0, 1].

    Match PyTorch's rank precision and interpolate in the input dtype.
    Partition a copy so callers can reuse the original maps in pixel order.
    """
    if (
        values.device.type != "cpu"
        or torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or in_onnx_export()
        or values.requires_grad
        or values.is_neg()
        or values.dtype not in (torch.float32, torch.float64)
        or not _MIN_ROW <= values.shape[-1] <= _MAX_ROW
        or (isinstance(q, torch.Tensor) and (q.requires_grad or q.dtype != values.dtype or q.device != values.device))
    ):
        return torch.quantile(values, q, dim=-1)

    data = values.numpy()
    if not np.isfinite(data).all():
        return torch.quantile(values, q, dim=-1)
    levels = q if isinstance(q, torch.Tensor) else values.new_tensor(q)
    fractions = levels.reshape(-1)
    ranks = (fractions.double() if _double_ranks() else fractions) * (values.shape[-1] - 1)
    low, high = ranks.floor().long(), ranks.ceil().long()
    indices = torch.cat((low, high))
    partition = np.partition(data, indices.numpy(), axis=-1)
    selected = torch.from_numpy(partition).index_select(-1, indices)
    left, right = selected.chunk(2, dim=-1)
    result = torch.lerp(left, right, (ranks - low).to(values.dtype))
    return result.movedim(-1, 0) if levels.ndim else result[..., 0]
