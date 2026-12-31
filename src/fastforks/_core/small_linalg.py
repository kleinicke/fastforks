"""Batched solves of tiny systems (n <= 4) as elementwise tensor ops, without cuSOLVER, and `linalg`.

For CUDA: cuSOLVER's batched factorisations are a few launches each for 2 x 2 to 4 x 4 systems, and torch's CUDA
linalg library does not load at all where the system cuSOLVER is older than the one torch was built against (Jetson
Orin, JetPack 6: `cusolverDnXsyevBatched` missing).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

from fastforks._core.lazy import lazy
from fastforks._core.model import constant_in_compile

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
else:
    torch = lazy("torch")

_TINY = 1e-30  # floor under a non-positive pivot: the system is reported as failed (`info`), its step is not used


@constant_in_compile
def host_linalg(device: torch.device) -> bool:
    """Whether factorisations on `device` run on the host: CUDA integrated GPUs.

    On the Jetson, JetPack's cuSOLVER is older than torch's, so torch's CUDA linalg library does not load. Decided by
    the device, not by trying the GPU first.
    """
    return device.type == "cuda" and torch.cuda.get_device_properties(device).is_integrated


class _Linalg:
    """`torch.linalg` and `torch.cholesky_solve` for code outside the networks; on a Jetson they run on the host.

    The systems are small there (poses, homographies, planes, bundle blocks), so the two copies cost little. On every
    device but those of `host_linalg` the call is torch's own.
    """

    def __getattr__(self, name: str) -> Callable[..., Any]:
        fn = torch.cholesky_solve if name == "cholesky_solve" else getattr(torch.linalg, name)

        @functools.wraps(fn)
        def call(a: torch.Tensor, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 - passed on to torch.linalg
            if not host_linalg(a.device):
                return fn(a, *args, **kwargs)
            out = fn(a.cpu(), *(x.cpu() if isinstance(x, torch.Tensor) else x for x in args), **kwargs)
            if isinstance(out, torch.Tensor):
                return out.to(a.device)
            return type(out)(x.to(a.device) for x in out)  # torch.return_types.*, a named tuple

        setattr(self, name, call)
        return call


linalg = _Linalg()


def inverse(a: torch.Tensor) -> torch.Tensor:
    """`torch.inverse` of the camera matrices given to a network; on a Jetson on the host, as `linalg`."""
    return torch.inverse(a.cpu()).to(a.device) if host_linalg(a.device) else torch.inverse(a)


def det3x3(a: torch.Tensor) -> torch.Tensor:
    """`torch.linalg.det` of `[..., 3, 3]` by cofactor expansion along the first row."""
    return (
        a[..., 0, 0] * (a[..., 1, 1] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 1])
        - a[..., 0, 1] * (a[..., 1, 0] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 0])
        + a[..., 0, 2] * (a[..., 1, 0] * a[..., 2, 1] - a[..., 1, 1] * a[..., 2, 0])
    )


def inv2x2_ex(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`torch.linalg.inv_ex` of `[..., 2, 2]` in closed form; `info` 1 where the determinant is 0 (inverse then 0)."""
    p, q, r, s = a[..., 0, 0], a[..., 0, 1], a[..., 1, 0], a[..., 1, 1]
    det = p * s - q * r
    singular = det == 0
    inv_det = torch.where(singular, 0, 1 / torch.where(singular, 1, det))
    inv = torch.stack((torch.stack((s, -q), -1), torch.stack((-r, p), -1)), -2) * inv_det[..., None, None]
    return inv, singular.to(torch.int32)


def cholesky_solve_ex(h: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`cholesky_solve(g, cholesky_ex(h))` of `[..., n, n]`, `[..., n]`; `info` 1 where `h` is not positive-definite."""
    n = h.shape[-1]
    lo: list[list[torch.Tensor]] = [[] for _ in range(n)]  # lo[i][k]: row i of the lower factor, k <= i
    failed = torch.zeros_like(h[..., 0, 0], dtype=torch.bool)
    for j in range(n):
        s = h[..., j, j] - sum((lo[j][k] ** 2 for k in range(j)), torch.zeros_like(failed, dtype=h.dtype))
        failed = failed | ~(s > 0)
        d = s.clamp_min(_TINY).sqrt()
        lo[j].append(d)
        for i in range(j + 1, n):
            lo[i].append((h[..., i, j] - sum((lo[i][k] * lo[j][k] for k in range(j)), torch.zeros_like(d))) / d)
    y: list[torch.Tensor] = []
    for i in range(n):  # lo y = g
        y.append((g[..., i] - sum((lo[i][k] * y[k] for k in range(i)), torch.zeros_like(g[..., i]))) / lo[i][i])
    x: list[torch.Tensor] = [g[..., 0]] * n
    for i in reversed(range(n)):  # lo^T x = y
        x[i] = (y[i] - sum((lo[k][i] * x[k] for k in range(i + 1, n)), torch.zeros_like(y[i]))) / lo[i][i]
    return torch.stack(x, -1), failed.to(torch.int32)
