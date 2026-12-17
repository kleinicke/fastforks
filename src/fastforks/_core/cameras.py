"""Checks of the camera matrices models take: pinhole intrinsics `[..., 3, 3]`, camera-to-world poses `[..., 4, 4]`.

`valid` builds one 0-d bool on the matrices' own device; the task APIs pass a host copy of device matrices (one
copy and sync instead of ~20 tiny kernels and a sync). `problem` explains a failure (slow path). `host_problem` is
both on NumPy arrays, without torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")


ROTATION_TOLERANCE = 1e-4
"""Largest `|R R^T - I|` of a pose rotation, as `StereoRig` (files round rotations to ~1e-6)."""
_ROW_TOLERANCE = 1e-6  # the constant last rows ([0, 0, 1], [0, 0, 0, 1]), float32 rounding
_NOT_FINITE = "non-finite values"
_FOCAL = "the focal lengths fx = K[0, 0] and fy = K[1, 1] must be > 0"
_ROW_3 = "the last row must be [0, 0, 1] (OpenCV pixel matrices)"
_ROW_4 = "the last row must be [0, 0, 0, 1]"
_ROTATION = (
    f"the rotation [:3, :3] must be orthonormal (to {ROTATION_TOLERANCE:g}) with det +1: rigid camera-to-world"
    " poses, OpenCV axes"
)


def _row_ok(row: torch.Tensor) -> torch.Tensor:
    """The rows `[..., n]` are `[0, ..., 0, 1]`."""
    return (row[..., :-1].abs() <= _ROW_TOLERANCE).all() & ((row[..., -1] - 1).abs() <= _ROW_TOLERANCE).all()


def _rotation_ok(t: torch.Tensor) -> torch.Tensor:
    from fastforks._core.small_linalg import det3x3  # noqa: PLC0415 - torch-free import; no cuSOLVER (the Orin's)

    r = t[..., :3, :3]
    eye = torch.eye(3, dtype=t.dtype, device=t.device)
    return ((r @ r.mT - eye).abs() <= ROTATION_TOLERANCE).all() & (det3x3(r) > 0).all()


def valid(t: torch.Tensor, name: str) -> torch.Tensor:
    """0-d bool: `t` is finite and holds valid camera matrices.

    Intrinsics (`name == "intrinsics"`): fx, fy > 0, last row `[0, 0, 1]`. Otherwise rigid camera-to-world poses:
    last row `[0, 0, 0, 1]`, orthonormal rotation with det +1.
    """
    ok = torch.isfinite(t).all()
    if name == "intrinsics":
        return ok & (t[..., 0, 0] > 0).all() & (t[..., 1, 1] > 0).all() & _row_ok(t[..., 2, :])
    return ok & _row_ok(t[..., 3, :]) & _rotation_ok(torch.nan_to_num(t))


def problem(t: torch.Tensor, name: str) -> str:
    """Why `valid(t, name)` is False, for the error message."""
    if not bool(torch.isfinite(t).all()):
        return _NOT_FINITE
    if name == "intrinsics":
        if not bool((t[..., 0, 0] > 0).all() & (t[..., 1, 1] > 0).all()):
            return _FOCAL
        return _ROW_3
    if not bool(_row_ok(t[..., 3, :])):
        return _ROW_4
    return _ROTATION


def host_problem(a: np.ndarray, name: str) -> str | None:
    """`valid` and `problem` of a float32 / float64 NumPy array: why it holds no valid camera matrices, or `None`."""
    if not np.isfinite(a).all():
        return _NOT_FINITE

    def row_ok(row: np.ndarray) -> bool:
        return bool(
            (np.abs(row[..., :-1]) <= _ROW_TOLERANCE).all() and (np.abs(row[..., -1] - 1) <= _ROW_TOLERANCE).all()
        )

    if name == "intrinsics":
        if not ((a[..., 0, 0] > 0).all() and (a[..., 1, 1] > 0).all()):
            return _FOCAL
        return None if row_ok(a[..., 2, :]) else _ROW_3
    if not row_ok(a[..., 3, :]):
        return _ROW_4
    r = a[..., :3, :3]
    with np.errstate(over="ignore", invalid="ignore"):  # huge finite entries: not orthonormal
        off = np.abs(r @ np.swapaxes(r, -1, -2) - np.eye(3, dtype=a.dtype))
        ok = (off <= ROTATION_TOLERANCE).all() and (np.linalg.det(r) > 0).all()
    return None if ok else _ROTATION


def intrinsics_input(k: Any, batch: int, device: Any) -> Any:  # noqa: ANN401 - array-like in, tensor / array out
    """A call's `intrinsics=` (`[3, 3]`, one for all images, or `[batch, 3, 3]`) as checked float32 `[batch, 3, 3]`.

    On `device` (a torch device; `arrays.HOST`: a NumPy array, without torch), owned by the result (never the
    caller's memory). Raises `InputError` on another shape or count, or invalid matrices.
    """
    if device is arrays.HOST:
        return _host_intrinsics(k, batch)
    try:  # where the input lives (numpy / lists: checked on the CPU, no GPU sync); may share the caller's memory
        given = k = torch.as_tensor(k, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"intrinsics must be a [3, 3] or [B, 3, 3] array: {e}"
        raise InputError(msg) from e
    if tuple(k.shape[-2:]) != (3, 3) or k.ndim not in {2, 3}:
        msg = f"intrinsics must be a [3, 3] or [B, 3, 3] array, got shape {tuple(k.shape)}"
        raise InputError(msg)
    k = k.reshape(-1, 3, 3)
    if k.shape[0] == 1:
        k = k.expand(batch, 3, 3)
    if k.shape[0] != batch:
        msg = f"intrinsics: expected 1 or {batch} matrices, got shape {tuple(k.shape)}"
        raise InputError(msg)
    host = k if k.device.type == "cpu" else k.cpu()  # one copy instead of ~10 tiny kernels and a sync on the device
    if not bool(valid(host, "intrinsics")):
        msg = f"intrinsics: {problem(host, 'intrinsics')}"
        raise InputError(msg)
    k = k.to(device).contiguous()
    return k.clone() if k.data_ptr() == given.data_ptr() else k  # the result owns its matrices (9 floats each)


def _host_intrinsics(k: Any, batch: int) -> np.ndarray:  # noqa: ANN401 - array-like
    try:
        a = arrays.to_numpy(k) if arrays.is_tensor(k) else np.asarray(k)
        if a.dtype.kind not in "biuf":
            msg = f"not numbers: dtype {a.dtype}"
            raise TypeError(msg)  # noqa: TRY301 - one message for every conversion failure
        with np.errstate(over="ignore"):  # beyond float32: inf, refused below
            a = a.astype(np.float32, copy=False)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"intrinsics must be a [3, 3] or [B, 3, 3] array: {e}"
        raise InputError(msg) from e
    if a.shape[-2:] != (3, 3) or a.ndim not in {2, 3}:
        msg = f"intrinsics must be a [3, 3] or [B, 3, 3] array, got shape {a.shape}"
        raise InputError(msg)
    a = a.reshape(-1, 3, 3)
    if a.shape[0] == 1:
        a = np.broadcast_to(a, (batch, 3, 3))
    if a.shape[0] != batch:
        msg = f"intrinsics: expected 1 or {batch} matrices, got shape {a.shape}"
        raise InputError(msg)
    if problem := host_problem(a, "intrinsics"):
        msg = f"intrinsics: {problem}"
        raise InputError(msg)
    return np.array(a, np.float32, order="C")  # a copy
