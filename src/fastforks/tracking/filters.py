"""Temporal filters for tracks, camera paths and per-frame values: offline Gaussian smoothing and One-Euro."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    import torch
else:
    torch = lazy("torch")

__all__ = ["OneEuroFilter", "smooth_path"]

_TRUNCATE = 3.0  # Gaussian kernel radius in sigmas


def _tensor(x: object, name: str) -> torch.Tensor:
    try:
        t = x if isinstance(x, torch.Tensor) else torch.as_tensor(x)
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"{name} must be a tensor, numpy array or nested list of numbers, got {type(x).__name__}"
        raise InputError(msg) from e
    return t if t.is_floating_point() else t.float()


def smooth_path(values: torch.Tensor, sigma: float, *, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Gaussian smoothing along time (dim 0) of a path: a Gaussian-weighted local line fit per frame.

    In the middle of a path this is the plain Gaussian average. Near the first and last frame and over gaps (frames
    outside `mask` get weight 0) the kernel is one-sided, and a line fitted with its weights keeps a steady motion
    on its track instead of lagging behind it; gaps are filled from their neighbours, short ones along a line.

    Args:
        values: `[T, ...]` float (tensor, numpy array or list): e.g. tracks `[T, Q, 2]`, camera path parameters
            `[T, D]`.
        sigma: Standard deviation in frames (> 0); the kernel reaches 3 sigma.
        mask: Optional `[T]` or `[T, ...]` bool (broadcast against `values`): the valid samples.

    Returns:
        The smoothed `[T, ...]`, same dtype (float) and device; NaN where no valid sample lies within 3 sigma.

    Raises:
        InputError: `sigma <= 0`, an empty input or a mask that does not broadcast.
    """
    x = _tensor(values, "values")
    if sigma <= 0:
        msg = f"sigma must be positive, got {sigma}"
        raise InputError(msg)
    if x.dim() == 0 or x.shape[0] == 0:
        msg = f"values must be [T, ...] with T >= 1, got {tuple(x.shape)}"
        raise InputError(msg)
    w = torch.isfinite(x)
    if mask is not None:
        m = mask if isinstance(mask, torch.Tensor) else torch.as_tensor(mask)
        m = m.to(x.device)
        if m.dtype != torch.bool or m.shape[0] != x.shape[0]:
            msg = f"mask must be bool [T] or [T, ...] with T = {x.shape[0]}, got {m.dtype} {tuple(m.shape)}"
            raise InputError(msg)
        try:
            w = w & m.reshape(*m.shape, *([1] * (x.dim() - m.dim())))
        except RuntimeError as e:
            msg = f"mask {tuple(m.shape)} does not broadcast against values {tuple(x.shape)}"
            raise InputError(msg) from e
    t = x.shape[0]
    radius = min(math.ceil(_TRUNCATE * sigma), t - 1)
    d = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)  # frame offset of each kernel tap
    k = torch.exp(-0.5 * (d / sigma) ** 2)
    kernels = torch.stack((k, d * k, d * d * k))[:, None]  # [3, 1, K]
    # centred per channel (fewer digits lost in the fit), [C, 1, T]
    wf = w.to(x.dtype).reshape(t, -1).T[:, None]
    mean = (torch.where(w, x, 0).reshape(t, -1).sum(0) / wf[:, 0].sum(-1).clamp(min=1))[:, None, None]
    flat = torch.where(w, x, 0).reshape(t, -1).T[:, None] - mean * wf
    s0, s1, s2 = torch.nn.functional.conv1d(wf, kernels, padding=radius).unbind(1)  # weight sums: 1, d, d^2
    m0, m1 = torch.nn.functional.conv1d(flat, kernels[:2], padding=radius).unbind(1)  # value sums: 1, d
    # weighted least squares x(t + d) ~ a + b d; a = the value at t. One valid sample (det ~ 0): its value
    det = s0 * s2 - s1 * s1
    line = det > 1e3 * torch.finfo(x.dtype).eps * s0 * s2
    a = torch.where(line, (s2 * m0 - s1 * m1) / det.where(line, 1), m0 / s0.where(s0 > 0, 1))
    out = (a[:, None] + mean).where(s0[:, None] > 0, torch.nan)
    return out[:, 0].T.reshape(x.shape)


class OneEuroFilter:
    """The One-Euro filter (Casiez et al., CHI 2012): online low-pass smoothing whose cutoff rises with speed.

    Slow motion is smoothed strongly (jitter removed), fast motion follows with little lag. Call it once per frame::

        f = OneEuroFilter(rate=30.0, min_cutoff=1.0, beta=0.01)
        smoothed = [f(x) for x in noisy]  # x: a tensor of any fixed shape (e.g. [Q, 2] track positions)

    `min_cutoff` (Hz) sets the smoothing at rest (lower: smoother, more lag), `beta` how fast the cutoff rises with
    speed (higher: less lag on fast motion); tune `min_cutoff` with the signal still, then `beta` while it moves.
    """

    def __init__(self, rate: float = 30.0, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        """Create a filter with no state.

        Args:
            rate: Samples per second, used when a call passes no `timestamp`.
            min_cutoff: Minimum cutoff frequency in Hz (> 0).
            beta: Speed coefficient (>= 0); 0 is a plain first-order low-pass filter at `min_cutoff`.
            d_cutoff: Cutoff in Hz of the low-pass filter of the derivative (> 0).

        Raises:
            InputError: A non-positive `rate`, `min_cutoff` or `d_cutoff`, or a negative `beta`.
        """
        if rate <= 0 or min_cutoff <= 0 or d_cutoff <= 0 or beta < 0:
            msg = f"need rate, min_cutoff, d_cutoff > 0 and beta >= 0, got {rate}, {min_cutoff}, {d_cutoff}, {beta}"
            raise InputError(msg)
        self.rate, self.min_cutoff, self.beta, self.d_cutoff = rate, min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        """Forget the state: the next call starts a new signal."""
        self._x: Any = None  # a tensor (`HostOneEuroFilter`: an array)
        self._dx: Any = None
        self._t: float | None = None

    def __call__(self, x: torch.Tensor, timestamp: float | None = None) -> torch.Tensor:
        """Filter the next sample.

        Args:
            x: The sample, a float tensor (numpy array or list) of the same shape every call.
            timestamp: Its time in seconds (strictly increasing); `None` steps by `1 / rate`.

        Returns:
            The filtered sample (the first one unchanged), same shape and device.

        Raises:
            InputError: A shape change, or a timestamp that does not increase.
        """
        v = _tensor(x, "x")
        if self._x is None:
            self._x, self._dx, self._t = v, torch.zeros_like(v), 0.0 if timestamp is None else timestamp
            return v
        if v.shape != self._x.shape:
            msg = f"x changed shape from {tuple(self._x.shape)} to {tuple(v.shape)}; call reset() for a new signal"
            raise InputError(msg)
        prev = self._t if self._t is not None else 0.0
        t = prev + 1 / self.rate if timestamp is None else timestamp
        dt = t - prev
        if dt <= 0:
            msg = f"timestamps must increase, got {t} after {prev}"
            raise InputError(msg)
        v = v.to(self._x)
        dx = (v - self._x) / dt
        self._dx = self._dx + _alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * self._dx.abs()
        self._x = self._x + _alpha(cutoff, dt) * (v - self._x)
        self._t = t
        return self._x


def _alpha(cutoff: float | torch.Tensor, dt: float) -> float | torch.Tensor:
    """Smoothing factor of a first-order low-pass filter at `cutoff` Hz for the step `dt` s."""
    tau = 1 / (2 * math.pi * cutoff)
    return 1 / (1 + tau / dt)


class HostOneEuroFilter(OneEuroFilter):
    """`OneEuroFilter` of float32 NumPy arrays (no torch): the same float32 operations, so the same bits.

    Used by the pipelines of the array runners (`track_poses`); not part of the public API.
    """

    def __call__(self, x: np.ndarray, timestamp: float | None = None) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """Filter the next float32 sample (see `OneEuroFilter.__call__`)."""
        f = np.float32
        v = np.asarray(x, dtype=f)
        if self._x is None or self._dx is None:
            self._x, self._dx, self._t = v, np.zeros_like(v), 0.0 if timestamp is None else timestamp
            return v
        if v.shape != self._x.shape:
            msg = f"x changed shape from {self._x.shape} to {v.shape}; call reset() for a new signal"
            raise InputError(msg)
        prev = self._t if self._t is not None else 0.0
        t = prev + 1 / self.rate if timestamp is None else timestamp
        dt = t - prev
        if dt <= 0:
            msg = f"timestamps must increase, got {t} after {prev}"
            raise InputError(msg)
        dx = (v - self._x) / f(dt)
        self._dx = self._dx + f(_alpha(self.d_cutoff, dt)) * (dx - self._dx)
        cutoff = f(self.min_cutoff) + f(self.beta) * np.abs(self._dx)
        tau = f(1) / (f(2 * math.pi) * cutoff)
        alpha = f(1) / (f(1) + tau / f(dt))
        self._x = self._x + alpha * (v - self._x)
        self._t = t
        return self._x
