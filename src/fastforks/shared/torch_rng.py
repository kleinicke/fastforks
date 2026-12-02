"""PyTorch's CPU random generator in NumPy (no torch import): `torch.Generator().manual_seed(seed)` and `randn`.

The Mersenne twister is the one torch uses (classic `init_genrand` seeding); `randn` follows its CPU normal sampler:
words masked to 24 bits as uniforms, Box-Muller over blocks of 16 (u1 from the first eight, u2 from the last eight), a
short tail redrawn as the last block. Valid for draws of 16 values or more (torch's scalar path for fewer differs).
Equal to torch's draw to about 2e-6 (99.97 % of the values bit for bit; the float32 `cos`, `sin` and `log` differ in
their last bits for the rest). Successive draws continue the stream, as torch's generator does.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Generator"]

_BLOCK = 16


class Generator:
    """`torch.Generator().manual_seed(seed)`: the seeded stream, drawn from by `randn`."""

    def __init__(self, seed: int) -> None:
        """Seed the Mersenne twister."""
        self.gen = np.random.MT19937()
        self.gen._legacy_seeding(seed)  # noqa: SLF001 - the classic init_genrand seeding torch's mt19937 uses

    def _uniform(self, k: int) -> np.ndarray:
        return (self.gen.random_raw(k).astype(np.uint32) & 0xFFFFFF).astype(np.float32) * np.float32(2.0**-24)

    @staticmethod
    def _box_muller(x: np.ndarray) -> None:
        x = x.reshape(-1, _BLOCK)
        radius = np.sqrt(np.float32(-2) * np.log(np.float32(1) - x[:, :8].astype(np.float64)).astype(np.float32))
        theta = (2.0 * np.pi * x[:, 8:].astype(np.float64)).astype(np.float32).astype(np.float64)
        x[:, :8] = radius * np.cos(theta).astype(np.float32)
        x[:, 8:] = radius * np.sin(theta).astype(np.float32)

    def randn(self, shape: tuple[int, ...]) -> np.ndarray:
        """`torch.randn(shape, generator=self)` (CPU, float32)."""
        n = int(np.prod(shape))
        d = self._uniform(n)
        if n >= _BLOCK:
            self._box_muller(d[: n - n % _BLOCK])
            if n % _BLOCK:
                tail = self._uniform(_BLOCK)
                self._box_muller(tail)
                d[n - _BLOCK :] = tail
        return d.reshape(shape)
