"""Marigold V2's options and its host-side pieces in NumPy (no torch): sizes, seeded noise, RoPE tables, resizes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fastforks.shared.mlx_resize import antialias_host

__all__ = ["Params", "network_size", "prepare", "randn", "rope_freqs", "rope_tables"]

MULTIPLE = 16  # fixed: the VAE's 8 x the 2 x 2 latent patching of the transformer
LATENT_CHANNELS = 16  # fixed: the Qwen-Image VAE latent
VAE_SCALE = 8  # fixed: the Qwen-Image VAE downsampling
HEADS, HEAD_DIM = 24, 128  # the transformer's attention
N_MOD = 6  # modulation chunks per stream: shift, scale, gate for attention and MLP
AXES = (16, 56, 56)  # RoPE dims of the frame, height and width axes
MAX_POS = 4096  # RoPE table length per axis (upstream's)


@dataclass(frozen=True)
class Params:
    """Load options."""

    seed: int  # seed of the VAE posterior sample
    long_side: int  # longest side of the network input before rounding up to a multiple of 16; 0 = the input size
    stream: bool  # transformer blocks on the host, uploaded one at a time (small device memory)
    exact_mask: bool  # upstream's all-true attention mask (bit-equal to the authors' code, slower)


def network_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """The network input size: the longest side scaled to `long_side` (if > 0), both sides rounded up to 16."""
    if long_side > 0:
        f = long_side / max(h, w)
        h, w = max(1, round(h * f)), max(1, round(w * f))
    return math.ceil(h / MULTIPLE) * MULTIPLE, math.ceil(w / MULTIPLE) * MULTIPLE


def prepare(image: np.ndarray, long_side: int) -> np.ndarray:
    """`[B, 3, H, W]` float32 in `[0, 1]` -> network input in `[-1, 1]` (antialiased bicubic when the size changes)."""
    size = network_size(*image.shape[-2:], long_side)
    if size != tuple(image.shape[-2:]):
        image = np.clip(antialias_host(np.ascontiguousarray(image, np.float32), size, "bicubic"), 0.0, 1.0)
    return (image * np.float32(2.0) - np.float32(1.0)).astype(np.float32)


def randn(shape: tuple[int, ...], seed: int) -> np.ndarray:
    """`torch.randn(shape, generator=torch.Generator().manual_seed(seed))` (CPU, float32) in NumPy.

    PyTorch's CPU normal sampler: Mersenne twister words masked to 24 bits as uniforms, Box-Muller over blocks of 16
    (u1 from the first eight, u2 from the last eight), a short tail redrawn as the last block. Equal to torch's draw
    to about 2e-6 (the float32 `cos`, `sin` and `log` differ in their last bits).
    """
    n = int(np.prod(shape))
    gen = np.random.MT19937()
    gen._legacy_seeding(seed)  # noqa: SLF001 - the classic init_genrand seeding torch's mt19937 uses

    def uniform(k: int) -> np.ndarray:
        return (gen.random_raw(k).astype(np.uint32) & 0xFFFFFF).astype(np.float32) * np.float32(2.0**-24)

    def box_muller(x: np.ndarray) -> None:
        x = x.reshape(-1, 16)
        radius = np.sqrt(np.float32(-2) * np.log(np.float32(1) - x[:, :8].astype(np.float64)).astype(np.float32))
        theta = (2.0 * np.pi * x[:, 8:].astype(np.float64)).astype(np.float32).astype(np.float64)
        x[:, :8] = radius * np.cos(theta).astype(np.float32)
        x[:, 8:] = radius * np.sin(theta).astype(np.float32)

    d = uniform(n)
    if n >= 16:  # noqa: PLR2004
        box_muller(d[: n - n % 16])
        if n % 16:
            tail = uniform(16)
            box_muller(tail)
            d[n - 16 :] = tail
    return d.reshape(shape)


# float32 `1 / 10000 ** (arange(0, dim, 2) / dim)` per axis as PyTorch computes it (its `pow` differs in the last bit)
_INV = (
    (
        1.0,
        0.3162277638912201,
        0.10000000149011612,
        0.03162277862429619,
        0.009999999776482582,
        0.003162277862429619,
        0.0010000000474974513,
        0.0003162277862429619,
    ),
    (
        1.0,
        0.7196856737136841,
        0.5179474353790283,
        0.3727593719959259,
        0.2682695686817169,
        0.19306977093219757,
        0.13894954323768616,
        0.10000000149011612,
        0.07196855545043945,
        0.05179474875330925,
        0.03727593645453453,
        0.02682696096599102,
        0.019306976348161697,
        0.013894956558942795,
        0.009999999776482582,
        0.007196858059614897,
        0.005179473198950291,
        0.003727593459188938,
        0.002682696096599102,
        0.001930698286741972,
        0.0013894952135160565,
        0.0010000000474974513,
        0.0007196858059614897,
        0.0005179473082534969,
        0.00037275932845659554,
        0.00026826959219761193,
        0.00019306980539113283,
        0.0001389495300827548,
    ),
    (
        1.0,
        0.7196856737136841,
        0.5179474353790283,
        0.3727593719959259,
        0.2682695686817169,
        0.19306977093219757,
        0.13894954323768616,
        0.10000000149011612,
        0.07196855545043945,
        0.05179474875330925,
        0.03727593645453453,
        0.02682696096599102,
        0.019306976348161697,
        0.013894956558942795,
        0.009999999776482582,
        0.007196858059614897,
        0.005179473198950291,
        0.003727593459188938,
        0.002682696096599102,
        0.001930698286741972,
        0.0013894952135160565,
        0.0010000000474974513,
        0.0007196858059614897,
        0.0005179473082534969,
        0.00037275932845659554,
        0.00026826959219761193,
        0.00019306980539113283,
        0.0001389495300827548,
    ),
)


def _rope_axis(index: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Cos and sin of `index * theta` in float32 (`dit._rope_axis`)."""
    inv = np.asarray(_INV[axis], np.float32)
    fr = (index.astype(np.float32)[:, None] * inv[None]).astype(np.float64)
    return np.cos(fr).astype(np.float32), np.sin(fr).astype(np.float32)


def rope_tables() -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """`(cos, sin)` tables `[MAX_POS, sum(AXES) / 2]` for positive and for negative positions (upstream's)."""
    pos = np.arange(MAX_POS)
    neg = pos[::-1] * -1 - 1
    out = []
    for index in (pos, neg):
        parts = [_rope_axis(index, i) for i in range(len(AXES))]
        out.append((np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1] for p in parts], 1)))
    return out[0], out[1]


def rope_freqs(
    tables: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]], n_txt: int, h: int, w: int
) -> tuple[np.ndarray, np.ndarray]:
    """`dit.freqs` as `(cos, sin)` `[T, 64]`: `n_txt` text tokens, then the `h x w` image tokens."""
    a = np.cumsum([s // 2 for s in AXES])[:-1]
    out = []
    for pos, neg in zip(*tables, strict=True):
        fp, fn = np.split(pos, a, axis=1), np.split(neg, a, axis=1)
        ff = np.broadcast_to(fp[0][0], (h, w, fp[0].shape[1]))
        fh = np.concatenate([fn[1][-(h - h // 2) :], fp[1][: h // 2]])[:, None]
        fw = np.concatenate([fn[2][-(w - w // 2) :], fp[2][: w // 2]])[None]
        fh, fw = (np.broadcast_to(f, (h, w, f.shape[-1])) for f in (fh, fw))
        img = np.concatenate([ff, fh, fw], -1)
        m = max(h // 2, w // 2)
        out.append(np.concatenate([pos[m : m + n_txt], img.reshape(h * w, -1)]))
    return out[0], out[1]
