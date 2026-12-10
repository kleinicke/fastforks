"""Multi-object synthetic clip shared by the SAM 3.1 multiplex reference and port scripts (numpy only)."""

import math

import numpy as np


def mclip(k: int, n: int = 6, h: int = 240, w: int = 320, seed: int = 0):
    """k coloured disks on a grid moving 2-3 px / frame over a smooth background: frames [n] uint8 HWC, masks [k,h,w],
    centres [k, 2] (x, y) in frame 0."""
    rng = np.random.default_rng(seed)
    cols = math.ceil(math.sqrt(k * w / h))
    rows = math.ceil(k / cols)
    cw, ch = w / cols, h / rows
    r = 0.3 * min(cw, ch)
    yy, xx = np.mgrid[:h, :w]
    bg = np.stack([64 + 40 * np.sin(xx / 23.0), 64 + 40 * np.cos(yy / 17.0), 64 + 30 * np.sin((xx + yy) / 31.0)], -1)
    hues = rng.permutation(k) / k
    cols_rgb = []
    for hh in hues:
        i = int(hh * 6) % 6
        f = hh * 6 - int(hh * 6)
        v = [(1, f, 0), (1 - f, 1, 0), (0, 1, f), (0, 1 - f, 1), (f, 0, 1), (1, 0, 1 - f)][i]
        cols_rgb.append([40 + 200 * c for c in v])
    c0 = np.array([[(j % cols + 0.5) * cw, (j // cols + 0.5) * ch] for j in range(k)])
    vel = rng.uniform(-3, 3, (k, 2))
    frames, masks = [], None
    for t in range(n):
        f = bg.copy()
        ms = []
        for j in range(k):
            cx, cy = c0[j] + vel[j] * t
            m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r**2
            f[m] = cols_rgb[j]
            ms.append(m)
        if t == 0:
            masks = np.stack(ms).astype(np.uint8)
        frames.append(f.round().clip(0, 255).astype(np.uint8))
    return frames, masks, c0
