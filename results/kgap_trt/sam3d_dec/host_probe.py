"""NumPy (MLX runner's host MHR) pose correctives on the CPU: dense `hidden @ dense.T` vs block forms, on synthetic
weights with SAM 3D Body's structure (18439 vertices, 125 blocks of 24, ~3.35 used blocks per vertex).
usage: host_probe.py"""
import statistics
import time

import numpy as np

rng = np.random.default_rng(0)
V, G, W = 18439, 125, 24
used = rng.random((V, G)) < 3.35 / G
used[:, 0] |= ~used.any(1)
dense = (rng.standard_normal((V, 3, G, W), dtype=np.float32) * used[:, None, :, None]).reshape(3 * V, G * W)
cube = dense.reshape(V, 3, G, W)
vertex, group = np.nonzero(used)
P = len(vertex)
blocks = cube[vertex, :, group]  # [P, 3, W]
lengths = used.sum(1)
starts = np.minimum(np.cumsum(lengths) - lengths, P - 1)
empty = lengths == 0
order = np.argsort(group, kind="stable")
per = np.bincount(group, minlength=G)
gstart = np.cumsum(per) - per
gw = [np.ascontiguousarray(blocks[order[s:s + n]].reshape(n * 3, W).T) for s, n in zip(gstart, per)]  # [W, n*3]
inv = np.empty(P, np.int64)
inv[order] = np.arange(P)


def pairs(h):
    b = len(h)
    y = np.matmul(blocks, h.reshape(b, G, W)[:, group].transpose(1, 2, 0))  # [P, 3, B]
    out = np.add.reduceat(y, starts, axis=0)
    out[empty] = 0
    return out.transpose(2, 0, 1).reshape(b, -1)


def grouped(h):
    b = len(h)
    hv = h.reshape(b, G, W)
    y = np.concatenate([hv[:, g] @ gw[g] for g in range(G)], 1).reshape(b, P, 3)[:, inv]  # vertex order
    out = np.add.reduceat(y, starts, axis=1)
    out[:, empty] = 0
    return out.reshape(b, -1)


def timeit(fn, reps=7):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


print(f"P {P}, dense {dense.nbytes / 2**20:.0f} MiB, blocks {blocks.nbytes / 2**20:.1f} MiB")
for b in (1, 2, 8):
    h = np.maximum(rng.standard_normal((b, G * W), dtype=np.float32), 0)
    want = h @ dense.T
    for name, fn in (("dense", lambda: h @ dense.T), ("pairs", lambda: pairs(h)), ("grouped", lambda: grouped(h))):
        got = fn()
        print(f"B={b} {name:8s} {timeit(fn):8.3f} ms  diff {np.abs(got - want).max():.2e}  det {np.array_equal(got, fn())}")
