"""sam-3d-body MHR pose correctives `hidden @ dense.T`: the dense GEMM vs exact (vertex, 24-hidden block) forms that
skip the zero blocks; speed, peak over resident, max diff, determinism. usage: blocks_probe.py"""
import gc
import statistics
import time
import warnings

import torch

import fastforks
from fastforks.pose.models.sam3dbody.mhr import MHR

warnings.filterwarnings("ignore")
m = fastforks.load("sam-3d-body-dinov3-h", mode="kernels", device="cuda")
d = max((o.dense for o in gc.get_objects() if isinstance(o, MHR)), key=lambda t: t.shape[0])
W = 24


def timeit(fn, rounds=3, reps=20):
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return round(statistics.median(meds) * 1e3, 4)


groups = d.shape[1] // W
cube = d.reshape(-1, 3, groups, W)
used = cube.ne(0).any(-1).any(1)  # [V, G]
V = used.shape[0]
pv, pg = used.nonzero(as_tuple=True)  # sorted by vertex
P = len(pv)
count = used.sum(1)
K = int(count.max())
rank = torch.arange(P, device=d.device) - (count.cumsum(0) - count)[pv]
# A/B: pairs in vertex order
bl = cube[pv, :, pg].transpose(1, 2).contiguous()  # [P, W, 3]
slot = torch.full((V, K), P, device=d.device)
slot[pv, rank] = torch.arange(P, device=d.device)
# C/D: pairs grouped by block, padded to the busiest block (+1 zero column)
per = used.sum(0)
N = int(per.max()) + 1
print(f"V {V} G {groups} P {P} K {K} per-block max {N - 1} mean {per.float().mean():.0f}; pairs {bl.numel()*4/2**20:.1f} MiB, "
      f"grouped {groups*N*3*W*4/2**20:.1f} MiB", flush=True)
order = torch.argsort(pg * V + pv)
gpos = torch.empty(P, dtype=torch.long, device=d.device)
grank = torch.arange(P, device=d.device) - (per.cumsum(0) - per)[pg[order]]
gpos[order] = pg[order] * N + grank
gw = d.new_zeros(groups, N, 3, W)
gw.view(-1, 3, W)[gpos] = cube[pv, :, pg]
gw = gw.view(groups, N * 3, W)
gslot = torch.full((V, K), N - 1, device=d.device)  # block 0's zero column
gslot[pv, rank] = gpos


def chunked(c):
    """pairs grouped by block, each block's pairs cut into chunks of `c` (the last one zero-padded)"""
    chunks = (per + c - 1) // c
    first = chunks.cumsum(0) - chunks  # [G] first chunk of each block
    n = int(chunks.sum())
    cg = torch.repeat_interleave(torch.arange(groups, device=d.device), chunks)  # [n] block of each chunk
    pos = torch.empty(P, dtype=torch.long, device=d.device)
    pos[order] = (first[pg[order]] * c + grank)  # row in [n * c]
    w = d.new_zeros(n * c, 3, W)
    w[pos] = cube[pv, :, pg]
    w = w.view(n, c * 3, W)
    sl = torch.full((V, K), n * c, device=d.device)
    sl[pv, rank] = pos
    by_vertex = pos  # pairs in vertex order -> rows
    print(f"chunk {c}: {n} chunks, {n * c} rows, weights {w.numel() * 4 / 2**20:.1f} MiB", flush=True)

    def off(h):
        o = torch.bmm(w, h.view(len(h), groups, W)[:, cg].permute(1, 2, 0))  # [n, c*3, B]
        return torch.cat((o.view(n * c, 3, len(h)), o.new_zeros(1, 3, len(h))))

    def loop(h):
        o = off(h)
        out = o[sl[:, 0]]
        for k in range(1, K):
            out += o[sl[:, k]]
        return out.permute(2, 0, 1).reshape(len(h), -1)

    def summed(h):
        return off(h)[sl].sum(1).permute(2, 0, 1).reshape(len(h), -1)

    def segment(h):
        o = off(h)[by_vertex]  # [P, 3, B] in vertex order
        return torch.segment_reduce(o, "sum", lengths=count, axis=0).permute(2, 0, 1).reshape(len(h), -1)

    return loop, summed, segment


variants = {}
for c in (64, 128, 256):
    lp, sm, sg = chunked(c)
    variants.update({f"c{c}_loop": lp, f"c{c}_sum": sm, f"c{c}_seg": sg})


def pairs(h):
    off = torch.bmm(h.view(len(h), groups, W)[:, pg].transpose(0, 1), bl)  # [P, B, 3]
    return torch.cat((off, off.new_zeros(1, *off.shape[1:])))[slot].sum(1).transpose(0, 1).reshape(len(h), -1)


def pairs_loop(h):
    off = torch.bmm(h.view(len(h), groups, W)[:, pg].transpose(0, 1), bl)
    off = torch.cat((off, off.new_zeros(1, *off.shape[1:])))
    out = off[slot[:, 0]]
    for k in range(1, K):
        out += off[slot[:, k]]
    return out.transpose(0, 1).reshape(len(h), -1)


def grouped_off(h):
    return torch.bmm(gw, h.view(len(h), groups, W).permute(1, 2, 0)).view(groups * N, 3, len(h))


def grouped_loop(h):
    off = grouped_off(h)
    out = off[gslot[:, 0]]
    for k in range(1, K):
        out += off[gslot[:, k]]
    return out.permute(2, 0, 1).reshape(len(h), -1)


def grouped_sum(h):
    return grouped_off(h)[gslot].sum(1).permute(2, 0, 1).reshape(len(h), -1)


torch.manual_seed(0)
with torch.inference_mode():
    for b in (1, 2, 8, 15):
        h = torch.relu(torch.randn(b, d.shape[1], device=d.device))
        want = h @ d.T
        fns = {"dense": lambda: h @ d.T, "pairs": lambda: pairs(h), "grouped_loop": lambda: grouped_loop(h)}
        fns.update({k: (lambda f=f: f(h)) for k, f in variants.items()})
        for name, fn in fns.items():
            got = fn()
            det = all(torch.equal(got, fn()) for _ in range(5))
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            fn()
            torch.cuda.synchronize()
            pk = (torch.cuda.max_memory_allocated() - base) / 2**20
            print(f"B={b:2d} {name:12s} {timeit(fn):7.4f} ms  peak+{pk:7.2f} MiB  diff {(got - want).abs().max():.2e} "
                  f"det {det}", flush=True)
