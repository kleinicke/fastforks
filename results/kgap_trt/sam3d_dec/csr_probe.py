"""sam-3d-body MHR pose correctives `hidden @ dense.T` (dense 97 % zeros): dense GEMM vs torch CSR SpMM; speed, memory,
diff, run-to-run determinism and CUDA graph capture. usage: csr_probe.py"""
import gc
import statistics
import time
import warnings

import torch

import fastforks
from fastforks.pose.models.sam3dbody.mhr import MHR

warnings.filterwarnings("ignore")
m = fastforks.load("sam-3d-body-dinov3-h", mode="kernels", device="cuda")
mhrs = {id(o.dense): o for o in gc.get_objects() if isinstance(o, MHR)}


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


torch.manual_seed(0)
with torch.inference_mode():
    for o in mhrs.values():
        d = o.dense
        csr = d.to_sparse_csr()
        groups = d.shape[1] // 24
        used = (d != 0).reshape(-1, 3, groups, 24).any(-1).any(1)  # [V, groups]
        pv, pg = used.nonzero(as_tuple=True)
        bl = d.reshape(-1, 3, groups, 24)[pv, :, pg].transpose(1, 2).contiguous()  # [P, 24, 3]
        count = used.sum(1)
        slot = torch.full((used.shape[0], int(count.max())), len(pv), device=d.device)
        rank = torch.arange(len(pv), device=d.device) - (count.cumsum(0) - count)[pv]
        slot[pv, rank] = torch.arange(len(pv), device=d.device)
        print("  blocks", tuple(bl.shape), f"{bl.numel() * 4 / 2**20:.1f} MiB", "slots", tuple(slot.shape))

        def blocks(h, bl=bl, pg=pg, slot=slot, groups=groups):
            pairs = h.view(len(h), groups, 24)[:, pg]  # [B, P, 24]
            off = torch.bmm(pairs.transpose(0, 1), bl)  # [P, B, 3]
            off = torch.cat((off, off.new_zeros(1, *off.shape[1:])))
            return off[slot].sum(1).transpose(0, 1).reshape(len(h), -1)
        mb = (csr.values().numel() * 4 + csr.col_indices().numel() * csr.col_indices().element_size()) / 2**20
        print("dense", tuple(d.shape), f"{d.numel() * 4 / 2**20:.1f} MiB", "csr", f"{mb:.1f} MiB",
              csr.col_indices().dtype)
        for b in (1, 8, 15):
            h = torch.relu(torch.randn(b, d.shape[1], device="cuda"))
            want = h @ d.T
            fns = {"dense": lambda: h @ d.T, "csr": lambda: torch.sparse.mm(csr, h.T).T, "blocks": lambda: blocks(h)}
            for name, fn in fns.items():
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                fn()
                torch.cuda.synchronize()
                print(f"  B={b} {name} peak over resident {(torch.cuda.max_memory_allocated() - base) / 2**20:.2f} MiB")
                outs = [fn() for _ in range(3)]
                det = all(torch.equal(outs[0], x) for x in outs[1:])
                print(f"  B={b} {name}: {timeit(fn)} ms, max diff {(outs[0] - want).abs().max().item():.3g}, "
                      f"max |want| {want.abs().max().item():.3g}, deterministic {det}")
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            try:
                with torch.cuda.stream(s):
                    torch.sparse.mm(csr, h.T)
                torch.cuda.current_stream().wait_stream(s)
                with torch.cuda.graph(g):
                    out = torch.sparse.mm(csr, h.T).T
                g.replay()
                torch.cuda.synchronize()
                print(f"  B={b} graph capture ok, equal {torch.equal(out, fns['csr']())}")
            except Exception as e:  # noqa: BLE001
                print(f"  B={b} graph capture failed: {type(e).__name__}: {str(e)[:200]}")
